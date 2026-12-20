import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import betaln, expit, gammaln, log_ndtr, ndtr
import scipy.sparse.linalg  # noqa: F401  (sparse.linalg)

from tensorflow.keras import Model

from lmmnn.utils import NNResult, get_cov_mat, get_dummies


def _cg_solve(V, r, info=None):
    """Solve V x = r by conjugate gradients; record the CG flag in ``info``
    ('blup_cg_info', 0 = converged) and fall back to a sparse direct solve if CG
    did not converge."""
    x, flag = sparse.linalg.cg(V, r)
    if info is not None:
        info['blup_cg_info'] = int(flag)
    if flag != 0:
        x = sparse.linalg.spsolve(sparse.csc_matrix(V), r)
        if info is not None:
            info['blup_direct_fallback'] = True
    return x


def get_D_est(qs, sig2bs):
    D_hat = sparse.eye(np.sum(qs))
    D_hat.setdiag(np.repeat(sig2bs, qs))
    return D_hat

def _crossed_design(Z_idxs, qs):
    return sparse.hstack([get_dummies(np.asarray(z), q) for z, q in zip(Z_idxs, qs)]).tocsr().astype(np.float64)


def _sigmoid(eta):
    return 1.0 / (1.0 + np.exp(-eta))


def _probit_parts(y, eta):
    """s = 2y - 1, lambda = phi(s eta) / Phi(s eta) (inverse Mills ratio), log Phi(s eta)."""
    s = 2 * y - 1
    se = s * eta
    log_cdf = log_ndtr(se)
    lam = np.exp(-0.5 * se ** 2 - 0.5 * np.log(2 * np.pi) - log_cdf)
    return s, se, lam, log_cdf


def _probit_W(y, eta, disp):
    _, se, lam, _ = _probit_parts(y, eta)
    return lam * (lam + se)


def _lgamma_ratio(y, theta):
    """log Gamma(y + theta) - log Gamma(theta), accurate for large theta (y >= 0)."""
    y = np.asarray(y, dtype=np.float64)
    pos = y > 0
    yp = np.where(pos, y, 1.0)
    return np.where(pos, gammaln(yp) - betaln(yp, theta), 0.0)


def _negbin_loglik(y, eta, theta):
    log_theta = np.log(theta)
    sp = np.logaddexp(0, eta - log_theta)  # log((theta + mu) / theta)
    return _lgamma_ratio(y, theta) - gammaln(y + 1) - (theta + y) * sp + y * (eta - log_theta)


def _negbin_grad(y, eta, theta):
    r = _sigmoid(eta - np.log(theta))  # mu / (theta + mu)
    return y - (y + theta) * r


def _negbin_W(y, eta, theta):
    r = _sigmoid(eta - np.log(theta))
    return (y + theta) * r * (1 - r)


# GLMM families: log-likelihood loglik(y, eta, disp) including constants (as lme4 /
# glmmTMB report it), grad = d loglik / d eta, the observed information
# W(y, eta, disp) = -d^2 loglik / d eta^2 (exact Laplace; equal to the expected
# information for the canonical links), the inverse link mean(eta) and the number
# of dispersion parameters n_disp (disp is ignored when 0). Mirrors
# lmmnn.layers.GLMM_FAMILIES.
GLMM_FAMILIES = {
    'binomial': dict(loglik=lambda y, eta, disp: y * eta - np.logaddexp(0, eta),
                     grad=lambda y, eta, disp: y - _sigmoid(eta),
                     mean=_sigmoid, W=lambda y, eta, disp: _sigmoid(eta) * (1 - _sigmoid(eta)),
                     n_disp=0),
    'poisson': dict(loglik=lambda y, eta, disp: y * eta - np.exp(eta) - gammaln(y + 1),
                    grad=lambda y, eta, disp: y - np.exp(eta),
                    mean=np.exp, W=lambda y, eta, disp: np.exp(eta), n_disp=0),
    'binomial_probit': dict(loglik=lambda y, eta, disp: _probit_parts(y, eta)[3],
                            grad=lambda y, eta, disp: (lambda p: p[0] * p[2])(_probit_parts(y, eta)),
                            mean=ndtr, W=_probit_W, n_disp=0),
    'negbin': dict(loglik=_negbin_loglik, grad=_negbin_grad, mean=np.exp, W=_negbin_W, n_disp=1),
}


def _family(family):
    if family not in GLMM_FAMILIES:
        raise ValueError("family must be one of %s" % (tuple(GLMM_FAMILIES),))
    return GLMM_FAMILIES[family]


def _check_disp(family, disp):
    if _family(family)['n_disp'] and disp is None:
        raise ValueError("family %r needs the dispersion parameter theta" % family)


def _glmm_modes(Z, y, f, d, b0=None, max_iter=100, tol=1e-10, family='binomial', info=None, disp=None):
    """Newton's method (sparse Hessian, step halving) for the conditional modes;
    d holds each column's prior variance; disp is the dispersion (negbin theta)."""
    fam = _family(family)
    _check_disp(family, disp)
    d_inv = 1.0 / d

    def objective(b):
        return np.sum(fam['loglik'](y, f + Z @ b, disp)) - 0.5 * np.sum(d_inv * b ** 2)

    b = np.zeros(Z.shape[1]) if b0 is None else b0.copy()
    obj = objective(b)
    converged = False
    for it in range(max_iter):
        eta = f + Z @ b
        grad = Z.T @ fam['grad'](y, eta, disp) - d_inv * b
        H = (Z.T @ sparse.diags(fam['W'](y, eta, disp)) @ Z + sparse.diags(d_inv)).tocsc()
        step = sparse.linalg.spsolve(H, grad)
        t = 1.0
        while t > 1e-8:
            new_obj = objective(b + t * step)
            if new_obj >= obj - 1e-12 * abs(obj):
                break
            t /= 2
        b, obj = b + t * step, new_obj
        if np.max(np.abs(t * step)) < tol:
            converged = True
            break
    if info is not None:
        info['modes_converged'] = converged
        info['modes_iterations'] = it + 1
    return b


def glmm_conditional_modes(Z_idxs, qs, y, f, sig2bs, max_iter=100, tol=1e-10, family='binomial', info=None,
                           theta=None):
    """Conditional modes of crossed GLMM random intercepts (what lme4::ranef
    returns for glmer): maximise sum_i loglik(y_i | eta_i) - sum_k |b_k|^2 / (2 sig2bs[k]),
    eta = f + sum_k Z_k b_k, by Newton's method with sparse Hessians and step
    halving. ``family`` is 'binomial' (logit), 'binomial_probit', 'poisson' (log)
    or 'negbin' (NB2, log link; needs the dispersion ``theta``). Returns b
    stacked as [b_0 (qs[0]), b_1 (qs[1]), ...]. A dict ``info`` receives
    'modes_converged' and 'modes_iterations'."""
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    d = np.repeat(np.asarray(sig2bs, dtype=np.float64), qs)
    return _glmm_modes(_crossed_design(Z_idxs, qs), y, f, d, max_iter=max_iter, tol=tol, family=family,
                       info=info, disp=theta)


def _glmm_laplace_nll_full(Z, y, f, d, b0=None, family='binomial', disp=None):
    """Full-data Laplace NLL of the GLMM with f as offset, and the modes:
    -l(b) + b' D^-1 b / 2 + log|I + D^1/2 Z' W Z D^1/2| / 2 (lme4's deviance / 2 for
    the canonical links; with the observed information W, as glmmTMB, for the others)."""
    fam = _family(family)
    b = _glmm_modes(Z, y, f, d, b0, family=family, disp=disp)
    eta = f + Z @ b
    sD = sparse.diags(np.sqrt(d))
    M = (sparse.identity(Z.shape[1]) + sD @ Z.T @ sparse.diags(fam['W'](y, eta, disp)) @ Z @ sD).tocsc()
    logdet = np.sum(np.log(np.abs(sparse.linalg.splu(M).U.diagonal())))  # M is SPD
    nll = -np.sum(fam['loglik'](y, eta, disp)) + 0.5 * np.sum(b ** 2 / d) + 0.5 * logdet
    return nll, b


# Posterior variances with crossed factors: the factor with the most levels is
# eliminated exactly (its block of Z'WZ + D^-1 is diagonal) and the Schur complement
# over the other factors' levels is inverted densely, if those levels number at most
# SCHUR_MAX_Q; otherwise the diagonal of the inverse is found by sparse LU solves.
SCHUR_MAX_Q = 4000


def _lu_diag_of_inverse(M, block=256):
    """Diagonal of M^-1 (sparse, nonsingular) by one sparse LU factorisation and
    solves against blocks of identity columns (M.shape[0] solves in all)."""
    q = M.shape[0]
    lu = sparse.linalg.splu(sparse.csc_matrix(M))
    out = np.empty(q)
    for s in range(0, q, block):
        e = min(s + block, q)
        rhs = np.zeros((q, e - s))
        rhs[np.arange(s, e), np.arange(e - s)] = 1.0
        out[s:e] = lu.solve(rhs)[np.arange(s, e), np.arange(e - s)]
    return out


def _posterior_var(Z_idxs, qs, w, sig2bs, block=1024):
    """diag((Z' diag(w) Z + D^-1)^-1) for (crossed) random intercepts, stacked as
    [factor 0 (qs[0]), factor 1, ...]. A factor whose variance is 0 has posterior
    variance 0 and is left out. With levels A of the largest factor and R of the
    others, M = [[A, B], [B', C]] with A diagonal, so
    diag(M^-1)_A = 1/a + rowsums((A^-1 B) S^-1 * (A^-1 B)) and diag(M^-1)_R = diag(S^-1),
    S = C - B' A^-1 B (dense, |R| x |R|)."""
    from scipy.linalg import cho_factor, cho_solve
    sig2bs = np.atleast_1d(np.asarray(sig2bs, dtype=np.float64))
    qs = [int(q) for q in np.atleast_1d(qs)]
    starts = np.r_[0, np.cumsum(qs)]
    out = np.zeros(starts[-1])
    active = [k for k in range(len(qs)) if sig2bs[k] > 0]
    if not active:
        return out
    Zs = {k: get_dummies(np.asarray(Z_idxs[k]), qs[k]).tocsr().astype(np.float64) for k in active}
    w = np.asarray(w, dtype=np.float64)
    W = sparse.diags(w)
    k0 = max(active, key=lambda k: qs[k])
    rest = [k for k in active if k != k0]
    a = np.asarray(Zs[k0].T @ w).reshape(-1) + 1.0 / sig2bs[k0]  # Z_k0 is 0/1 with one 1 per row
    if not rest:
        out[starts[k0]:starts[k0 + 1]] = 1.0 / a
        return out
    Zr = sparse.hstack([Zs[k] for k in rest]).tocsr()
    d_r = np.concatenate([np.full(qs[k], sig2bs[k]) for k in rest])
    qr = Zr.shape[1]
    if qr > SCHUR_MAX_Q:
        Z = sparse.hstack([Zs[k0], Zr]).tocsr()
        diag = _lu_diag_of_inverse(Z.T @ W @ Z + sparse.diags(np.r_[np.full(qs[k0], sig2bs[k0]), d_r] ** -1.0))
        v0, vr = diag[:qs[k0]], diag[qs[k0]:]
    else:
        B = (Zs[k0].T @ W @ Zr).tocsr()
        G = (sparse.diags(1.0 / a) @ B).tocsr()
        S = (Zr.T @ W @ Zr).toarray() + np.diag(1.0 / d_r) - (B.T @ G).toarray()
        S_inv = cho_solve(cho_factor(S, lower=True), np.eye(qr))
        v0 = 1.0 / a
        for s in range(0, G.shape[0], block):
            Gb = G[s:s + block]
            v0[s:s + block] += np.asarray((Gb @ S_inv) * Gb.toarray()).sum(axis=1)
        vr = np.diag(S_inv).copy()
    out[starts[k0]:starts[k0 + 1]] = v0
    pos = 0
    for k in rest:
        out[starts[k]:starts[k + 1]] = vr[pos:pos + qs[k]]
        pos += qs[k]
    return out


def lmm_posterior_var(Z_idxs, qs, sig2e, sig2bs):
    """Posterior (conditional) variances of Gaussian random intercepts given y,
    the variance components and f: the diagonal of (Z'Z / sig2e + D^-1)^-1, what
    lme4 reports as ``attr(ranef(fit, condVar = TRUE)[[k]], "postVar")``. Returned
    stacked as [factor 0 (qs[0]), factor 1 (qs[1]), ...]. With crossed factors it
    inverts a dense matrix over the levels of all factors but the largest; if those
    exceed SCHUR_MAX_Q it uses sparse LU solves, one per level (slow when the
    factors are densely crossed)."""
    n = len(np.asarray(Z_idxs[0]))
    return _posterior_var(Z_idxs, qs, np.full(n, 1.0 / float(sig2e)), sig2bs)


def glmm_posterior_var(Z_idxs, qs, y, f, sig2bs, b, family='binomial', theta=None):
    """Laplace posterior variances of GLMM random intercepts: the diagonal of
    (Z' W Z + D^-1)^-1 with W = -d^2 loglik / d eta^2 at the conditional modes b
    (eta = f + Z b; observed information, so W may depend on y and the
    dispersion ``theta`` for 'negbin'), as lme4's condVar for glmer. Stacked as in
    ``glmm_conditional_modes``; computed as in ``lmm_posterior_var``."""
    fam = _family(family)
    eta = np.asarray(f, dtype=np.float64) + _crossed_design(Z_idxs, qs) @ np.asarray(b, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return _posterior_var(Z_idxs, qs, fam['W'](y, eta, theta), sig2bs)


def glmm_marginal_mean(eta, var, family='binomial', n_nodes=30):
    """Mean of g^-1(eta + u) with u ~ N(0, var) elementwise: the population mean
    for rows whose random effects are unknown (unseen levels). Poisson and negbin (log link):
    exp(eta + var / 2). Probit: Phi(eta / sqrt(1 + var)). Binomial (logit): Gauss-Hermite quadrature with
    ``n_nodes`` nodes (relative error below 1e-6 for var <= 4). Rows with var = 0
    get g^-1(eta)."""
    fam = _family(family)
    eta = np.asarray(eta, dtype=np.float64)
    var = np.broadcast_to(np.asarray(var, dtype=np.float64), eta.shape)
    if family in ('poisson', 'negbin'):
        return np.exp(eta + var / 2)
    if family == 'binomial_probit':
        return ndtr(eta / np.sqrt(1 + var))
    x, w = np.polynomial.hermite.hermgauss(n_nodes)
    out = fam['mean'](eta)
    pos = var > 0
    if pos.any():
        nodes = eta[pos, None] + np.sqrt(2 * var[pos])[:, None] * x[None, :]
        out = out.copy()
        out[pos] = expit(nodes) @ w / np.sqrt(np.pi)
    return out


def glmm_laplace_nll_full(Z_idxs, qs, y, f, sig2bs, family='binomial', theta=None):
    """Full-data Laplace NLL (lme4::glmer(nAGQ = 1)'s deviance / 2; glmmTMB's
    negative log-likelihood for 'negbin' (nbinom2) and 'binomial_probit') at given
    variance components (and dispersion ``theta`` for 'negbin'), with f as an offset."""
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    d = np.repeat(np.asarray(sig2bs, dtype=np.float64), qs)
    return _glmm_laplace_nll_full(_crossed_design(Z_idxs, qs), y, f, d, family=family, disp=theta)[0]


def _central_grad(fun, x, h=1e-5):
    """Value and central-difference gradient of a scalar function."""
    x = np.asarray(x, dtype=np.float64)
    g = np.empty_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (fun(x + e) - fun(x - e)) / (2 * h)
    return fun(x), g


def _minimize_lbfgsb(fun, x0, bounds, pg_tol, jac=None):
    """L-BFGS-B with one restart, reporting the status of the result that is kept.

    An abnormal line search at a tight ftol usually means the optimum was reached to
    machine precision: restart once; if neither run reports success, accept a
    stationary point whose projected gradient (with respect to the parameters, here
    log-variances) is below the absolute tolerance ``pg_tol``. Returns
    (result, success, message)."""
    from scipy.optimize import minimize
    opts = {'ftol': 1e-14, 'gtol': 1e-9}
    res = minimize(fun, x0, method='L-BFGS-B', jac=jac, bounds=bounds, options=opts)
    success, message = bool(res.success), str(res.message)
    if not success:
        res2 = minimize(fun, res.x, method='L-BFGS-B', jac=jac, bounds=bounds, options=opts)
        if res2.fun <= res.fun:
            res = res2
        # status of the result that is kept, not of the last run
        success, message = bool(res.success), str(res.message)
        if not success:
            lo = np.array([b[0] for b in bounds])
            hi = np.array([b[1] for b in bounds])
            g = np.asarray(res.jac)
            pg = np.where((res.x <= lo + 1e-8) & (g > 0) | (res.x >= hi - 1e-8) & (g < 0), 0.0, g)
            pg_max = float(np.max(np.abs(pg)))
            success = pg_max < pg_tol
            message += ' (projected gradient %.2g)' % pg_max
    return res, success, message


def glmm_refit_variances(Z_idxs, qs, y, f, sig2bs_init, min_sig2=1e-6, max_sig2=1e3, family='binomial',
                         info=None, theta_init=1.0, min_theta=1e-3, max_theta=1e6, pg_tol=1e-4):
    """Re-estimate (crossed) GLMM random-intercept variances after training:
    holding the network output f fixed as an offset, maximise the full-data
    Laplace likelihood over the variances (what lme4::glmer(nAGQ = 1) does with
    f as an offset). The minibatch loss alone gives biased estimates (each
    batch sees only the members of a group that fall in it, which matters when
    levels are spread thinly across batches; the direction depends on the batch
    composition), so the variances are re-estimated on the full data.

    Families without a dispersion parameter: optimises log-variances with
    bounded Nelder-Mead from sig2bs_init and returns (sig2bs, nll).

    'negbin': optimises (log sig2b..., log theta) jointly from (sig2bs_init,
    theta_init), as glmmTMB(family = nbinom2) with f as an offset, and returns
    (sig2bs, theta, nll). Bounded Nelder-Mead for up to 2 parameters, otherwise
    L-BFGS-B with central-difference gradients (Nelder-Mead slows down with the
    dimension); the reported status is that of the result kept."""
    from scipy.optimize import minimize
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    Z = _crossed_design(Z_idxs, qs)
    qs = np.asarray(qs)
    has_disp = _family(family)['n_disp'] > 0
    K = len(np.atleast_1d(sig2bs_init))
    state = {'b': None}

    def nll(x):
        d = np.repeat(np.exp(x[:K]), qs)
        disp = np.exp(x[K]) if has_disp else None
        value, state['b'] = _glmm_laplace_nll_full(Z, y, f, d, state['b'], family=family, disp=disp)
        return value

    x0 = np.log(np.clip(np.asarray(sig2bs_init, dtype=np.float64).reshape(-1), min_sig2 * 10, max_sig2 / 10))
    bounds = [(np.log(min_sig2), np.log(max_sig2))] * len(x0)
    if has_disp:
        x0 = np.r_[x0, np.log(np.clip(float(theta_init), min_theta * 10, max_theta / 10))]
        bounds.append((np.log(min_theta), np.log(max_theta)))
    if has_disp and len(x0) >= 3:
        res, success, message = _minimize_lbfgsb(lambda x: _central_grad(nll, x), x0, bounds, pg_tol,
                                                 jac=True)
    else:
        res = minimize(nll, x0, method='Nelder-Mead', bounds=bounds,
                       options={'xatol': 1e-6, 'fatol': 1e-10, 'maxiter': 400 * len(x0),
                                'maxfev': 800 * len(x0)})
        success, message = bool(res.success), str(res.message)
    if info is not None:
        info['refit_success'] = success
        info['refit_message'] = message
    if has_disp:
        return np.exp(res.x[:K]), float(np.exp(res.x[K])), float(res.fun)
    return np.exp(res.x), float(res.fun)


def _lmm_nll_full(Z, ZtZ, r, rtr, qs, log_s2):
    """Exact Gaussian NLL of r ~ N(0, s2e I + Z D Z') for random intercepts,
    via Woodbury with M = Z'Z / s2e + D^-1 (q x q, sparse)."""
    s2e = np.exp(log_s2[0])
    d = np.repeat(np.exp(log_s2[1:]), qs)
    M = (ZtZ / s2e + sparse.diags(1.0 / d)).tocsc()
    u = Z.T @ r / s2e
    if M.nnz == M.shape[0]:  # one grouping factor: M is diagonal
        m = M.diagonal()
        logdet_M, quad = np.sum(np.log(m)), u @ (u / m)
    else:
        lu = sparse.linalg.splu(M)
        logdet_M = np.sum(np.log(np.abs(lu.U.diagonal())))
        quad = u @ lu.solve(u)
    n = r.shape[0]
    return 0.5 * (n * np.log(2 * np.pi) + n * np.log(s2e) + np.sum(np.log(d)) + logdet_M
                  + rtr / s2e - quad)


def lmm_nll_full(Z_idxs, qs, r, sig2e, sig2bs):
    """Full-data Gaussian NLL of the residuals r = y - f(X) under crossed random
    intercepts with variances sig2bs and residual variance sig2e."""
    Z = _crossed_design(Z_idxs, qs)
    r = np.asarray(r, dtype=np.float64)
    log_s2 = np.log(np.r_[sig2e, np.atleast_1d(sig2bs)].astype(np.float64))
    return float(_lmm_nll_full(Z, (Z.T @ Z).tocsr(), r, r @ r, np.asarray(qs), log_s2))


def lmm_refit_variances(Z_idxs, qs, y, f, sig2e_init, sig2bs_init, min_sig2=1e-6, max_sig2=1e4, info=None,
                        pg_tol=1e-4):
    """Re-estimate the residual and (crossed) random-intercept variances after
    training: holding the network output f fixed as an offset, maximise the exact
    full-data Gaussian likelihood (what lme4::lmer(REML = FALSE) does with f as an
    offset). Returns (sig2e, sig2bs, nll)."""
    r = np.asarray(y, dtype=np.float64) - np.asarray(f, dtype=np.float64)
    Z = _crossed_design(Z_idxs, qs)
    ZtZ, rtr, qs = (Z.T @ Z).tocsr(), r @ r, np.asarray(qs)

    def nll(log_s2):
        return _lmm_nll_full(Z, ZtZ, r, rtr, qs, log_s2)

    x0 = np.log(np.clip(np.r_[sig2e_init, np.atleast_1d(sig2bs_init)].astype(np.float64),
                        min_sig2 * 10, max_sig2 / 10))
    bounds = [(np.log(min_sig2), np.log(max_sig2))] * len(x0)
    res, success, message = _minimize_lbfgsb(nll, x0, bounds, pg_tol)
    if info is not None:
        info['refit_success'] = success
        info['refit_message'] = message
    # a variance on its lower bound is an estimate of 0
    s2 = np.exp(res.x)
    s2[1:][res.x[1:] <= np.log(min_sig2) + 1e-6] = 0.0
    return float(s2[0]), s2[1:], float(res.fun)


def calc_b_hat(X_train, y_train, y_pred_tr, qs, q_spatial, sig2e, sig2bs, sig2bs_spatial,
    Z_non_linear, model, ls, mode, rhos, est_cors, dist_matrix, weibull_ests, sample_n_train=10000,
    info=None):
    experimental = False
    if mode in ['intercepts', 'spatial_and_categoricals']:
        if Z_non_linear or len(qs) > 1 or mode == 'spatial_and_categoricals':
            delta_loc = 0
            if mode == 'spatial_and_categoricals':
                delta_loc = 1
            gZ_trains = []
            for k in range(len(sig2bs)):
                gZ_train = get_dummies(X_train['z' + str(k + delta_loc)].values, qs[k])
                if Z_non_linear:
                    W_est = model.get_layer('Z_embed' + str(k)).get_weights()[0]
                    gZ_train = gZ_train @ W_est
                gZ_trains.append(gZ_train)
            if Z_non_linear:
                if X_train.shape[0] > 10000:
                    samp = np.random.choice(X_train.shape[0], 10000, replace=False)
                else:
                    samp = np.arange(X_train.shape[0])
                gZ_train = np.hstack(gZ_trains)
                gZ_train = gZ_train[samp]
                n_cats = ls
            else:
                gZ_train = sparse.hstack(gZ_trains)
                n_cats = qs
                samp = np.arange(X_train.shape[0])
                if not experimental:
                    # in spatial_and_categoricals increase this as you can
                    if mode == 'spatial_and_categoricals' and X_train.shape[0] > sample_n_train:
                        samp = np.random.choice(X_train.shape[0], sample_n_train, replace=False)
                    elif X_train.shape[0] > 100000:
                        # Z linear, multiple categoricals, V is relatively sparse, will solve with sparse.linalg.cg
                        # consider sampling or "inducing points" approach if matrix is huge
                        # samp = np.random.choice(X_train.shape[0], 100000, replace=False)
                        pass
                gZ_train = gZ_train.tocsr()[samp]
            if not experimental:
                D = get_D_est(n_cats, sig2bs)
                V = gZ_train @ D @ gZ_train.T + sparse.eye(gZ_train.shape[0]) * sig2e
                if mode == 'spatial_and_categoricals':
                    gZ_train_spatial = get_dummies(X_train['z0'].values, q_spatial)
                    D_spatial = sig2bs_spatial[0] * np.exp(-dist_matrix / (2 * sig2bs_spatial[1]))
                    gZ_train_spatial = gZ_train_spatial[samp]
                    V += gZ_train_spatial @ D_spatial @ gZ_train_spatial.T
                    gZ_train = sparse.hstack([gZ_train, gZ_train_spatial])
                    D = sparse.block_diag((D, D_spatial))
                    V_inv_y = np.linalg.solve(V, y_train.values[samp] - y_pred_tr[samp])
                else:
                    if Z_non_linear:
                        V_inv_y = np.linalg.solve(V, y_train.values[samp] - y_pred_tr[samp])
                    else:
                        V_inv_y = _cg_solve(V, y_train.values[samp] - y_pred_tr[samp], info)
                b_hat = D @ gZ_train.T @ V_inv_y
            else:
                if mode == 'spatial_and_categoricals':
                    raise ValueError('experimental inverse not yet implemented in this mode')
                D_inv = get_D_est(n_cats, 1 / sig2bs)
                A = gZ_train.T @ gZ_train / sig2e + D_inv
                b_hat = np.linalg.inv(A.toarray()) @ gZ_train.T / sig2e @ (y_train.values[samp] - y_pred_tr[samp])
                b_hat = np.asarray(b_hat).reshape(gZ_train.shape[1])
        else:
            b_hat = single_random_intercept_b_hat(X_train, y_train, y_pred_tr, qs, sig2e, sig2bs)
    elif mode == 'slopes':
        q = qs[0]
        Z0 = get_dummies(X_train['z0'], q)
        t = X_train['t'].values
        N = X_train.shape[0]
        Z_list = [Z0]
        for k in range(1, len(sig2bs)):
            Z_list.append(sparse.spdiags(t ** k, 0, N, N) @ Z0)
        gZ_train = sparse.hstack(Z_list)
        cov_mat = get_cov_mat(sig2bs, rhos, est_cors)
        if not experimental:
            D = sparse.kron(cov_mat, sparse.eye(q))
            V = gZ_train @ D @ gZ_train.T + sparse.eye(gZ_train.shape[0]) * sig2e
            V_inv_y = _cg_solve(V, y_train.values - y_pred_tr, info)
            b_hat = D @ gZ_train.T @ V_inv_y
        else:
            D = sparse.kron(cov_mat, np.eye(q))
            D_inv = np.linalg.inv(D)
            A = gZ_train.T @ gZ_train / sig2e + D_inv
            b_hat = np.linalg.inv(A) @ gZ_train.T / sig2e @ (y_train.values - y_pred_tr)
            b_hat = np.asarray(b_hat).reshape(gZ_train.shape[1])
    elif mode == 'glmm' and len(qs) > 1:
        # crossed random intercepts: conditional modes (posterior mean is intractable)
        Z_idxs = [X_train['z' + str(k)].values for k in range(len(qs))]
        b_hat = glmm_conditional_modes(Z_idxs, qs, y_train.values, y_pred_tr, sig2bs)
    elif mode == 'glmm':
        # one random intercept: posterior mean of b_i on the paper's 5-point
        # Gauss-Hermite grid, in log space (the plain form underflowed to 0/0 once
        # a cluster had thousands of rows). The grid is not adaptive, so for large
        # clusters b_i stays close to a grid point sqrt(2 sig2b) x_k; the LMMNN
        # estimator uses Laplace conditional modes instead.
        nGQ = 5
        x_ks, w_ks = np.polynomial.hermite.hermgauss(nGQ)
        s_k = np.sqrt(2) * np.sqrt(sig2bs[0]) * x_ks
        z = X_train['z0'].values
        y_all = y_train.values
        b_hat = np.zeros(qs[0])
        for i in np.unique(z):
            i_vec = z == i
            y_i, f_i = y_all[i_vec], y_pred_tr[i_vec]
            log_k = (np.dot(y_i, f_i) + y_i.sum() * s_k
                     - np.logaddexp(0, f_i[:, None] + s_k[None, :]).sum(0) + np.log(w_ks))
            w = np.exp(log_k - log_k.max())
            b_hat[i] = np.dot(w, s_k) / w.sum()
    elif mode == 'spatial':
        gZ_train = get_dummies(X_train['z0'].values, q_spatial)
        D = sig2bs_spatial[0] * np.exp(-dist_matrix / (2 * sig2bs_spatial[1]))
        N = gZ_train.shape[0]
        # increase this as you can
        if X_train.shape[0] > sample_n_train:
            samp = np.random.choice(X_train.shape[0], sample_n_train, replace=False)
        else:
            samp = np.arange(X_train.shape[0])
        gZ_train = gZ_train[samp]
        V = gZ_train @ D @ gZ_train.T + np.eye(gZ_train.shape[0]) * sig2e
        V_inv_y = np.linalg.solve(V, y_train.values[samp] - y_pred_tr[samp])
        b_hat = D @ gZ_train.T @ V_inv_y
        # A = gZ_train.T @ gZ_train / sig2e + D_inv
        # A_inv_Zt = np.linalg.inv(A) @ gZ_train.T
        # b_hat = A_inv_Zt / sig2e @ (y_train.values[samp] - y_pred_tr[samp])
        # b_hat = np.asarray(b_hat).reshape(gZ_train.shape[1])
    elif mode == 'spatial_embedded':
        loc_df = X_train[['D1', 'D2']]
        last_layer = Model(inputs = model.input[2], outputs = model.layers[-2].output)
        gZ_train = last_layer.predict([loc_df])
        if X_train.shape[0] > sample_n_train:
            samp = np.random.choice(X_train.shape[0], sample_n_train, replace=False)
        else:
            samp = np.arange(X_train.shape[0])
        gZ_train = gZ_train[samp]
        n_cats = ls
        D_inv = get_D_est(n_cats, 1 / sig2bs_spatial)
        A = gZ_train.T @ gZ_train / sig2e + D_inv
        b_hat = np.linalg.inv(A) @ gZ_train.T / sig2e @ (y_train.values[samp] - y_pred_tr[samp])
        b_hat = np.asarray(b_hat).reshape(gZ_train.shape[1])
    elif mode == 'survival':
        Hs = weibull_ests[0] * (y_train ** weibull_ests[1])
        b_hat = []
        for i in range(qs[0]):
            i_vec = X_train['z0'] == i
            D_i = X_train['C0'][i_vec].sum()
            A_i = 1 / sig2bs[0] + D_i
            C_i = 1 / sig2bs[0] + np.sum(Hs[i_vec] * np.exp(y_pred_tr[i_vec]))
            b_i = A_i / C_i
            b_hat.append(b_i)
        b_hat = np.array(b_hat)
    return b_hat

def single_random_intercept_b_hat(X_train, y_train, y_pred_tr, qs, sig2e, sig2bs):
    pred_df = pd.DataFrame({'z0': X_train['z0'], 'true': y_train, 'pred': y_pred_tr})
    y_train_bar = pred_df.groupby('z0')['true'].mean()
    y_pred_bar = pred_df.groupby('z0')['pred'].mean()
    ns = pred_df.groupby('z0').size()
    y_train_bar = y_train_bar.reindex(np.arange(qs[0]), fill_value=0)
    y_pred_bar = y_pred_bar.reindex(np.arange(qs[0]), fill_value=0)
    ns = ns.reindex(np.arange(qs[0]), fill_value=0)
    b_hat = ns * sig2bs[0] * (y_train_bar - y_pred_bar) / (sig2e + ns * sig2bs[0])
    b_hat = np.array(b_hat)
    return b_hat

