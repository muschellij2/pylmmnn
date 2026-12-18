import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln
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


# GLMM families with their canonical link: log-likelihood (including constants,
# as lme4 reports it), mean and W = -d^2 loglik / d eta^2
GLMM_FAMILIES = {
    'binomial': dict(loglik=lambda y, eta: y * eta - np.logaddexp(0, eta),
                     mean=_sigmoid, W=lambda eta: _sigmoid(eta) * (1 - _sigmoid(eta))),
    'poisson': dict(loglik=lambda y, eta: y * eta - np.exp(eta) - gammaln(y + 1),
                    mean=np.exp, W=np.exp),
}


def _family(family):
    if family not in GLMM_FAMILIES:
        raise ValueError("family must be one of %s" % (tuple(GLMM_FAMILIES),))
    return GLMM_FAMILIES[family]


def _glmm_modes(Z, y, f, d, b0=None, max_iter=100, tol=1e-10, family='binomial', info=None):
    """Newton's method (sparse Hessian, step halving) for the conditional modes;
    d holds each column's prior variance."""
    fam = _family(family)
    d_inv = 1.0 / d

    def objective(b):
        return np.sum(fam['loglik'](y, f + Z @ b)) - 0.5 * np.sum(d_inv * b ** 2)

    b = np.zeros(Z.shape[1]) if b0 is None else b0.copy()
    obj = objective(b)
    converged = False
    for it in range(max_iter):
        eta = f + Z @ b
        grad = Z.T @ (y - fam['mean'](eta)) - d_inv * b
        H = (Z.T @ sparse.diags(fam['W'](eta)) @ Z + sparse.diags(d_inv)).tocsc()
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


def glmm_conditional_modes(Z_idxs, qs, y, f, sig2bs, max_iter=100, tol=1e-10, family='binomial', info=None):
    """Conditional modes of crossed GLMM random intercepts (what lme4::ranef
    returns for glmer): maximise sum_i loglik(y_i | eta_i) - sum_k |b_k|^2 / (2 sig2bs[k]),
    eta = f + sum_k Z_k b_k, by Newton's method with sparse Hessians and step
    halving. ``family`` is 'binomial' (logit) or 'poisson' (log). Returns b
    stacked as [b_0 (qs[0]), b_1 (qs[1]), ...]. A dict ``info`` receives
    'modes_converged' and 'modes_iterations'."""
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    d = np.repeat(np.asarray(sig2bs, dtype=np.float64), qs)
    return _glmm_modes(_crossed_design(Z_idxs, qs), y, f, d, max_iter=max_iter, tol=tol, family=family,
                       info=info)


def _glmm_laplace_nll_full(Z, y, f, d, b0=None, family='binomial'):
    """Full-data Laplace NLL of the GLMM with f as offset, and the modes:
    -l(b) + b' D^-1 b / 2 + log|I + D^1/2 Z' W Z D^1/2| / 2 (lme4's deviance / 2)."""
    fam = _family(family)
    b = _glmm_modes(Z, y, f, d, b0, family=family)
    eta = f + Z @ b
    sD = sparse.diags(np.sqrt(d))
    M = (sparse.identity(Z.shape[1]) + sD @ Z.T @ sparse.diags(fam['W'](eta)) @ Z @ sD).tocsc()
    logdet = np.sum(np.log(np.abs(sparse.linalg.splu(M).U.diagonal())))  # M is SPD
    nll = -np.sum(fam['loglik'](y, eta)) + 0.5 * np.sum(b ** 2 / d) + 0.5 * logdet
    return nll, b


def glmm_laplace_nll_full(Z_idxs, qs, y, f, sig2bs, family='binomial'):
    """Full-data Laplace NLL (lme4::glmer(nAGQ = 1)'s deviance / 2) at given
    variance components, with f as an offset."""
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    d = np.repeat(np.asarray(sig2bs, dtype=np.float64), qs)
    return _glmm_laplace_nll_full(_crossed_design(Z_idxs, qs), y, f, d, family=family)[0]


def glmm_refit_variances(Z_idxs, qs, y, f, sig2bs_init, min_sig2=1e-6, max_sig2=1e3, family='binomial',
                         info=None):
    """Re-estimate (crossed) GLMM random-intercept variances after training:
    holding the network output f fixed as an offset, maximise the full-data
    Laplace likelihood over the variances (what lme4::glmer(nAGQ = 1) does with
    f as an offset). The minibatch loss alone biases these downward when levels
    are spread thinly across batches. Optimises log-variances with bounded
    Nelder-Mead from sig2bs_init. Returns (sig2bs, nll)."""
    from scipy.optimize import minimize
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f, dtype=np.float64)
    Z = _crossed_design(Z_idxs, qs)
    qs = np.asarray(qs)
    state = {'b': None}

    def nll(log_s2):
        d = np.repeat(np.exp(log_s2), qs)
        value, state['b'] = _glmm_laplace_nll_full(Z, y, f, d, state['b'], family=family)
        return value

    x0 = np.log(np.clip(np.asarray(sig2bs_init, dtype=np.float64), min_sig2 * 10, max_sig2 / 10))
    bounds = [(np.log(min_sig2), np.log(max_sig2))] * len(x0)
    res = minimize(nll, x0, method='Nelder-Mead', bounds=bounds,
                   options={'xatol': 1e-6, 'fatol': 1e-10, 'maxiter': 400 * len(x0), 'maxfev': 800 * len(x0)})
    if info is not None:
        info['refit_success'] = bool(res.success)
        info['refit_message'] = str(res.message)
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
    from scipy.optimize import minimize
    r = np.asarray(y, dtype=np.float64) - np.asarray(f, dtype=np.float64)
    Z = _crossed_design(Z_idxs, qs)
    ZtZ, rtr, qs = (Z.T @ Z).tocsr(), r @ r, np.asarray(qs)

    def nll(log_s2):
        return _lmm_nll_full(Z, ZtZ, r, rtr, qs, log_s2)

    x0 = np.log(np.clip(np.r_[sig2e_init, np.atleast_1d(sig2bs_init)].astype(np.float64),
                        min_sig2 * 10, max_sig2 / 10))
    bounds = [(np.log(min_sig2), np.log(max_sig2))] * len(x0)
    res = minimize(nll, x0, method='L-BFGS-B', bounds=bounds, options={'ftol': 1e-14, 'gtol': 1e-9})
    success, message = bool(res.success), str(res.message)
    if not success:
        # an abnormal line search at this tight ftol usually means the optimum was
        # reached to machine precision: restart once and check the projected gradient
        res2 = minimize(nll, res.x, method='L-BFGS-B', bounds=bounds, options={'ftol': 1e-14, 'gtol': 1e-9})
        if res2.fun <= res.fun:
            res = res2
        # status of the result that is kept, not of the last run
        success, message = bool(res.success), str(res.message)
        if not success:
            # accept a stationary point: projected gradient of the NLL with respect to the
            # log-variances below an absolute tolerance (independent of the size of the NLL)
            lo, hi = np.log(min_sig2), np.log(max_sig2)
            g = np.asarray(res.jac)
            pg = np.where((res.x <= lo + 1e-8) & (g > 0) | (res.x >= hi - 1e-8) & (g < 0), 0.0, g)
            pg_max = float(np.max(np.abs(pg)))
            success = pg_max < pg_tol
            message += ' (projected gradient %.2g)' % pg_max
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

