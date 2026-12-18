"""Approximate standard errors and Wald intervals for variance components and ICCs.

The full-data refit maximises the marginal likelihood of the variance components with
the network output f(X) held fixed as an offset. These functions take the observed
information (the Hessian of that negative log-likelihood) with respect to the
log-variances at the refit, as lme4/glmmTMB-style Wald inference does for a known
fixed part. The network is treated as known: the intervals omit the uncertainty from
learning f (a bootstrap that retrains the network is needed for that).

Intervals are formed on the log scale for variances and on the logit scale for ICCs,
so they stay inside (0, inf) and (0, 1). A variance at its lower bound (an estimate
of 0) has no Wald interval: it is held fixed and its standard error is NaN.
"""
import numpy as np
from scipy import sparse
from scipy.stats import norm

from lmmnn.calc_b_hat import _crossed_design, _family, _glmm_laplace_nll_full, _lmm_nll_full

# latent-scale residual variance of the logistic distribution (binomial, logit link)
LOGISTIC_VARIANCE = np.pi ** 2 / 3
# latent-scale residual variance of the standard normal distribution (binomial, probit link)
PROBIT_VARIANCE = 1.0


def numeric_hessian(fun, x, h):
    """Central-difference Hessian of a scalar function at x (step h per coordinate)."""
    x = np.asarray(x, dtype=np.float64)
    p = x.size
    H = np.empty((p, p))
    f0 = fun(x)
    E = np.eye(p) * h
    for i in range(p):
        H[i, i] = (fun(x + E[i]) - 2 * f0 + fun(x - E[i])) / h ** 2
        for j in range(i):
            H[i, j] = H[j, i] = (fun(x + E[i] + E[j]) - fun(x + E[i] - E[j])
                                 - fun(x - E[i] + E[j]) + fun(x - E[i] - E[j])) / (4 * h ** 2)
    return H


def _log_cov(fun, log_theta, free, h):
    """Covariance of the log-variances: inverse Hessian over the free coordinates,
    NaN rows/columns for coordinates held at a bound."""
    p = log_theta.size
    cov = np.full((p, p), np.nan)
    idx = np.flatnonzero(free)
    if idx.size == 0:
        return cov, True

    def sub(z):
        x = log_theta.copy()
        x[idx] = z
        return fun(x)
    H = numeric_hessian(sub, log_theta[idx], h)
    H = (H + H.T) / 2
    try:
        evals = np.linalg.eigvalsh(H)
        ok = bool(np.all(np.isfinite(evals)) and evals.min() > 0)
        if ok:
            cov[np.ix_(idx, idx)] = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        ok = False
    return cov, ok


def lmm_variance_cov(Z_idxs, qs, r, sig2e, sig2bs, min_sig2=1e-6, h=1e-4):
    """Covariance of (log sig2e, log sig2b_1, ...) from the observed information of the
    exact Gaussian marginal likelihood of r = y - f(X) (crossed random intercepts).
    Returns (cov, ok): ok is False if the Hessian was not positive definite."""
    Z = _crossed_design(Z_idxs, qs)
    r = np.asarray(r, dtype=np.float64)
    ZtZ, rtr, qs = (Z.T @ Z).tocsr(), r @ r, np.asarray(qs)
    theta = np.r_[sig2e, np.atleast_1d(sig2bs)].astype(np.float64)
    free = theta > min_sig2 * (1 + 1e-6)
    return _log_cov(lambda x: _lmm_nll_full(Z, ZtZ, r, rtr, qs, x), np.log(np.maximum(theta, min_sig2)),
                    free, h)


def glmm_variance_cov(Z_idxs, qs, y, f, sig2bs, family='binomial', min_sig2=1e-6, h=1e-3, theta=None,
                      min_theta=1e-3, max_theta=1e6):
    """Covariance of (log sig2b_1, ...) from the observed information of the full-data
    Laplace likelihood (lme4::glmer(nAGQ = 1)) with f as an offset. For 'negbin' the
    dispersion is included: the covariance of (log sig2b_1, ..., log theta); a theta
    at one of its bounds is held fixed (NaN row and column)."""
    Z = _crossed_design(Z_idxs, qs)
    y, f, qs = np.asarray(y, np.float64), np.asarray(f, np.float64), np.asarray(qs)
    s2 = np.atleast_1d(np.asarray(sig2bs, np.float64))
    K = s2.size
    free = s2 > min_sig2 * (1 + 1e-6)
    s2 = np.maximum(s2, min_sig2)
    has_disp = _family(family)['n_disp'] > 0
    if has_disp:
        if theta is None:
            raise ValueError("family %r needs the dispersion parameter theta" % family)
        theta = float(theta)
        free = np.r_[free, min_theta * (1 + 1e-6) < theta < max_theta * (1 - 1e-6)]
        x0 = np.log(np.r_[s2, theta])
    else:
        x0 = np.log(s2)

    def unpack(x):
        return np.repeat(np.exp(x[:K]), qs), (np.exp(x[K]) if has_disp else None)
    d0, disp0 = unpack(x0)
    _, b_hat = _glmm_laplace_nll_full(Z, y, f, d0, family=family, disp=disp0)

    def fun(x):
        # warm start every evaluation at the modes of the refit: the steps are small
        d, disp = unpack(x)
        return _glmm_laplace_nll_full(Z, y, f, d, b_hat, family=family, disp=disp)[0]
    return _log_cov(fun, x0, free, h)


def variance_table(names, theta, log_cov, level=0.95):
    """Rows (name, estimate, std_error, lower, upper) for each variance."""
    z = norm.ppf(0.5 + level / 2)
    se_log = np.sqrt(np.diag(log_cov))
    rows = []
    for k, name in enumerate(names):
        est, s = float(theta[k]), float(se_log[k])
        if not np.isfinite(s):
            rows.append((name, est, np.nan, np.nan, np.nan))
            continue
        rows.append((name, est, est * s, est * np.exp(-z * s), est * np.exp(z * s)))
    return rows


def icc_table(group_names, theta, log_cov, residual, level=0.95):
    """Rows for ICC_k = s2b_k / (s2b_total + residual) per grouping factor, with
    delta-method intervals on the logit scale.

    theta and log_cov hold (s2e, s2b...) when ``residual`` is None (Gaussian, the
    residual variance is estimated), else (s2b...) with ``residual`` a fixed
    latent-scale constant (pi^2 / 3 for the logit link)."""
    z = norm.ppf(0.5 + level / 2)
    theta = np.asarray(theta, np.float64)
    off = 1 if residual is None else 0
    s2b = theta[off:]
    total = s2b.sum() + (theta[0] if residual is None else residual)
    rows = []
    for k, name in enumerate(group_names):
        icc = s2b[k] / total
        rest = total - s2b[k]
        # logit ICC_k = log s2b_k - log(rest); gradient with respect to the log-variances
        grad = np.zeros(theta.size)
        grad[off + k] = 1.0
        for j in range(theta.size):
            if j != off + k:
                grad[j] = -theta[j] / rest
        free = np.isfinite(np.diag(log_cov))
        if not free[off + k]:
            rows.append(('icc:' + name, float(icc), np.nan, np.nan, np.nan))
            continue
        g = grad[free]
        var = float(g @ log_cov[np.ix_(free, free)] @ g)
        lo, hi = np.log(icc / (1 - icc)) - z * np.sqrt(var), np.log(icc / (1 - icc)) + z * np.sqrt(var)
        se = icc * (1 - icc) * np.sqrt(var)
        rows.append(('icc:' + name, float(icc), float(se), float(1 / (1 + np.exp(-lo))),
                     float(1 / (1 + np.exp(-hi)))))
    return rows
