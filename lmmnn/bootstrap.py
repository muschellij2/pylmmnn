"""Bootstrap intervals for the variance components that retrain the network.

The Wald intervals of ``LMMNN.variance_summary()`` treat the fitted f(X) as known.
These bootstraps refit the whole model, network included, on resampled data, so
their intervals also carry the uncertainty from training f. They cost B full fits.

Two resampling schemes:

* ``'parametric'``: y* = f_hat(X) + Z b* (+ e*), with b* and e* drawn from the
  fitted variance components (and, for GLMMs, y* drawn from the family with
  that linear predictor); X and the grouping are kept.
* ``'cluster'``: levels of the (single) grouping factor are resampled with
  replacement, with all their rows; a level drawn twice enters as two levels.

Intervals are formed on the log scale (variances, theta) or logit scale (ICCs)
and mapped back: basic, bias-corrected normal and percentile. No interval type
is singled out yet; simulations comparing them are in progress.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from lmmnn.calc_b_hat import GLMM_FAMILIES

INTERVAL_COLUMNS = ['estimate', 'bias_corrected', 'n_boot',
                    'basic_lower', 'basic_upper', 'normal_lower', 'normal_upper',
                    'percentile_lower', 'percentile_upper']
MIN_DRAWS = 5


def _g(x, icc):
    x = np.asarray(x, np.float64)
    return np.log(x / (1 - x)) if icc else np.log(x)


def _ginv(t, icc):
    t = np.asarray(t, np.float64)
    return 1 / (1 + np.exp(-t)) if icc else np.exp(t)


def bootstrap_intervals(estimate, draws, level=0.95):
    """Basic, bias-corrected normal and percentile intervals from bootstrap draws.

    estimate : pandas Series of the original estimates, indexed by name
        ('residual', factor names, 'theta', 'icc:<factor>').
    draws : DataFrame (one row per bootstrap fit) with the same columns; NaN for a
        failed fit. Names starting with 'icc:' use the logit scale, others the log
        scale. Draws outside the scale's domain (0, or 1 for an ICC: a variance
        refit at its bound) are dropped, and ``n_boot`` counts those kept.

    With t = g(estimate), t*_b = g(draw_b), bias = mean(t*) - t, sd = sd(t*) and
    the quantiles q_lo, q_hi of t* at (1 -+ level) / 2:
      basic = [2t - q_hi, 2t - q_lo], normal = t - bias -+ z sd, percentile = [q_lo, q_hi],
    each mapped back by g^-1; ``bias_corrected`` = g^-1(t - bias). A row has NaN
    intervals when the estimate is outside the domain or fewer than 5 draws remain.
    """
    alpha = (1 - level) / 2
    z = norm.ppf(1 - alpha)
    rows = []
    for name, est in estimate.items():
        icc = str(name).startswith('icc:')
        d = draws[name].to_numpy(np.float64) if name in draws else np.array([])
        d = d[np.isfinite(d) & (d > 0) & ((d < 1) if icc else True)]
        row = dict(estimate=float(est), n_boot=int(d.size))
        ok = np.isfinite(est) and est > 0 and (est < 1 if icc else True) and d.size >= MIN_DRAWS
        if not ok:
            rows.append(row)
            continue
        t, tb = _g(est, icc), _g(d, icc)
        lo, hi = np.quantile(tb, [alpha, 1 - alpha])
        bias, sd = tb.mean() - t, tb.std(ddof=1)
        row['bias_corrected'] = float(_ginv(t - bias, icc))
        for kind, (a, b) in (('basic', (2 * t - hi, 2 * t - lo)),
                             ('normal', (t - bias - z * sd, t - bias + z * sd)),
                             ('percentile', (lo, hi))):
            row[kind + '_lower'], row[kind + '_upper'] = float(_ginv(a, icc)), float(_ginv(b, icc))
        rows.append(row)
    out = pd.DataFrame(rows, index=estimate.index).reindex(columns=INTERVAL_COLUMNS)
    out['n_boot'] = out['n_boot'].astype(int)
    out.index.name = None
    return out


def simulate_response(est, X, codes, rng):
    """One parametric-bootstrap response from fitted estimator ``est``."""
    eta = est._f(X).astype(np.float64)
    for k, name in enumerate(est.group_names_):
        b = rng.normal(0.0, np.sqrt(max(est.sigma2_b_[name], 0.0)), len(est.categories_[k]))
        eta = eta + b[codes[:, k]]
    n = eta.shape[0]
    if est.mode == 'intercepts':
        return eta + rng.normal(0.0, np.sqrt(est.sigma2_e_), n)
    mu = GLMM_FAMILIES[est.family]['mean'](eta)
    if est.family in ('binomial', 'binomial_probit'):
        return rng.binomial(1, mu).astype(np.float64)
    if est.family == 'poisson':
        return rng.poisson(mu).astype(np.float64)
    theta = est.theta_  # negbin (NB2): Poisson-gamma mixture, Var = mu + mu^2 / theta
    return rng.poisson(rng.gamma(theta, mu / theta)).astype(np.float64)


def _summary_names(est):
    return list(est.variance_summary().index)


def run_bootstrap(est, X, y, groups, B=200, kind='parametric', level=0.95, random_state=None):
    """See ``LMMNN.bootstrap_variances``."""
    from sklearn.base import clone
    if kind not in ('parametric', 'cluster'):
        raise ValueError("kind must be 'parametric' or 'cluster'")
    if getattr(est, 'variance_cov_', None) is None:
        raise ValueError("bootstrap_variances() needs a fitted model in 'intercepts' or 'glmm' mode "
                         "with refit_variances=True")
    B = int(B)
    if B < 1:
        raise ValueError("B must be at least 1")
    Xa = est._check_X(X)
    n = Xa.shape[0]
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.shape[0] != n:
        raise ValueError("`y` has %d rows, X has %d" % (y.shape[0], n))
    codes = est._encode_groups(groups, n, fit=False)
    for k, name in enumerate(est.group_names_):
        if (codes[:, k] < 0).any() or np.unique(codes[:, k]).size != len(est.categories_[k]):
            raise ValueError("`groups` must be the grouping the model was fit on: factor %r has "
                             "levels not seen in training, or training levels missing" % name)
    if kind == 'cluster' and len(est.group_names_) != 1:
        raise ValueError("kind='cluster' supports a single grouping factor")

    estimate = est.variance_summary()['estimate']
    names = list(estimate.index)
    gframe = pd.DataFrame(codes, columns=est.group_names_)
    members = [np.flatnonzero(codes[:, 0] == j) for j in range(len(est.categories_[0]))]
    children = np.random.SeedSequence(random_state).spawn(B)
    draws = np.full((B, len(names)), np.nan)
    n_failed = n_warned = 0
    for b, child in enumerate(children):
        rng = np.random.default_rng(child)
        seed = int(rng.integers(2 ** 31 - 1))
        if kind == 'parametric':
            Xb, yb, gb = Xa, simulate_response(est, Xa, codes, rng), gframe
        else:
            pick = rng.integers(len(members), size=len(members))
            idx = np.concatenate([members[j] for j in pick])
            Xb, yb = Xa[idx], y[idx]
            gb = pd.DataFrame({est.group_names_[0]: np.repeat(np.arange(len(pick)),
                                                              [members[j].size for j in pick])})
        m = clone(est).set_params(random_state=seed, verbose=0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                m.fit(Xb, yb, groups=gb)
                s = m.variance_summary()['estimate']
                draws[b] = s.reindex(names).to_numpy(np.float64)
            except Exception:  # noqa: BLE001 - a failed refit is recorded as missing
                n_failed += 1
        n_warned += any(issubclass(w.category, RuntimeWarning) for w in caught)
    draws = pd.DataFrame(draws, columns=names)
    est.bootstrap_draws_ = draws
    est.bootstrap_info_ = dict(kind=kind, B=B, level=level, random_state=random_state,
                               n_failed=n_failed, n_warned=n_warned)
    if n_failed:
        from lmmnn.estimator import LMMNNWarning
        warnings.warn("%d of %d bootstrap refits failed and were dropped." % (n_failed, B),
                      LMMNNWarning, stacklevel=3)
    return bootstrap_intervals(estimate, draws, level)
