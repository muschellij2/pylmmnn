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
and mapped back: basic, bias-corrected normal and percentile. A fourth,
``normal_fb``, is the normal interval with a fallback at the boundary: when the
estimate is 0 or more than (1 - level)/2 of the draws are at the bound, the
log/logit scale cannot hold the draws and it is the percentile interval of all
draws, zeros included, on the natural scale. ``normal_fb`` is the recommended
interval and is also returned as ``lower``/``upper``: across the simulation
scenarios it had the best worst-case coverage of the four for the random-effect
variances and ICCs. The others are kept for comparison. Two known weak spots:
the residual variance when the network overfits (the bootstrap refits overfit
too, and coverage can fall far below nominal), and count families (Poisson
random-effect variance about 0.82 at 95%).

The same refit engine gives a parametric-bootstrap likelihood-ratio test of a zero
random-effect variance (``LMMNN.test_random_effect``). Refits can start from the
fitted weights (``warm_start``) and run in worker processes (``n_jobs``); each
refit's seeds depend only on its index, so results do not depend on ``n_jobs``.
Warm-started refits vary less than refits from scratch: in simulation the test's
size at 0.05 rose to 0.10 with 30 groups, so do not warm-start the test.

For the residual variance, whose retraining-bootstrap interval can undercover badly,
``LMMNN.residual_variance_crossfit`` gives a separate estimate: the K-fold
cross-fitted s2e minus a parametric-bootstrap estimate of the extra variance that
the out-of-fold network adds (Mendez & Lohr 2011), with a log-normal interval
whose SD is that of the bootstrap cross-fit estimates.
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from lmmnn.calc_b_hat import GLMM_FAMILIES

INTERVAL_COLUMNS = ['estimate', 'lower', 'upper', 'bias_corrected', 'n_boot',
                    'basic_lower', 'basic_upper', 'normal_lower', 'normal_upper',
                    'percentile_lower', 'percentile_upper', 'n_at_bound', 'boundary',
                    'normal_fb_lower', 'normal_fb_upper']
MIN_DRAWS = 5
# the refits' lower bound on a variance (min_sig2): the Gaussian refit reports a
# variance there as 0, the GLMM refit as the bound itself; both count as at the bound
VAR_BOUND = 1e-6 * (1 + 1e-3)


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

    ``n_at_bound`` counts finite draws at the lower bound: 0, or the refits' bound
    on a variance (1e-6, at which the GLMM refit stops); an ICC is at the bound when
    its factor's variance is. Such draws, and an estimate there, are treated as 0:
    dropped from the three intervals above, kept as 0 in ``normal_fb``. ``boundary`` is True
    when the estimate is 0 or n_at_bound exceeds (1 - level)/2 of the finite draws;
    then ``normal_fb`` is the natural-scale percentile interval of all finite draws,
    those at the bound included (its lower limit may be 0), and otherwise it equals
    ``normal``. It is defined when at least 5 finite draws exist, so it also covers
    an estimate of 0, which the other three cannot. ``lower``/``upper`` are
    ``normal_fb``, the recommended interval.
    """
    alpha = (1 - level) / 2
    z = norm.ppf(1 - alpha)
    rows = []
    for name, est in estimate.items():
        icc = str(name).startswith('icc:')
        d_all = draws[name].to_numpy(np.float64) if name in draws else np.array([])
        # at the bound: the variance itself, or for an ICC its factor's variance
        vname = str(name)[4:] if icc else name
        if vname in draws:
            v = draws[vname].to_numpy(np.float64)
            at0 = np.isfinite(v) & (v <= VAR_BOUND)
            est_at0 = vname in estimate and np.isfinite(estimate[vname]) and estimate[vname] <= VAR_BOUND
        else:
            at0 = np.isfinite(d_all) & (d_all <= 0)
            est_at0 = bool(np.isfinite(est) and est <= 0)
        fin = np.isfinite(d_all)
        d_all = np.where(at0, 0.0, d_all)[fin]
        at0 = at0[fin]
        d = d_all[~at0 & (d_all > 0) & ((d_all < 1) if icc else True)]
        n0 = int(at0.sum())
        est_reported = float(est)
        if est_at0:
            est = 0.0
        boundary = bool(np.isfinite(est) and (est <= 0 or (d_all.size and n0 > alpha * d_all.size)))
        row = dict(estimate=est_reported, n_boot=int(d.size), n_at_bound=n0, boundary=boundary)
        if boundary and d_all.size >= MIN_DRAWS:
            row['normal_fb_lower'], row['normal_fb_upper'] = (float(v) for v in np.quantile(d_all, [alpha, 1 - alpha]))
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
        if not boundary:
            row['normal_fb_lower'], row['normal_fb_upper'] = row['normal_lower'], row['normal_upper']
        rows.append(row)
    out = pd.DataFrame(rows, index=estimate.index).reindex(columns=INTERVAL_COLUMNS)
    out['lower'], out['upper'] = out['normal_fb_lower'], out['normal_fb_upper']
    out['n_boot'] = out['n_boot'].astype(int)
    out['n_at_bound'] = out['n_at_bound'].astype(int)
    out['boundary'] = out['boundary'].astype(bool)
    out.index.name = None
    return out


def _simulate(mode, family, f, codes, qs, s2b, s2e, theta, rng):
    """y = f + sum_k Z_k b_k (+ e), b_k ~ N(0, s2b[k]); for 'glmm' y from the family."""
    eta = np.asarray(f, np.float64).copy()
    for k in range(codes.shape[1]):
        b = rng.normal(0.0, np.sqrt(max(float(s2b[k]), 0.0)), qs[k])
        eta = eta + b[codes[:, k]]
    n = eta.shape[0]
    if mode == 'intercepts':
        return eta + rng.normal(0.0, np.sqrt(s2e), n)
    mu = GLMM_FAMILIES[family]['mean'](eta)
    if family in ('binomial', 'binomial_probit'):
        return rng.binomial(1, mu).astype(np.float64)
    if family == 'poisson':
        return rng.poisson(mu).astype(np.float64)
    # negbin (NB2): Poisson-gamma mixture, Var = mu + mu^2 / theta
    return rng.poisson(rng.gamma(theta, mu / theta)).astype(np.float64)


def simulate_response(est, X, codes, rng):
    """One parametric-bootstrap response from fitted estimator ``est``."""
    s2b = [est.sigma2_b_[k] for k in est.group_names_]
    return _simulate(est.mode, est.family, est._f(X), codes, [len(c) for c in est.categories_],
                     s2b, est.sigma2_e_, est.theta_, rng)


# ------------------------------------------------------- profile likelihood ratio
def _null_nll(mode, family, z_list, qs, y, f, keep):
    """Full-data NLL with f as an offset and only the factors in ``keep``."""
    from scipy.optimize import minimize_scalar
    from lmmnn.calc_b_hat import glmm_refit_variances, lmm_refit_variances
    zk, qk = [z_list[j] for j in keep], [qs[j] for j in keep]
    if mode == 'intercepts':
        if keep:
            s2e, s2b, nll = lmm_refit_variances(zk, qk, y, f, 1.0, np.ones(len(keep)))
            return nll, dict(s2e=s2e, s2b=list(s2b), theta=None)
        r = y - f
        s2e = float(np.mean(r ** 2))
        return 0.5 * r.size * (np.log(2 * np.pi * s2e) + 1.0), dict(s2e=s2e, s2b=[], theta=None)
    if keep:
        out = glmm_refit_variances(zk, qk, y, f, np.ones(len(keep)), family=family)
        if family == 'negbin':
            return out[2], dict(s2e=None, s2b=list(out[0]), theta=out[1])
        return out[1], dict(s2e=None, s2b=list(out[0]), theta=None)
    ll = GLMM_FAMILIES[family]['loglik']
    if family != 'negbin':
        return -float(np.sum(ll(y, f, None))), dict(s2e=None, s2b=[], theta=None)
    res = minimize_scalar(lambda lt: -float(np.sum(ll(y, f, np.exp(lt)))), bounds=(np.log(1e-3), np.log(1e6)),
                          method='bounded', options={'xatol': 1e-8})
    return float(res.fun), dict(s2e=None, s2b=[], theta=float(np.exp(res.x)))


def _full_nll(mode, family, z_list, qs, y, f):
    return _null_nll(mode, family, z_list, qs, y, f, list(range(len(z_list))))


def lr_statistic(mode, family, z_list, qs, y, f, factor):
    """2 (NLL without factor ``factor`` - NLL with all factors), both maximised over the
    variances with f as an offset (clipped at 0). Returns (statistic, null fit)."""
    keep = [j for j in range(len(z_list)) if j != factor]
    n0, null = _null_nll(mode, family, z_list, qs, y, f, keep)
    n1, _ = _full_nll(mode, family, z_list, qs, y, f)
    return max(0.0, 2.0 * (n0 - n1)), null


# ------------------------------------------------------------------ refit engine
_CTX = {}


def _init_worker(ctx, threads=1):
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(threads)
    except RuntimeError:  # already initialised (in-process use)
        pass
    _CTX.clear()
    _CTX.update(ctx)


def _refit(task):
    """One refit: fit a new estimator on (X[idx], y_b, groups_b); return its variance
    estimates ('variances') or its likelihood-ratio statistic ('lrt')."""
    from lmmnn.estimator import LMMNN
    b, seed, idx, yb, gb = task
    c = _CTX
    X = c['X'] if idx is None else c['X'][idx]
    gb = c['groups'] if gb is None else gb
    m = LMMNN(**c['params']).set_params(random_state=seed, verbose=0)
    if c['warm'] is not None:
        m._warm_start_weights = c['warm']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            m.fit(X, yb, groups=gb)
            if c['out'] == 'variances':
                s = m.variance_summary()['estimate']
                val = s.reindex(c['names']).to_numpy(np.float64)
            elif c['out'] == 'predict':  # f_hat on every row (cross-fitting keeps the held-out ones)
                val = m._f(c['X']).astype(np.float64)
            else:
                codes = m._encode_groups(gb, X.shape[0], fit=False)
                z = [codes[:, k] for k in range(codes.shape[1])]
                qs = [len(cat) for cat in m.categories_]
                val = np.array([lr_statistic(m.mode, m.family, z, qs, yb, m._f(X).astype(np.float64),
                                             c['factor'])[0]])
            ok = True
        except Exception:  # noqa: BLE001 - a failed refit is recorded as missing
            val, ok = None, False
    warned = any(issubclass(w.category, RuntimeWarning) for w in caught)
    return b, val, ok, warned


def _run_refits(ctx, tasks, n_jobs):
    """Run refit tasks in this process (n_jobs=1) or in n_jobs spawned workers."""
    n_jobs = int(n_jobs)
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    if n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer or -1")
    if n_jobs == 1 or len(tasks) <= 1:
        saved = dict(_CTX)
        _CTX.clear()
        _CTX.update(ctx)
        try:
            return [_refit(t) for t in tasks]
        finally:
            _CTX.clear()
            _CTX.update(saved)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(tasks)), mp_context=mp.get_context('spawn'),
                             initializer=_init_worker, initargs=(ctx,)) as ex:
        return list(ex.map(_refit, tasks))


def _check_inputs(est, X, y, groups, B, what):
    if getattr(est, 'variance_cov_', None) is None:
        raise ValueError("%s needs a fitted model in 'intercepts' or 'glmm' mode with "
                         "refit_variances=True" % what)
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
    return B, Xa, y, codes


def _context(est, Xa, codes, out, warm_start, names=None, factor=None):
    return dict(params=est.get_params(), X=Xa, groups=pd.DataFrame(codes, columns=est.group_names_),
                warm=est.model_.get_weights() if warm_start else None, out=out, names=names,
                factor=factor)


def _warn_failed(n_failed, B, what):
    if n_failed:
        from lmmnn.estimator import LMMNNWarning
        warnings.warn("%d of %d %s refits failed and were dropped." % (n_failed, B, what),
                      LMMNNWarning, stacklevel=4)


def run_bootstrap(est, X, y, groups, B=200, kind='parametric', level=0.95, random_state=None,
                  warm_start=False, n_jobs=1):
    """See ``LMMNN.bootstrap_variances``."""
    if kind not in ('parametric', 'cluster'):
        raise ValueError("kind must be 'parametric' or 'cluster'")
    B, Xa, y, codes = _check_inputs(est, X, y, groups, B, 'bootstrap_variances()')
    if kind == 'cluster' and len(est.group_names_) != 1:
        raise ValueError("kind='cluster' supports a single grouping factor")
    estimate = est.variance_summary()['estimate']
    names = list(estimate.index)
    f_hat = est._f(Xa).astype(np.float64)
    qs = [len(c) for c in est.categories_]
    s2b = [est.sigma2_b_[k] for k in est.group_names_]
    members = [np.flatnonzero(codes[:, 0] == j) for j in range(qs[0])]
    tasks = []
    for b, child in enumerate(np.random.SeedSequence(random_state).spawn(B)):
        rng = np.random.default_rng(child)
        seed = int(rng.integers(2 ** 31 - 1))
        if kind == 'parametric':
            yb = _simulate(est.mode, est.family, f_hat, codes, qs, s2b, est.sigma2_e_, est.theta_, rng)
            tasks.append((b, seed, None, yb, None))
        else:
            pick = rng.integers(len(members), size=len(members))
            idx = np.concatenate([members[j] for j in pick])
            gb = pd.DataFrame({est.group_names_[0]: np.repeat(np.arange(len(pick)),
                                                              [members[j].size for j in pick])})
            tasks.append((b, seed, idx, y[idx], gb))
    res = _run_refits(_context(est, Xa, codes, 'variances', warm_start, names=names), tasks, n_jobs)
    draws = np.full((B, len(names)), np.nan)
    for b, val, ok, _ in res:
        if ok:
            draws[b] = val
    n_failed = sum(not r[2] for r in res)
    est.bootstrap_draws_ = pd.DataFrame(draws, columns=names)
    est.bootstrap_info_ = dict(kind=kind, B=B, level=level, random_state=random_state,
                               warm_start=bool(warm_start), n_failed=n_failed,
                               n_warned=sum(r[3] for r in res))
    _warn_failed(n_failed, B, 'bootstrap')
    return bootstrap_intervals(estimate, est.bootstrap_draws_, level)


def run_re_test(est, X, y, groups, factor=None, B=200, random_state=None, warm_start=False, n_jobs=1):
    """See ``LMMNN.test_random_effect``."""
    B, Xa, y, codes = _check_inputs(est, X, y, groups, B, 'test_random_effect()')
    if factor is None:
        factor = est.group_names_[0]
    if factor not in est.group_names_:
        raise ValueError("factor must be one of %s" % (est.group_names_,))
    k = est.group_names_.index(factor)
    f_hat = est._f(Xa).astype(np.float64)
    qs = [len(c) for c in est.categories_]
    z = [codes[:, j] for j in range(codes.shape[1])]
    stat, null = lr_statistic(est.mode, est.family, z, qs, y, f_hat, k)
    # null model: factor k's variance 0, the other variances (and s2e, theta) refit
    keep = [j for j in range(len(qs)) if j != k]
    s2b0 = np.zeros(len(qs))
    s2b0[keep] = null['s2b']
    tasks = []
    for b, child in enumerate(np.random.SeedSequence(random_state).spawn(B)):
        rng = np.random.default_rng(child)
        seed = int(rng.integers(2 ** 31 - 1))
        yb = _simulate(est.mode, est.family, f_hat, codes, qs, s2b0, null['s2e'], null['theta'], rng)
        tasks.append((b, seed, None, yb, None))
    res = _run_refits(_context(est, Xa, codes, 'lrt', warm_start, factor=k), tasks, n_jobs)
    draws = np.full(B, np.nan)
    for b, val, ok, _ in res:
        if ok:
            draws[b] = val[0]
    n_failed = sum(not r[2] for r in res)
    d = draws[np.isfinite(draws)]
    p_boot = (1 + np.sum(d >= stat)) / (d.size + 1)
    p_chibar = 0.5 * chi2.sf(stat, 1) if stat > 0 else 1.0
    est.random_effect_test_ = dict(factor=factor, statistic=stat, null_draws=draws, B=B,
                                   random_state=random_state, warm_start=bool(warm_start),
                                   n_failed=n_failed, n_warned=sum(r[3] for r in res), null_fit=null)
    _warn_failed(n_failed, B, 'test')
    return pd.Series(dict(statistic=stat, p_value=float(p_boot), p_value_chibar=float(p_chibar),
                          n_boot=int(d.size), B=B), name=factor)


# ------------------------------------------------- cross-fitted residual variance
def crossfit_folds(codes, K, rng):
    """Fold labels 0..K-1, assigned within each level of the first grouping factor
    (a random permutation of the level's rows plus a random offset, mod K), so every
    level with at least K rows has rows in every fold."""
    folds = np.empty(codes.shape[0], int)
    for lev in np.unique(codes[:, 0]):
        idx = np.flatnonzero(codes[:, 0] == lev)
        folds[idx] = (rng.permutation(idx.size) + rng.integers(K)) % K
    return folds


def _crossfit_tasks(b, yb, folds, K, seeds, codes, names):
    tasks = []
    for k in range(K):
        tr = np.flatnonzero(folds != k)
        tasks.append((b * K + k, int(seeds[k]), tr, yb[tr], pd.DataFrame(codes[tr], columns=names)))
    return tasks


def _assemble(res, folds, K, first):
    """Out-of-fold predictions from the K fits whose task ids start at ``first``;
    None if any of them failed."""
    out = np.empty(folds.size)
    by_id = {r[0]: r for r in res}
    for k in range(K):
        _, val, ok, _ = by_id[first + k]
        if not ok:
            return None
        out[folds == k] = val[folds == k]
    return out


def run_crossfit(est, X, y, groups, K=5, B=30, level=0.95, random_state=None, n_jobs=1):
    """See ``LMMNN.residual_variance_crossfit``."""
    from lmmnn.calc_b_hat import lmm_refit_variances
    if est.mode != 'intercepts':
        raise ValueError("residual_variance_crossfit() needs mode='intercepts' (Gaussian)")
    B, Xa, y, codes = _check_inputs(est, X, y, groups, B, 'residual_variance_crossfit()')
    K = int(K)
    if K < 2:
        raise ValueError("K must be at least 2")
    qs = [len(c) for c in est.categories_]
    z = [codes[:, j] for j in range(codes.shape[1])]
    s2b_fit = [est.sigma2_b_[k] for k in est.group_names_]
    root, *children = np.random.SeedSequence(random_state).spawn(B + 1)
    rng0 = np.random.default_rng(root)
    folds = crossfit_folds(codes, K, rng0)
    ctx = _context(est, Xa, codes, 'predict', False)

    def refit_s2(yb, f):
        s2e, s2b, _ = lmm_refit_variances(z, qs, yb, f, est.sigma2_e_, s2b_fit)
        return s2e, s2b

    res = _run_refits(ctx, _crossfit_tasks(0, y, folds, K, rng0.integers(2 ** 31 - 1, size=K),
                                           codes, est.group_names_), n_jobs)
    f_oof = _assemble(res, folds, K, 0)
    if f_oof is None:
        raise RuntimeError("a cross-fitting fit on the data failed")
    s2e_cf, s2b_cf = refit_s2(y, f_oof)
    tasks, ys = [], {}
    for b, child in enumerate(children, start=1):
        rng = np.random.default_rng(child)
        ys[b] = _simulate('intercepts', 'gaussian', f_oof, codes, qs, s2b_cf, s2e_cf, None, rng)
        tasks += _crossfit_tasks(b, ys[b], folds, K, rng.integers(2 ** 31 - 1, size=K), codes,
                                 est.group_names_)
    res = _run_refits(ctx, tasks, n_jobs)
    k_b, s2e_b = np.full(B, np.nan), np.full(B, np.nan)
    for b in range(1, B + 1):
        fb = _assemble(res, folds, K, b * K)
        if fb is None:
            continue
        k_b[b - 1] = np.mean((f_oof - fb) ** 2)
        s2e_b[b - 1] = refit_s2(ys[b], fb)[0]
    ok = np.isfinite(k_b)
    n_failed = int(B - ok.sum())
    k_hat = float(np.mean(k_b[ok])) if ok.any() else np.nan
    estimate = s2e_cf - k_hat
    d = s2e_b[ok & (s2e_b > 0)]
    sd = float(np.std(d, ddof=1)) if d.size >= MIN_DRAWS else np.nan
    lower = upper = np.nan
    if np.isfinite(sd) and estimate > 0:
        h = norm.ppf(0.5 + level / 2) * sd / estimate
        lower, upper = estimate * np.exp(-h), estimate * np.exp(h)
    est.crossfit_draws_ = pd.DataFrame({'K_hat': k_b, 'residual': s2e_b})
    est.crossfit_info_ = dict(K=K, B=B, level=level, random_state=random_state, folds=folds,
                              f_oof=f_oof, crossfit_sigma2_b=np.asarray(s2b_cf), n_failed=n_failed,
                              n_warned=sum(r[3] for r in res))
    _warn_failed(n_failed, B, 'cross-fit bootstrap')
    return pd.Series(dict(estimate=estimate, lower=lower, upper=upper, std_error=sd,
                          crossfit=s2e_cf, K_hat=k_hat, n_boot=int(d.size), B=B, K=K),
                     name='residual')
