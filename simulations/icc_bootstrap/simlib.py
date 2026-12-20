"""Simulation helpers: residual-ICC diagnostic and bootstrap for variance components.

Setting (an actigraphy-style scalar-on-function problem with repeated days):
subject i, day j, a 48-bin daily activity curve X_ij(t),

    y_ij = g(X_ij) + b_i + e_ij,   b_i ~ N(0, s2b),  e_ij ~ N(0, s2e).

The curve is a circadian bump whose peak time and log amplitude are partly
subject-level traits, and g is nonlinear in those (U-shaped in peak time,
saturating in amplitude). A linear functional model misses part of g. Because
the missed part varies *between* subjects, a linear mixed model pushes it into
the random intercept, which inflates the ICC. A network f(X) can learn g, so the
residual ICC should drop back to the truth.
"""
import numpy as np
from scipy.optimize import minimize_scalar

T = 48
TT = (np.arange(T) + 0.5) / T


# ----------------------------------------------------------------------- data
def simulate(n_subj, m, s2b, s2e, scenario, rng):
    """Return X (n, T), y (n,), subject ids (n,), g (n,)."""
    phi_i = rng.normal(0.6, 0.07, n_subj)
    a_i = rng.normal(0.0, 0.35, n_subj)
    sid = np.repeat(np.arange(n_subj), m)
    phi = phi_i[sid] + rng.normal(0, 0.04, sid.size)
    a = a_i[sid] + rng.normal(0, 0.25, sid.size)
    X = np.exp(a)[:, None] * np.exp(2.5 * (np.cos(2 * np.pi * (TT[None, :] - phi[:, None])) - 1))
    X = X + rng.normal(0, 0.1, X.shape)
    if scenario == 'linear':
        # g is a linear functional of the curve: int beta(t) X(t) dt
        beta = 3.0 * np.sin(2 * np.pi * TT) + 2.0 * np.cos(4 * np.pi * TT)
        g = X @ beta / T * 4.0
    else:
        z = (phi - 0.6) / 0.08
        g = 1.0 * z ** 2 + 1.5 * np.tanh(2 * a)
    b = rng.normal(0, np.sqrt(s2b), n_subj) if s2b > 0 else np.zeros(n_subj)
    y = g + b[sid] + rng.normal(0, np.sqrt(s2e), sid.size)
    return X.astype(np.float32), y, sid, g


# ------------------------------------------------- exact random-intercept REML
def _sizes(sid):
    _, inv, n_i = np.unique(sid, return_inverse=True, return_counts=True)
    return inv, n_i


def reml_intercept(r, sid, X=None, method='reml', intercept=True):
    """Exact (RE)ML for r = [1, X] beta + b_sid + e with one random intercept.

    Profiles beta and sigma2_e for a given ratio lam = s2b / s2e by GLS through
    the usual quasi-demeaning transform, then optimises over log(lam).
    Returns dict(s2e, s2b, icc, beta). intercept=False (with X=None) fits
    r = b_sid + e with no fixed effects: the estimator's refit, f(X) an offset.
    """
    inv, n_i = _sizes(sid)
    N = r.size
    if X is None:
        A = np.ones((N, 1)) if intercept else np.zeros((N, 0))
    else:
        A = np.column_stack([np.ones(N), X])
    p = A.shape[1]
    # cluster sums for the transform
    def cmean(v):
        s = np.zeros((n_i.size,) + v.shape[1:])
        np.add.at(s, inv, v)
        return s / (n_i.reshape((-1,) + (1,) * (v.ndim - 1)))
    rbar, Abar = cmean(r), cmean(A)

    def fit(loglam):
        lam = np.exp(loglam)
        c = 1.0 - np.sqrt(1.0 / (1.0 + n_i * lam))
        rt = r - c[inv] * rbar[inv]
        At = A - c[inv, None] * Abar[inv]
        beta = np.linalg.lstsq(At, rt, rcond=None)[0] if p else np.zeros(0)
        rss = np.sum((rt - At @ beta) ** 2)
        logdetV = np.sum(np.log1p(n_i * lam))  # |V| / s2e^N
        if method == 'reml':
            s2e = rss / (N - p)
            ld = np.linalg.slogdet(At.T @ At)[1] if p else 0.0
            nll = 0.5 * ((N - p) * np.log(s2e) + logdetV + ld)
        else:
            s2e = rss / N
            nll = 0.5 * (N * np.log(s2e) + logdetV)
        return nll, s2e, lam, beta

    res = minimize_scalar(lambda ll: fit(ll)[0], bounds=(-12, 6), method='bounded',
                          options={'xatol': 1e-6})
    nll, s2e, lam, beta = fit(res.x)
    s2b = lam * s2e
    if fit(-12)[0] <= nll:  # boundary: no between-subject variance
        nll, s2e, lam, beta = fit(-12)
        s2b = 0.0
    return dict(s2e=float(s2e), s2b=float(s2b), icc=float(s2b / (s2b + s2e)), beta=beta)


# ----------------------------------------------------------------- estimators
def fit_linear(X, y, sid):
    """Classical functional linear mixed model: linear in the raw curve, exact REML."""
    return reml_intercept(y, sid, X.astype(np.float64))


NN_DEFAULTS = dict(hidden_units=(64, 32), dropout=0.1, epochs=300, patience=20,
                   learning_rate=0.003, batch_size=100)


def _with_s2e(base, s2e):
    """Replace the residual variance in a (s2e, s2b, icc) dict and recompute the ICC."""
    return dict(s2e=s2e, s2b=base['s2b'], icc=base['s2b'] / (base['s2b'] + s2e))


def fit_nn(X, y, sid, seed, cross_fit=0, lastlayer=False, keep_f=False, **nn_kw):
    """LMMNN with a random intercept per subject. Returns estimates of
    (s2e, s2b, icc):

    joint     the variance components SGD had reached at the restored best epoch
    refit     the estimator's full-data ML refit with f(X) fixed (in-sample residuals)
    val       REML on the residuals of the held-out validation subjects only
    mid_val   s2e = mean of the in-sample (training-rows) and validation s2e;
              s2b from refit. First-order correction for overfitting: in-sample
              residual variance is ~ s2e (1 - df/N), out-of-sample ~ s2e (1 + df/N)
    crossfit  (if cross_fit = K > 1) REML on out-of-fold residuals, f trained on
              the other K - 1 folds of subjects
    mid_cf    s2e = mean of refit and crossfit s2e; s2b from refit
    p632_cf   s2e = 0.368 refit + 0.632 crossfit (Efron's .632 weights)
    """
    from lmmnn import LMMNN
    kw = dict(NN_DEFAULTS, **nn_kw)
    m = LMMNN(mode='intercepts', random_state=seed, **kw).fit(X, y, groups=sid)
    s2e_j, s2b_j = m.sigma2_e_minibatch_, m.sigma2_b_minibatch_['group0']
    s2e_r, s2b_r = m.sigma2_e_, m.sigma2_b_['group0']
    refit = dict(s2e=s2e_r, s2b=s2b_r, icc=s2b_r / (s2b_r + s2e_r))
    out = dict(joint=dict(s2e=s2e_j, s2b=s2b_j, icc=s2b_j / (s2b_j + s2e_j)), refit=refit,
               n_epochs=m.n_epochs_, best_epoch=m.best_epoch_)
    f_in = m.predict(X, include_random_effects=False)
    r = y - f_in
    out['resid_in'] = r
    is_val = np.zeros(y.size, bool)
    is_val[m.validation_index_] = True
    tr_fit = reml_intercept(r[~is_val], sid[~is_val])
    out['val'] = reml_intercept(r[is_val], sid[is_val])
    out['mid_val'] = _with_s2e(refit, 0.5 * (tr_fit['s2e'] + out['val']['s2e']))
    if lastlayer:
        # REML of y on the network's last-hidden-layer features H, f fixed up to
        # the output layer: REML accounts for the output layer's p + 1 parameters
        import keras
        feat = keras.Model(m.fixed_model_.input, m.fixed_model_.get_layer('f').input)
        H = feat.predict(X.astype(np.float32), batch_size=1024, verbose=0).astype(np.float64)
        H = H[:, H.std(0) > 1e-8]  # drop dead ReLU units
        out['lastlayer'] = reml_intercept(y, sid, H)
        out['f_ll'] = np.column_stack([np.ones(len(y)), H]) @ out['lastlayer']['beta']
        out['ll_mid'] = _with_s2e(out['lastlayer'], out['mid_val']['s2e'])
        out['lastlayer_ml'] = reml_intercept(y, sid, H, method='ml')
        out['lastlayer_p'] = H.shape[1]
    if keep_f:
        out['f_hat'] = f_in
    if cross_fit and cross_fit > 1:
        subj = np.unique(sid)
        perm = np.random.default_rng(seed + 7919).permutation(subj)
        fold_of = dict(zip(perm, np.arange(subj.size) % cross_fit))
        fold = np.array([fold_of[s] for s in sid])
        r_oof = np.empty_like(y)
        for k in range(cross_fit):
            tr, te = fold != k, fold == k
            mk = LMMNN(mode='intercepts', random_state=seed + 101 * (k + 1), **kw).fit(X[tr], y[tr], groups=sid[tr])
            r_oof[te] = y[te] - mk.predict(X[te], include_random_effects=False)
        out['crossfit'] = reml_intercept(r_oof, sid)
        out['resid_oof'] = r_oof
        out['mid_cf'] = _with_s2e(refit, 0.5 * (s2e_r + out['crossfit']['s2e']))
        out['p632_cf'] = _with_s2e(refit, 0.368 * s2e_r + 0.632 * out['crossfit']['s2e'])
    return out


# ------------------------------------------------------------------ bootstrap
def resample_subjects(sid, rng):
    """Cluster bootstrap: draw subjects with replacement. Returns row indices and
    new subject labels; copies of one subject get distinct, adjacent labels."""
    subj = np.unique(sid)
    draw = np.sort(rng.choice(subj, subj.size, replace=True))
    rows_of = {s: np.flatnonzero(sid == s) for s in subj}
    idx, lab = [], []
    for new, s in enumerate(draw):
        idx.append(rows_of[s])
        lab.append(np.full(rows_of[s].size, new))
    return np.concatenate(idx), np.concatenate(lab)


def fixed_f_bootstrap(resid, sid, B, rng):
    """Resample subjects' residual vectors, holding f fixed; REML each time.
    Fast, but ignores the uncertainty in f."""
    out = np.empty((B, 3))
    for b in range(B):
        idx, lab = resample_subjects(sid, rng)
        e = reml_intercept(resid[idx], lab)
        out[b] = e['s2e'], e['s2b'], e['icc']
    return out
