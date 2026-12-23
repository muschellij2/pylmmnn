"""Retraining bootstrap for the variance components (LMMNN.bootstrap_variances)."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from lmmnn import LMMNN, LMMNNWarning
from lmmnn.bootstrap import INTERVAL_COLUMNS, bootstrap_intervals, simulate_response

KW = dict(hidden_units=(4,), epochs=3, patience=None, validation_split=0, random_state=0)


def _data(family='gaussian', crossed=False, seed=0, n=300, q=20):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 3))
    g = np.arange(n) % q
    G = np.column_stack([g, rng.integers(0, 6, n)]) if crossed else g
    eta = X[:, 0] + rng.normal(0, 0.8, q)[g]
    if family == 'binomial':
        y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    elif family in ('poisson', 'negbin'):
        y = rng.poisson(np.exp(0.5 * eta))
    else:
        y = eta + rng.normal(size=n)
    return X, y, G


def test_intervals_match_their_definitions():
    rng = np.random.default_rng(1)
    est = pd.Series({'residual': 1.0, 'icc:g': 0.2})
    draws = pd.DataFrame({'residual': np.exp(rng.normal(0.1, 0.3, 400)),
                          'icc:g': 1 / (1 + np.exp(-rng.normal(np.log(0.25 / 0.75), 0.4, 400)))})
    out = bootstrap_intervals(est, draws, level=0.9)
    assert list(out.columns) == INTERVAL_COLUMNS
    for name, icc in (('residual', False), ('icc:g', True)):
        g = (lambda x: np.log(x / (1 - x))) if icc else np.log
        ginv = (lambda t: 1 / (1 + np.exp(-t))) if icc else np.exp
        t, tb = g(est[name]), g(draws[name].to_numpy())
        lo, hi = np.quantile(tb, [0.05, 0.95])
        bias, sd = tb.mean() - t, tb.std(ddof=1)
        r = out.loc[name]
        assert r['percentile_lower'] == pytest.approx(ginv(lo)) and r['percentile_upper'] == pytest.approx(ginv(hi))
        assert r['basic_lower'] == pytest.approx(ginv(2 * t - hi)) and r['basic_upper'] == pytest.approx(ginv(2 * t - lo))
        z = norm.ppf(0.95)
        assert r['normal_lower'] == pytest.approx(ginv(t - bias - z * sd))
        assert r['normal_upper'] == pytest.approx(ginv(t - bias + z * sd))
        assert r['bias_corrected'] == pytest.approx(ginv(t - bias))
        assert r['n_boot'] == 400


def test_intervals_drop_draws_at_the_bound_and_need_five():
    est = pd.Series({'g': 0.5, 'h': 0.0})
    draws = pd.DataFrame({'g': [0.4, 0.0, np.nan, 0.6, 0.5, 0.7, 0.3], 'h': [0.1] * 7})
    out = bootstrap_intervals(est, draws)
    assert out.loc['g', 'n_boot'] == 5 and np.isfinite(out.loc['g', 'basic_lower'])
    assert np.isnan(out.loc['h', 'basic_lower'])  # estimate at its bound: no interval
    few = bootstrap_intervals(pd.Series({'g': 0.5}), pd.DataFrame({'g': [0.4, 0.6, 0.5, 0.0]}))
    assert few.loc['g', 'n_boot'] == 3 and np.isnan(few.loc['g', 'normal_lower'])


@pytest.mark.parametrize('family', ['binomial', 'binomial_probit', 'poisson', 'negbin'])
def test_parametric_response_has_the_family_support(family):
    X, y, G = _data('binomial' if 'binomial' in family else 'poisson')
    m = LMMNN(mode='glmm', family=family, **KW).fit(X, y, groups=G)
    ys = simulate_response(m, m._check_X(X), m._encode_groups(G, len(y), fit=False), np.random.default_rng(0))
    assert ys.shape == y.shape and np.all(ys >= 0) and np.all(ys == np.round(ys))
    if 'binomial' in family:
        assert set(np.unique(ys)) <= {0.0, 1.0}


def test_parametric_response_gaussian_moments():
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    codes = m._encode_groups(G, len(y), fit=False)
    r = np.stack([simulate_response(m, m._check_X(X), codes, np.random.default_rng(s)) for s in range(300)])
    resid = r - m._f(m._check_X(X))
    assert resid.var() == pytest.approx(m.sigma2_e_ + m.sigma2_b_['group0'], rel=0.1)


@pytest.mark.parametrize('kind', ['parametric', 'cluster'])
def test_bootstrap_gaussian(kind):
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    before = m.variance_summary()
    out = m.bootstrap_variances(X, y, G, B=6, kind=kind, random_state=3)
    assert list(out.index) == list(before.index) == ['residual', 'group0', 'icc:group0']
    assert list(out.columns) == INTERVAL_COLUMNS
    np.testing.assert_allclose(out['estimate'], before['estimate'])
    assert (out['n_boot'] <= 6).all() and out['n_boot'].max() >= 5
    ok = out['n_boot'] >= 5
    for t in ('basic', 'normal', 'percentile'):
        assert (out.loc[ok, t + '_lower'] < out.loc[ok, t + '_upper']).all()
    assert m.bootstrap_draws_.shape == (6, 3)
    assert m.bootstrap_info_['kind'] == kind and m.bootstrap_info_['n_failed'] == 0
    # the fitted model is untouched
    pd.testing.assert_frame_equal(m.variance_summary(), before)


def test_bootstrap_is_reproducible_with_random_state():
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    a = m.bootstrap_variances(X, y, G, B=3, random_state=7)
    d = m.bootstrap_draws_.copy()
    b = m.bootstrap_variances(X, y, G, B=3, random_state=7)
    pd.testing.assert_frame_equal(d, m.bootstrap_draws_)
    pd.testing.assert_frame_equal(a, b)


def test_bootstrap_glmm_and_crossed():
    X, y, G = _data('poisson', crossed=True)
    m = LMMNN(mode='glmm', family='negbin', **KW).fit(X, y, groups=G)
    out = m.bootstrap_variances(X, y, G, B=3, random_state=0)
    assert list(out.index) == list(m.variance_summary().index)
    assert 'theta' in out.index
    with pytest.raises(ValueError, match='single grouping factor'):
        m.bootstrap_variances(X, y, G, B=2, kind='cluster')


def test_bootstrap_input_checks():
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    with pytest.raises(ValueError, match="kind must be"):
        m.bootstrap_variances(X, y, G, kind='wild')
    with pytest.raises(ValueError, match='grouping the model was fit on'):
        m.bootstrap_variances(X, y, G + 100)
    with pytest.raises(ValueError, match='grouping the model was fit on'):
        keep = G != 0
        m.bootstrap_variances(X[keep], y[keep], G[keep])
    with pytest.raises(ValueError, match='rows'):
        m.bootstrap_variances(X, y[:-1], G)
    t = np.tile(np.arange(15), 20).astype(float)
    s = LMMNN(mode='slopes', **KW).fit(X, y, groups=G, time=t)
    with pytest.raises(ValueError, match="'intercepts' or 'glmm'"):
        s.bootstrap_variances(X, y, G)


def test_failed_refits_are_dropped_with_a_warning(monkeypatch):
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    calls = {'n': 0}
    orig = LMMNN.fit

    def flaky(self, *a, **k):
        calls['n'] += 1
        if calls['n'] == 2:
            raise RuntimeError('boom')
        return orig(self, *a, **k)
    monkeypatch.setattr(LMMNN, 'fit', flaky)
    with pytest.warns(LMMNNWarning, match='1 of 3 bootstrap refits failed'):
        m.bootstrap_variances(X, y, G, B=3, random_state=0)
    assert m.bootstrap_info_['n_failed'] == 1 and m.bootstrap_draws_.iloc[1].isna().all()


# ------------------------------------------------- warm start, n_jobs, random-effect test
def test_warm_start_hook_starts_from_the_fitted_weights():
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    w = LMMNN(**dict(KW, epochs=1, learning_rate=1e-12))
    w._warm_start_weights = m.model_.get_weights()
    w.fit(X, y, groups=G)
    Xa = m._check_X(X)
    np.testing.assert_allclose(w._f(Xa), m._f(Xa), atol=1e-5)


def test_bootstrap_warm_start_runs_and_is_recorded():
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    out = m.bootstrap_variances(X, y, G, B=5, warm_start=True, random_state=1)
    assert m.bootstrap_info_['warm_start'] is True and m.bootstrap_info_['n_failed'] == 0
    assert out['n_boot'].max() == 5


def test_n_jobs_does_not_change_the_draws():
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    m.bootstrap_variances(X, y, G, B=2, random_state=4, n_jobs=1)
    d1 = m.bootstrap_draws_.copy()
    m.bootstrap_variances(X, y, G, B=2, random_state=4, n_jobs=2)
    pd.testing.assert_frame_equal(d1, m.bootstrap_draws_)
    with pytest.raises(ValueError, match='n_jobs'):
        m.bootstrap_variances(X, y, G, B=2, n_jobs=0)


def test_random_effect_test_detects_a_group_effect():
    X, y, G = _data()  # s2b = 0.64
    m = LMMNN(**KW).fit(X, y, groups=G)
    t = m.test_random_effect(X, y, G, B=9, random_state=0)
    assert list(t.index) == ['statistic', 'p_value', 'p_value_chibar', 'n_boot', 'B']
    assert t['statistic'] > 20 and t['p_value'] == pytest.approx(0.1) and t['p_value_chibar'] < 1e-5
    info = m.random_effect_test_
    assert info['factor'] == 'group0' and info['null_draws'].shape == (9,)
    assert (info['null_draws'] < t['statistic']).all()


def test_random_effect_test_under_the_null():
    rng = np.random.default_rng(3)
    n, q = 300, 20
    X = rng.uniform(-1, 1, (n, 3))
    G = np.arange(n) % q
    y = X[:, 0] + rng.normal(size=n)  # no group effect
    m = LMMNN(**KW).fit(X, y, groups=G)
    t = m.test_random_effect(X, y, G, B=4, random_state=0)
    assert t['statistic'] < 5 and t['p_value'] > 0.2
    if t['statistic'] == 0:
        assert t['p_value_chibar'] == 1.0


def test_random_effect_test_crossed_and_glmm():
    X, y, G = _data('poisson', crossed=True)
    m = LMMNN(mode='glmm', family='poisson', **KW).fit(X, y, groups=G)
    t = m.test_random_effect(X, y, G, factor='group1', B=2, random_state=0)
    assert t.name == 'group1' and t['n_boot'] == 2
    # the null keeps the other factor, re-estimated
    assert len(m.random_effect_test_['null_fit']['s2b']) == 1
    with pytest.raises(ValueError, match='factor must be one of'):
        m.test_random_effect(X, y, G, factor='nope', B=2)


def test_lr_statistic_matches_lmm_likelihoods():
    from lmmnn.bootstrap import lr_statistic
    from lmmnn.calc_b_hat import lmm_refit_variances
    rng = np.random.default_rng(2)
    n = 400
    g = np.arange(n) % 20
    f = rng.normal(size=n) * 0.3
    y = f + rng.normal(0, 0.6, 20)[g] + rng.normal(size=n)
    stat, null = lr_statistic('intercepts', None, [g], [20], y, f, 0)
    _, _, nll1 = lmm_refit_variances([g], [20], y, f, 1.0, [1.0])
    r = y - f
    nll0 = 0.5 * n * (np.log(2 * np.pi * np.mean(r ** 2)) + 1)
    assert stat == pytest.approx(2 * (nll0 - nll1)) and null['s2e'] == pytest.approx(np.mean(r ** 2))


def test_normal_fallback_at_the_boundary():
    rng = np.random.default_rng(2)
    level = 0.95
    # interior: no draws at the bound -> normal_fb equals normal
    est = pd.Series({'g': 0.5})
    out = bootstrap_intervals(est, pd.DataFrame({'g': np.exp(rng.normal(np.log(0.5), 0.3, 200))}), level)
    r = out.loc['g']
    assert not r['boundary'] and r['n_at_bound'] == 0
    assert r['normal_fb_lower'] == r['normal_lower'] and r['normal_fb_upper'] == r['normal_upper']
    # many draws at the bound -> natural-scale percentile of all draws, zeros kept
    d = np.r_[np.zeros(40), np.exp(rng.normal(np.log(0.05), 0.5, 160))]
    r = bootstrap_intervals(pd.Series({'g': 0.04}), pd.DataFrame({'g': d}), level).loc['g']
    assert r['boundary'] and r['n_at_bound'] == 40 and r['n_boot'] == 160
    assert r['normal_fb_lower'] == 0.0
    assert r['normal_fb_upper'] == pytest.approx(np.quantile(d, 0.975))
    assert np.isfinite(r['normal_lower'])  # the log-scale interval is still reported
    # estimate of 0: only normal_fb is defined
    r = bootstrap_intervals(pd.Series({'g': 0.0}), pd.DataFrame({'g': d}), level).loc['g']
    assert r['boundary'] and np.isnan(r['normal_lower'])
    assert r['normal_fb_lower'] == 0.0 and r['normal_fb_upper'] == pytest.approx(np.quantile(d, 0.975))
    # a few draws at the bound (<= 2.5%) do not trigger the fallback
    d2 = np.r_[np.zeros(3), np.exp(rng.normal(np.log(0.5), 0.3, 197))]
    r = bootstrap_intervals(pd.Series({'g': 0.5}), pd.DataFrame({'g': d2}), level).loc['g']
    assert not r['boundary'] and r['normal_fb_lower'] == r['normal_lower']


def test_lower_upper_are_the_recommended_interval():
    rng = np.random.default_rng(3)
    d = np.r_[np.zeros(40), np.exp(rng.normal(np.log(0.05), 0.5, 160))]
    draws = pd.DataFrame({'g': d, 'h': np.exp(rng.normal(np.log(0.5), 0.3, 200))})
    out = bootstrap_intervals(pd.Series({'g': 0.04, 'h': 0.5}), draws)
    assert out['boundary'].tolist() == [True, False]
    assert out['lower'].equals(out['normal_fb_lower']) and out['upper'].equals(out['normal_fb_upper'])


def test_glmm_bound_counts_as_zero_and_icc_follows_its_variance():
    rng = np.random.default_rng(4)
    v = np.r_[np.full(50, 1e-6), np.exp(rng.normal(np.log(0.05), 0.5, 150))]
    icc = v / (v + np.pi ** 2 / 3)
    est = pd.Series({'g': 1e-6, 'icc:g': 1e-6 / (1e-6 + np.pi ** 2 / 3)})
    out = bootstrap_intervals(est, pd.DataFrame({'g': v, 'icc:g': icc}))
    for nm in ('g', 'icc:g'):
        r = out.loc[nm]
        assert r['n_at_bound'] == 50 and r['n_boot'] == 150 and r['boundary']
        assert r['estimate'] == est[nm]  # reported as given
        assert np.isnan(r['normal_lower'])  # estimate at the bound: log/logit intervals undefined
        assert r['normal_fb_lower'] == 0.0
    assert out.loc['g', 'normal_fb_upper'] == pytest.approx(np.quantile(np.where(v <= 1.001e-6, 0, v), 0.975))


# ------------------------------------------------- cross-fitted residual variance
def test_crossfit_folds_cover_every_level():
    from lmmnn.bootstrap import crossfit_folds
    codes = (np.arange(200) % 20)[:, None]
    folds = crossfit_folds(codes, 5, np.random.default_rng(0))
    for lev in range(20):
        assert sorted(np.unique(folds[codes[:, 0] == lev])) == list(range(5))


def test_residual_variance_crossfit_matches_its_definition():
    X, y, G = _data()
    m = LMMNN(**KW).fit(X, y, groups=G)
    out = m.residual_variance_crossfit(X, y, G, K=3, B=6, random_state=2)
    info, d = m.crossfit_info_, m.crossfit_draws_
    assert info['n_failed'] == 0 and len(d) == 6 and np.isfinite(d.to_numpy()).all()
    assert np.isclose(out['K_hat'], d['K_hat'].mean())
    assert np.isclose(out['estimate'], out['crossfit'] - out['K_hat'])
    assert np.isclose(out['std_error'], d['residual'].std(ddof=1))
    h = norm.ppf(0.975) * out['std_error'] / out['estimate']
    assert np.allclose([out['lower'], out['upper']], out['estimate'] * np.exp([-h, h]))
    assert out['crossfit'] > 0 and out['K_hat'] > 0
    # each row's f_oof comes from the fit without its fold
    assert info['f_oof'].shape == y.shape and set(np.unique(info['folds'])) == {0, 1, 2}


def test_residual_variance_crossfit_reproducible_and_checks():
    X, y, G = _data(n=120, q=12)
    m = LMMNN(**KW).fit(X, y, groups=G)
    a = m.residual_variance_crossfit(X, y, G, K=2, B=2, random_state=5)
    b = m.residual_variance_crossfit(X, y, G, K=2, B=2, random_state=5, n_jobs=2)
    pd.testing.assert_series_equal(a, b)
    assert a['n_boot'] == 2 and np.isnan(a['lower'])  # fewer than 5 draws: no interval
    with pytest.raises(ValueError, match='K must'):
        m.residual_variance_crossfit(X, y, G, K=1, B=2)
    Xb, yb, Gb = _data('binomial')
    mb = LMMNN(mode='glmm', family='binomial', **KW).fit(Xb, yb, groups=Gb)
    with pytest.raises(ValueError, match="intercepts"):
        mb.residual_variance_crossfit(Xb, yb, Gb, B=2)
