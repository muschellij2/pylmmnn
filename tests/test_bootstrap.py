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
