"""Standard errors and Wald intervals for the refit variance components and ICCs."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

from lmmnn import LMMNN
from lmmnn.calc_b_hat import lmm_refit_variances
from lmmnn.inference import (LOGISTIC_VARIANCE, icc_table, lmm_variance_cov, numeric_hessian,
                             variance_table)


def test_numeric_hessian_of_a_quadratic_is_exact():
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    H = numeric_hessian(lambda x: 0.5 * x @ A @ x + x.sum(), np.array([0.3, -0.2]), 1e-3)
    np.testing.assert_allclose(H, A, atol=1e-6)


def test_lmm_information_matches_a_dense_likelihood():
    rng = np.random.default_rng(1)
    qs, n = (6, 4), 60
    Z = [rng.integers(0, q, n) for q in qs]
    r = rng.normal(0, 0.7, 6)[Z[0]] + rng.normal(0, 0.5, 4)[Z[1]] + rng.normal(size=n)
    e, b, _ = lmm_refit_variances(Z, qs, r, np.zeros(n), 1.0, np.ones(2))
    cov, ok = lmm_variance_cov(Z, qs, r, e, b)
    assert ok
    Zs = [np.eye(q)[z] for q, z in zip(qs, Z)]

    def dense_nll(x):
        s2 = np.exp(x)
        V = s2[0] * np.eye(n) + sum(v * Zk @ Zk.T for v, Zk in zip(s2[1:], Zs))
        return -multivariate_normal(np.zeros(n), V).logpdf(r)
    H = numeric_hessian(dense_nll, np.log(np.r_[e, b]), 1e-4)
    np.testing.assert_allclose(cov, np.linalg.inv(H), rtol=1e-3)


def test_icc_delta_method_matches_numerical_gradient():
    theta = np.array([1.0, 0.5, 0.3])  # s2e, s2b_0, s2b_1
    cov = np.array([[0.02, 0.001, 0.0], [0.001, 0.05, 0.002], [0.0, 0.002, 0.08]])
    rows = icc_table(['a', 'b'], theta, cov, None)

    def logit_icc(x, k):
        s = np.exp(x)
        icc = s[1 + k] / s.sum()
        return np.log(icc / (1 - icc))
    for k, row in enumerate(rows):
        x0 = np.log(theta)
        g = np.array([(logit_icc(x0 + h, k) - logit_icc(x0 - h, k)) / 2e-6 for h in np.eye(3) * 1e-6])
        icc = theta[1 + k] / theta.sum()
        assert row[1] == pytest.approx(icc)
        assert row[2] == pytest.approx(icc * (1 - icc) * np.sqrt(g @ cov @ g), rel=1e-5)


def test_variance_at_zero_has_no_interval():
    rows = variance_table(['residual', 'g'], np.array([1.0, 0.0]),
                          np.array([[0.01, np.nan], [np.nan, np.nan]]))
    assert np.isfinite(rows[0][2]) and np.isnan(rows[1][2])
    icc = icc_table(['g'], np.array([1.0, 0.0]), np.array([[0.01, np.nan], [np.nan, np.nan]]), None)
    assert np.isnan(icc[0][2])


def _data(family='gaussian', crossed=False, seed=0):
    rng = np.random.default_rng(seed)
    n = 400
    X = rng.uniform(-1, 1, (n, 3))
    G = np.column_stack([np.arange(n) % 20, rng.integers(0, 10, n)]) if crossed else np.arange(n) % 20
    eta = X[:, 0] + rng.normal(0, 0.8, 20)[np.atleast_2d(G.T)[0]]
    if family == 'binomial':
        y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    elif family == 'poisson':
        y = rng.poisson(np.exp(0.5 * eta))
    else:
        y = eta + rng.normal(size=n)
    return X, y, G


KW = dict(hidden_units=(4,), epochs=3, patience=None, validation_split=0, random_state=0)


def test_variance_summary_gaussian_crossed():
    X, y, G = _data(crossed=True)
    m = LMMNN(**KW).fit(X, y, groups=G)
    s = m.variance_summary()
    assert list(s.columns) == ['estimate', 'std_error', 'lower', 'upper']
    assert list(s.index) == ['residual', 'group0', 'group1', 'icc:group0', 'icc:group1']
    assert s.loc['residual', 'estimate'] == pytest.approx(m.sigma2_e_)
    ok = s['std_error'].notna()
    assert ((s.lower[ok] < s.estimate[ok]) & (s.estimate[ok] < s.upper[ok])).all()
    assert isinstance(m.variance_cov_, pd.DataFrame)
    # a wider level gives a wider interval
    w = m.variance_summary(level=0.99)
    assert (w.upper[ok] - w.lower[ok] > s.upper[ok] - s.lower[ok]).all()


def test_variance_summary_binomial_latent_icc():
    X, y, G = _data('binomial')
    m = LMMNN(mode='glmm', family='binomial', **KW).fit(X, y, groups=G)
    s = m.variance_summary()
    assert list(s.index) == ['group0', 'icc:group0']
    v = s.loc['group0', 'estimate']
    assert s.loc['icc:group0', 'estimate'] == pytest.approx(v / (v + LOGISTIC_VARIANCE))


def test_variance_summary_poisson_has_no_icc():
    X, y, G = _data('poisson')
    m = LMMNN(mode='glmm', family='poisson', **KW).fit(X, y, groups=G)
    assert list(m.variance_summary().index) == ['group0']


@pytest.mark.parametrize('kw', [dict(refit_variances=False), dict(mode='slopes')])
def test_variance_summary_unavailable(kw):
    X, y, G = _data()
    extra = dict(time=np.random.default_rng(0).uniform(size=len(y))) if kw.get('mode') == 'slopes' else {}
    m = LMMNN(**KW, **kw).fit(X, y, groups=G, **extra)
    with pytest.raises(ValueError, match='refit_variances=True'):
        m.variance_summary()
