"""Population-mean predictions for unseen groups (GLMM) and posterior variances of
the random effects.

lme4 reference values (tests/reference/posterior_var_cases.json) come from
tests/reference/posterior_var.R: lmer / glmer fits of y ~ 0 + offset(f) + (1|g...)
and attr(ranef(fit, condVar = TRUE)[[g]], "postVar").
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from lmmnn import LMMNN
from lmmnn import calc_b_hat as cbh
from lmmnn.calc_b_hat import (GLMM_FAMILIES, glmm_conditional_modes, glmm_marginal_mean, glmm_posterior_var,
                              lmm_posterior_var)

HERE = os.path.dirname(__file__)
LME4 = json.load(open(os.path.join(HERE, 'reference', 'posterior_var_cases.json')))


def _dense_Z(Z_idxs, qs):
    return np.hstack([np.eye(q)[np.asarray(z)] for z, q in zip(Z_idxs, qs)])


# ------------------------------------------------------------- marginal means
@pytest.mark.parametrize('var', [0.0, 0.3, 1.5, 4.0])
def test_poisson_marginal_mean_is_lognormal_mean(var):
    eta = np.array([-1.0, 0.0, 0.7])
    np.testing.assert_allclose(glmm_marginal_mean(eta, var, 'poisson'), np.exp(eta + var / 2), rtol=1e-14)


def test_poisson_marginal_mean_matches_monte_carlo():
    rng = np.random.default_rng(0)
    var, n = 0.5, 2_000_000
    u = rng.normal(0, np.sqrt(var), n)
    for eta in (-0.5, 1.0):
        draws = np.exp(eta + u)
        se = draws.std() / np.sqrt(n)
        assert abs(draws.mean() - glmm_marginal_mean(np.array([eta]), var, 'poisson')[0]) < 4 * se
        assert se / draws.mean() < 1e-3


@pytest.mark.parametrize('var', [0.2, 1.0, 4.0])
@pytest.mark.parametrize('eta', [-3.0, 0.0, 0.8, 2.5])
def test_binomial_marginal_mean_matches_quadrature(eta, var):
    def integrand(u):
        return GLMM_FAMILIES['binomial']['mean'](eta + u) * np.exp(-u ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    with np.errstate(over='ignore'):
        ref = integrate.quad(integrand, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12)[0]
    assert glmm_marginal_mean(np.array([eta]), var, 'binomial')[0] == pytest.approx(ref, rel=1e-6)


def test_binomial_marginal_mean_matches_monte_carlo():
    rng = np.random.default_rng(1)
    var, n = 1.2, 1_000_000
    u = rng.normal(0, np.sqrt(var), n)
    for eta in (-1.5, 0.4):
        draws = 1 / (1 + np.exp(-(eta + u)))
        se = draws.std() / np.sqrt(n)
        got = glmm_marginal_mean(np.array([eta]), var, 'binomial')[0]
        assert abs(draws.mean() - got) < 4 * se
        assert abs(draws.mean() - got) / got < 1e-3


def test_marginal_mean_with_zero_variance_is_the_inverse_link():
    eta = np.linspace(-3, 3, 7)
    var = np.array([0, 0.5, 0, 1.0, 0, 0, 2.0])
    out = glmm_marginal_mean(eta, var, 'binomial')
    np.testing.assert_array_equal(out[var == 0], 1 / (1 + np.exp(-eta[var == 0])))
    assert np.all(np.abs(out[var > 0] - 0.5) <= np.abs(1 / (1 + np.exp(-eta[var > 0])) - 0.5))


# --------------------------------------------------------- posterior variances
def _crossed(rng, qs, n):
    Z = [rng.integers(0, q, n) for q in qs]
    for k, q in enumerate(qs):
        Z[k][:q] = np.arange(q)
    return Z


def test_gaussian_posterior_var_one_factor_closed_form():
    rng = np.random.default_rng(2)
    Z = _crossed(rng, (9,), 70)
    s2e, s2b = 1.3, 0.6
    n_j = np.bincount(Z[0], minlength=9)
    np.testing.assert_allclose(lmm_posterior_var(Z, [9], s2e, [s2b]), 1 / (n_j / s2e + 1 / s2b), rtol=1e-12)


def test_gaussian_posterior_var_crossed_matches_dense_inverse():
    rng = np.random.default_rng(3)
    qs = (7, 4, 5)
    Z = _crossed(rng, qs, 90)
    s2e, s2b = 0.8, np.array([0.5, 1.2, 0.3])
    Zd = _dense_Z(Z, qs)
    ref = np.diag(np.linalg.inv(Zd.T @ Zd / s2e + np.diag(1 / np.repeat(s2b, qs))))
    np.testing.assert_allclose(lmm_posterior_var(Z, qs, s2e, s2b), ref, rtol=1e-10)


@pytest.mark.parametrize('schur_max', [10_000, 10])
def test_crossed_paths_match_dense_inverse(monkeypatch, schur_max):
    """Schur complement over the smaller factors, and the sparse LU fallback."""
    monkeypatch.setattr(cbh, 'SCHUR_MAX_Q', schur_max)
    rng = np.random.default_rng(4)
    qs = (13, 40, 6)  # the largest factor is not the first
    Z = _crossed(rng, qs, 300)
    s2b, w = np.array([0.7, 0.4, 1.1]), rng.uniform(0.1, 2, 300)
    Zd = _dense_Z(Z, qs)
    ref = np.diag(np.linalg.inv(Zd.T @ (w[:, None] * Zd) + np.diag(1 / np.repeat(s2b, qs))))
    np.testing.assert_allclose(cbh._posterior_var(Z, qs, w, s2b, block=7), ref, rtol=1e-10)


def test_zero_variance_component_has_zero_posterior_var():
    rng = np.random.default_rng(5)
    qs = (6, 4)
    Z = _crossed(rng, qs, 50)
    v = lmm_posterior_var(Z, qs, 1.0, [0.5, 0.0])
    assert np.all(v[6:] == 0)
    np.testing.assert_allclose(v[:6], lmm_posterior_var(Z[:1], qs[:1], 1.0, [0.5]), rtol=1e-12)


@pytest.mark.parametrize('family', ['binomial', 'poisson'])
def test_glmm_posterior_var_matches_dense_laplace(family):
    rng = np.random.default_rng(6)
    qs, n = (8, 5), 200
    Z = _crossed(rng, qs, n)
    s2b = np.array([0.6, 0.9])
    f = rng.normal(0, 0.5, n)
    eta = f + sum(rng.normal(0, np.sqrt(s), q)[z] for s, q, z in zip(s2b, qs, Z))
    y = rng.binomial(1, 1 / (1 + np.exp(-eta))) if family == 'binomial' else rng.poisson(np.exp(eta))
    b = glmm_conditional_modes(Z, qs, y, f, s2b, family=family)
    Zd = _dense_Z(Z, qs)
    W = GLMM_FAMILIES[family]['W'](y, f + Zd @ b, None)
    ref = np.diag(np.linalg.inv(Zd.T @ (W[:, None] * Zd) + np.diag(1 / np.repeat(s2b, qs))))
    np.testing.assert_allclose(glmm_posterior_var(Z, qs, y, f, s2b, b, family=family), ref, rtol=1e-10)


@pytest.mark.parametrize('case', LME4, ids=[c['id'] for c in LME4])
def test_posterior_var_matches_lme4_condvar(case):
    y, f = np.array(case['y'], float), np.array(case['f'], float)
    Z = [np.array(z) for z in case['z']]
    names = ['g%d' % (k + 1) for k in range(len(Z))]
    qs = [len(case['levels'][g]) for g in names]
    s2b = np.array(case['sig2bs'], float)
    # lme4 reports levels sorted as strings; reorder to 0..q-1
    order = {g: np.argsort([int(v) for v in case['levels'][g]]) for g in names}
    b_ref = np.concatenate([np.array(case['b'][g])[order[g]] for g in names])
    pv_ref = np.concatenate([np.array(case['post_var'][g])[order[g]] for g in names])
    if case['family'] == 'gaussian':
        pv = lmm_posterior_var(Z, qs, case['sig2e'], s2b)
        rtol = 1e-6
    else:
        b = glmm_conditional_modes(Z, qs, y, f, s2b, family=case['family'])
        np.testing.assert_allclose(b, b_ref, rtol=1e-5, atol=1e-7)
        pv = glmm_posterior_var(Z, qs, y, f, s2b, b, family=case['family'])
        rtol = 1e-5
    np.testing.assert_allclose(pv, pv_ref, rtol=rtol)


# ------------------------------------------------------------------ estimator
KW = dict(hidden_units=(4,), epochs=3, patience=None, validation_split=0, random_state=0, batch_size=50)


def _data(family, seed=0, n=600):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    a, b = rng.integers(0, 12, n), rng.integers(0, 6, n)
    eta = 0.5 * X[:, 0] + rng.normal(0, 0.8, 12)[a] + rng.normal(0, 0.6, 6)[b]
    if family == 'binomial':
        y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    elif family == 'poisson':
        y = rng.poisson(np.exp(eta)).astype(float)
    else:
        y = eta + rng.normal(size=n)
    G = pd.DataFrame({'a': ['a%d' % v for v in a], 'b': ['b%d' % v for v in b]})
    return X, y, G


@pytest.fixture(scope='module', params=['poisson', 'binomial'])
def glmm_fit(request):
    X, y, G = _data(request.param)
    m = LMMNN('glmm', family=request.param, **KW).fit(X, y, groups=G)
    return m, X, y, G


def _link_f(m, X):
    mu = m.predict(X, include_random_effects=False)
    return np.log(mu) if m.family == 'poisson' else np.log(mu / (1 - mu))


def test_glmm_seen_rows_unchanged(glmm_fit):
    m, X, y, G = glmm_fit
    marg = m.predict(X[:50], groups=G[:50])
    zero = m.predict(X[:50], groups=G[:50], new_groups='zero')
    np.testing.assert_array_equal(marg, zero)
    eta = m._f(m._check_X(X[:50])) + m.predict_random_effects(groups=G[:50])
    np.testing.assert_array_equal(marg, GLMM_FAMILIES[m.family]['mean'](eta))


def test_glmm_unseen_and_partially_seen_rows(glmm_fit):
    m, X, y, G = glmm_fit
    Xn = X[:4]
    Gn = pd.DataFrame({'a': ['new', 'a1', 'new', 'a3'], 'b': ['new', 'new', 'b2', 'b0']})
    eta_f = m._f(m._check_X(Xn))
    ra, rb = m.random_effects_['a'], m.random_effects_['b']
    s2a, s2b = m.sigma2_b_['a'], m.sigma2_b_['b']
    eta = eta_f + np.array([0, ra['a1'], rb['b2'], ra['a3'] + rb['b0']])
    var = np.array([s2a + s2b, s2b, s2a, 0.0])
    got = m.predict(Xn, groups=Gn)
    if m.family == 'poisson':
        np.testing.assert_allclose(got, np.exp(eta + var / 2), rtol=1e-6)
    else:
        rng = np.random.default_rng(7)
        u = rng.normal(size=(400_000, 1)) * np.sqrt(var)
        mc = (1 / (1 + np.exp(-(eta + u)))).mean(0)
        np.testing.assert_allclose(got, mc, rtol=3e-3)
    zero = m.predict(Xn, groups=Gn, new_groups='zero')
    np.testing.assert_allclose(zero, GLMM_FAMILIES[m.family]['mean'](eta), rtol=1e-6)
    assert got[3] == zero[3]


def test_glmm_random_effects_var_and_return_std(glmm_fit):
    m, X, y, G = glmm_fit
    cats = m.categories_
    Z = [cats[0].get_indexer(G['a']), cats[1].get_indexer(G['b'])]
    qs = [len(c) for c in cats]
    s2b = np.array([m.sigma2_b_['a'], m.sigma2_b_['b']])
    b = np.r_[m.random_effects_['a'].to_numpy(), m.random_effects_['b'].to_numpy()]
    Zd = _dense_Z(Z, qs)
    W = GLMM_FAMILIES[m.family]['W'](np.asarray(y, float), _link_f(m, X) + Zd @ b, None)
    ref = np.diag(np.linalg.inv(Zd.T @ (W[:, None] * Zd) + np.diag(1 / np.repeat(s2b, qs))))
    pv = m.random_effects_var_
    assert set(pv) == {'a', 'b'} and pv['a'].index.equals(m.random_effects_['a'].index)
    np.testing.assert_allclose(np.r_[pv['a'].to_numpy(), pv['b'].to_numpy()], ref, rtol=1e-4)
    Gn = pd.DataFrame({'a': ['a1', 'new'], 'b': ['b2', 'b2']})
    _, std = m.predict(X[:2], groups=Gn, return_std=True)
    np.testing.assert_allclose(std ** 2, [pv['a']['a1'] + pv['b']['b2'], m.sigma2_b_['a'] + pv['b']['b2']])
    zb, var = m.predict_random_effects(groups=Gn, return_var=True)
    np.testing.assert_allclose(var, std ** 2)
    np.testing.assert_allclose(zb, m.predict_random_effects(groups=Gn))


def test_gaussian_random_effects_var_and_new_groups_noop():
    X, y, G = _data('gaussian')
    m = LMMNN('intercepts', **KW).fit(X, y, groups=G)
    cats = m.categories_
    Z = [cats[0].get_indexer(G['a']), cats[1].get_indexer(G['b'])]
    qs = [len(c) for c in cats]
    Zd = _dense_Z(Z, qs)
    d = np.repeat([m.sigma2_b_['a'], m.sigma2_b_['b']], qs)
    ref = np.diag(np.linalg.inv(Zd.T @ Zd / m.sigma2_e_ + np.diag(1 / d)))
    pv = m.random_effects_var_
    np.testing.assert_allclose(np.r_[pv['a'].to_numpy(), pv['b'].to_numpy()], ref, rtol=1e-8)
    Gn = pd.DataFrame({'a': ['new', 'a0'], 'b': ['b1', 'new']})
    np.testing.assert_array_equal(m.predict(X[:2], groups=Gn), m.predict(X[:2], groups=Gn, new_groups='zero'))
    pred, std = m.predict(X[:2], groups=Gn, return_std=True)
    np.testing.assert_allclose(std ** 2, [m.sigma2_b_['a'] + pv['b']['b1'], pv['a']['a0'] + m.sigma2_b_['b']])


def test_gaussian_one_factor_random_effects_var_is_a_series():
    X, y, G = _data('gaussian', seed=1)
    m = LMMNN('intercepts', **KW).fit(X, y, groups=G['a'])
    n_j = G['a'].value_counts().reindex(m.categories_[0]).to_numpy()
    expected = 1 / (n_j / m.sigma2_e_ + 1 / m.sigma2_b_['a'])
    assert isinstance(m.random_effects_var_, pd.Series)
    np.testing.assert_allclose(m.random_effects_var_.to_numpy(), expected, rtol=1e-10)


def test_slopes_has_no_posterior_var():
    rng = np.random.default_rng(8)
    n = 300
    X, g, t = rng.uniform(-1, 1, (n, 2)), rng.integers(0, 10, n), rng.uniform(0, 1, n)
    y = X[:, 0] + rng.normal(size=10)[g] + rng.normal(size=n)
    m = LMMNN('slopes', **KW).fit(X, y, groups=g, time=t)
    assert m.random_effects_var_ is None
    with pytest.raises(NotImplementedError):
        m.predict(X[:3], groups=g[:3], time=t[:3], return_std=True)
    with pytest.raises(NotImplementedError):
        m.predict_random_effects(groups=g[:3], time=t[:3], return_var=True)


def test_argument_validation(glmm_fit):
    m, X, y, G = glmm_fit
    with pytest.raises(ValueError):
        m.predict(X[:2], groups=G[:2], new_groups='bogus')
    with pytest.raises(ValueError):
        m.predict(X[:2], groups=G[:2], include_random_effects=False, return_std=True)


def test_marginal_mean_probit_and_negbin():
    from scipy.stats import norm
    rng = np.random.default_rng(11)
    eta, var = np.array([-1.2, 0.0, 0.7]), np.array([0.5, 2.0, 1.0])
    u = rng.normal(size=(400000, 1)) * np.sqrt(var)
    np.testing.assert_allclose(glmm_marginal_mean(eta, var, 'binomial_probit'),
                               norm.cdf(eta + u).mean(axis=0), atol=3e-3)
    np.testing.assert_allclose(glmm_marginal_mean(eta, var, 'negbin'), np.exp(eta + var / 2), rtol=1e-14)


@pytest.mark.parametrize('family,theta', [('binomial_probit', None), ('negbin', 2.0)])
def test_glmm_posterior_var_new_families_match_dense(family, theta):
    rng = np.random.default_rng(12)
    qs, n = (8, 5), 300
    Z = _crossed(rng, qs, n)
    s2b = np.array([0.5, 0.8])
    f = rng.normal(0, 0.5, n)
    eta = f + sum(rng.normal(0, np.sqrt(s), q)[z] for s, q, z in zip(s2b, qs, Z))
    if family == 'negbin':
        y = rng.negative_binomial(theta, theta / (theta + np.exp(eta)))
    else:
        from scipy.stats import norm
        y = rng.binomial(1, norm.cdf(eta))
    b = glmm_conditional_modes(Z, qs, y, f, s2b, family=family, theta=theta)
    Zd = _dense_Z(Z, qs)
    W = GLMM_FAMILIES[family]['W'](np.asarray(y, float), f + Zd @ b, theta)
    ref = np.diag(np.linalg.inv(Zd.T @ (W[:, None] * Zd) + np.diag(1 / np.repeat(s2b, qs))))
    np.testing.assert_allclose(glmm_posterior_var(Z, qs, y, f, s2b, b, family=family, theta=theta), ref,
                               rtol=1e-10)
