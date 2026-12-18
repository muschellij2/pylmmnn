"""Poisson GLMM (log link) with one or more crossed random intercepts.

Reference values come from lme4::glmer(family = poisson, nAGQ = 1) evaluated at
fixed variance components with the network output as an offset; see
tests/reference/glmer_laplace.R (which regenerates glmer_poisson_cases.json).
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from lmmnn import LMMNN
from lmmnn.calc_b_hat import glmm_conditional_modes, glmm_laplace_nll_full, glmm_refit_variances
from lmmnn.layers import NLL, glmm_laplace_nll

HERE = os.path.dirname(__file__)
CASES = json.load(open(os.path.join(HERE, 'reference', 'glmer_poisson_cases.json')))
IDS = [c['id'] for c in CASES]


def _col(a, dtype=tf.float32):
    return tf.constant(np.asarray(a).reshape(-1, 1), dtype=dtype)


def _unpack(case):
    return (np.array(case['y'], float), np.array(case['f'], float), [np.array(z) for z in case['z']])


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_laplace_nll_matches_glmer(case):
    y, f, Zs = _unpack(case)
    nll = glmm_laplace_nll(tf.constant(y), tf.constant(f), [tf.constant(z, tf.int64) for z in Zs],
                           tf.constant(case['sig2bs'], tf.float64), family='poisson')
    np.testing.assert_allclose(float(nll), case['nll_glmer_laplace'], rtol=1e-7)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_layer_uses_laplace_for_poisson(case):
    # one grouping factor too: Gauss-Hermite is only used for the binomial family
    y, f, Zs = _unpack(case)
    layer = NLL('glmm', None, np.array(case['sig2bs'], np.float32), family='poisson')
    loss = layer.custom_loss_glm(_col(y), _col(f), [_col(z, tf.int64) for z in Zs])
    np.testing.assert_allclose(float(tf.reshape(loss, [])), case['nll_glmer_laplace'], rtol=1e-6)


@pytest.mark.parametrize('case', [CASES[i] for i in (0, 3, 5)], ids=[IDS[i] for i in (0, 3, 5)])
def test_laplace_gradients_match_finite_differences(case):
    y, Zs = tf.constant(case['y'], tf.float64), [tf.constant(z, tf.int64) for z in case['z']]
    s2 = tf.Variable(case['sig2bs'], dtype=tf.float64)
    f = tf.Variable(case['f'], dtype=tf.float64)

    def nll(f_, s2_):
        return glmm_laplace_nll(y, f_, Zs, s2_, out_dtype=tf.float64, family='poisson')

    with tf.GradientTape() as tape:
        loss = nll(f, s2)
    g_s2, g_f = tape.gradient(loss, [s2, f])
    h = 1e-6
    for k in range(len(case['sig2bs'])):
        e = np.zeros(len(case['sig2bs'])); e[k] = h
        fd = (float(nll(f, s2 + e)) - float(nll(f, s2 - e))) / (2 * h)
        np.testing.assert_allclose(g_s2.numpy()[k], fd, rtol=1e-4, atol=1e-7)  # FD noise from the inner Newton solve
    for i in [0, 7, len(case['f']) - 1]:
        e = np.zeros(len(case['f'])); e[i] = h
        fd = (float(nll(f + e, s2)) - float(nll(f - e, s2))) / (2 * h)
        np.testing.assert_allclose(g_f.numpy()[i], fd, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_conditional_modes_match_glmer(case):
    y, f, Zs = _unpack(case)
    qs = [z.max() + 1 for z in Zs]
    b = glmm_conditional_modes(Zs, qs, y, f, case['sig2bs'], family='poisson')
    start = 0
    for k, q in enumerate(qs):
        ref = case['b_modes']['g%d' % (k + 1)]
        present = [level for level in range(q) if str(level) in ref]
        expected = np.array([ref[str(level)] for level in present])
        np.testing.assert_allclose(b[start:start + q][present], expected, rtol=1e-6, atol=1e-8)
        start += q


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_full_data_laplace_nll_matches_glmer(case):
    y, f, Zs = _unpack(case)
    nll = glmm_laplace_nll_full(Zs, [z.max() + 1 for z in Zs], y, f, case['sig2bs'], family='poisson')
    np.testing.assert_allclose(nll, case['nll_glmer_laplace'], rtol=1e-7)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_refit_variances_matches_glmer_mle(case):
    y, f, Zs = _unpack(case)
    s2, nll = glmm_refit_variances(Zs, [z.max() + 1 for z in Zs], y, f, np.ones(len(Zs)), family='poisson')
    refs = np.atleast_1d(case['glmer_mle_sig2bs'])  # R writes length-1 as scalar
    # a variance on glmer's boundary (0) stops at our lower bound 1e-6: NLL ~1e-4 higher
    np.testing.assert_allclose(nll, case['glmer_mle_nll'], rtol=1e-7, atol=2e-4 if refs.min() < 1e-4 else 1e-5)
    for ours, ref in zip(s2, refs):
        if ref < 1e-4:  # glmer at the boundary (variance 0); we stop at the lower bound
            assert ours < 1e-3
        else:
            np.testing.assert_allclose(ours, ref, rtol=2e-3)


def test_binomial_default_is_unchanged():
    layer = NLL('glmm', None, np.array([1.0], np.float32))
    assert layer.family == 'binomial'
    with pytest.raises(ValueError, match='family must be one of'):
        NLL('glmm', None, np.array([1.0], np.float32), family='gamma')


# ------------------------------------------------------------------ estimator
def _fx(X):
    return 0.5 * np.cos(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.3 * X[:, 0] * X[:, 2]


@pytest.fixture(scope='module')
def poisson_crossed():
    rng = np.random.default_rng(3)
    n, q1, q2 = 5000, 80, 40
    X = rng.uniform(-1, 1, (n, 3))
    g = np.column_stack([rng.integers(0, q1, n), rng.integers(0, q2, n)])
    b1, b2 = rng.normal(0, np.sqrt(0.3), q1), rng.normal(0, np.sqrt(0.6), q2)
    y = rng.poisson(np.exp(0.5 + _fx(X) + b1[g[:, 0]] + b2[g[:, 1]]))
    groups = pd.DataFrame({'a': g[:, 0], 'b': g[:, 1]})
    tr = np.arange(n) < 4000
    m = LMMNN('glmm', family='poisson', hidden_units=(32, 16), epochs=60, patience=10,
              random_state=1).fit(X[tr], y[tr], groups=groups[tr])
    return m, X, y, groups, tr, b1, b2


def test_estimator_poisson_crossed_recovers(poisson_crossed):
    m, X, y, groups, tr, b1, b2 = poisson_crossed
    # sample variances of the true effects
    assert m.sigma2_b_['a'] == pytest.approx(np.var(b1), rel=0.4)
    assert m.sigma2_b_['b'] == pytest.approx(np.var(b2), rel=0.4)
    assert set(m.variance_gap_) == {'a', 'b'}
    assert np.corrcoef(m.random_effects_['a'].to_numpy(), b1)[0, 1] > 0.85
    assert np.corrcoef(m.random_effects_['b'].to_numpy(), b2)[0, 1] > 0.9


def test_estimator_poisson_reported_values_are_the_refit(poisson_crossed):
    m, X, y, groups, tr = poisson_crossed[:5]
    eta = np.log(m.predict(X[tr], include_random_effects=False))
    s2, _ = glmm_refit_variances([groups['a'].to_numpy()[tr], groups['b'].to_numpy()[tr]],
                                 [len(c) for c in m.categories_], y[tr], eta,
                                 [m.sigma2_b_minibatch_['a'], m.sigma2_b_minibatch_['b']], family='poisson')
    np.testing.assert_allclose([m.sigma2_b_['a'], m.sigma2_b_['b']], s2, rtol=2e-3)


def test_estimator_poisson_predicts_counts(poisson_crossed):
    m, X, y, groups, tr = poisson_crossed[:5]
    mu = m.predict(X[~tr], groups=groups[~tr])
    mu_fixed = m.predict(X[~tr], groups=groups[~tr], include_random_effects=False)
    assert np.all(mu > 0)

    def deviance(mu_):
        yt = y[~tr]
        return 2 * np.sum(np.where(yt > 0, yt * np.log(np.where(yt > 0, yt, 1) / mu_), 0) - (yt - mu_))
    assert deviance(mu) < 0.8 * deviance(mu_fixed)


def test_estimator_poisson_single_group():
    rng = np.random.default_rng(4)
    q, m_ = 100, 20
    g = np.repeat(np.arange(q), m_)
    X = rng.uniform(-1, 1, (g.size, 3))
    b = rng.normal(0, np.sqrt(0.5), q)
    y = rng.poisson(np.exp(_fx(X) + b[g]))
    est = LMMNN('glmm', family='poisson', hidden_units=(32, 16), epochs=60, patience=10,
                random_state=1).fit(X, y, groups=g)
    assert est.sigma2_b_['group0'] == pytest.approx(np.var(b), rel=0.35)
    assert np.corrcoef(est.random_effects_.to_numpy(), b)[0, 1] > 0.9


def test_estimator_poisson_validates_counts():
    X = np.zeros((10, 2))
    with pytest.raises(ValueError, match='non-negative integer counts'):
        LMMNN('glmm', family='poisson').fit(X, np.r_[np.ones(9), -1], groups=np.arange(10) % 2)
    with pytest.raises(ValueError, match='non-negative integer counts'):
        LMMNN('glmm', family='poisson').fit(X, np.r_[np.ones(9), 0.5], groups=np.arange(10) % 2)
    with pytest.raises(ValueError, match='family must be one of'):
        LMMNN('glmm', family='gamma').fit(X, np.ones(10), groups=np.arange(10) % 2)
