"""Logistic GLMM with one grouping factor and large clusters.

The paper's fixed 5-point Gauss-Hermite rule cannot resolve a posterior for
b_i that is narrower than its grid: random effects snap to sqrt(2 sig2b) x_k,
and the plain-exponential form of the posterior mean underflowed to 0. The
estimator now uses Laplace (as glmer does); the legacy calc_b_hat works in log
space.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from lmmnn import LMMNN
from lmmnn.calc_b_hat import calc_b_hat, glmm_conditional_modes, glmm_refit_variances
from lmmnn.layers import NLL, glmm_laplace_nll
import tensorflow as tf

HERE = os.path.dirname(__file__)
# made by tests/reference/make_single_factor_cases.py + glmer_laplace.R / glmer_single_linear.R
CASES = json.load(open(os.path.join(HERE, 'reference', 'glmer_single_factor_cases.json')))
LINEAR = json.load(open(os.path.join(HERE, 'reference', 'glmer_single_linear.json')))
IDS = [c['id'] for c in CASES]


def _unpack(c):
    return np.array(c['y'], float), np.array(c['f'], float), np.array(c['z'][0]), c['sig2bs']


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_conditional_modes_match_glmer(case):
    y, f, z, s2 = _unpack(case)
    q = z.max() + 1
    b = glmm_conditional_modes([z], [q], y, f, s2)
    ref = np.array([case['b_modes']['g1'][str(i)] for i in range(q)])
    np.testing.assert_allclose(b, ref, atol=1e-6)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_laplace_layer_matches_glmer(case):
    y, f, z, s2 = _unpack(case)
    col = lambda a, d=tf.float32: tf.constant(np.asarray(a).reshape(-1, 1), d)
    loss = NLL('glmm', None, np.array(s2, np.float32), glmm_method='laplace').custom_loss_glm(
        col(y), col(f), [col(z, tf.int64)])
    np.testing.assert_allclose(float(tf.reshape(loss, [])), case['nll_glmer_laplace'], rtol=1e-6)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_refit_matches_glmer_mle(case):
    y, f, z, s2 = _unpack(case)
    s2_hat, _ = glmm_refit_variances([z], [z.max() + 1], y, f, [0.5])
    np.testing.assert_allclose(s2_hat, case['glmer_mle_sig2bs'], rtol=2e-3)


def test_huge_clusters_conditional_modes_near_truth():
    case = CASES[IDS.index('S1_n3000')]
    y, f, z, s2 = _unpack(case)
    b = glmm_conditional_modes([z], [3], y, f, s2)
    np.testing.assert_allclose(b, case['b_true'], atol=0.15)   # the old b_hat was exactly 0


def test_estimator_matches_glmer_with_linear_f():
    X, y, g = np.array(LINEAR['X'], np.float32), np.array(LINEAR['y']), np.array(LINEAR['g'])
    m = LMMNN('glmm', hidden_units=(16,), epochs=200, patience=20, batch_size=200,
              learning_rate=0.01, random_state=0).fit(X, y, groups=g)
    b_hat = m.random_effects_.reindex(np.arange(g.max() + 1)).to_numpy()
    assert np.corrcoef(b_hat, LINEAR['glmer_ranef'])[0, 1] > 0.99
    assert abs(m.sigma2_b_['group0'] / LINEAR['glmer_sig2b'] - 1) < 0.2


def _legacy_b_hat(z, y, f, q, s2b):
    X_df = pd.DataFrame({'z0': z})
    return calc_b_hat(X_df, pd.Series(y), f, [q], None, 1.0, [s2b], [], False, None,
                      None, 'glmm', [], [], None, [])


def test_legacy_posterior_mean_does_not_underflow():
    rng = np.random.default_rng(0)
    n_i, b_true = 3000, np.array([-1.0, 0.4, 1.2])
    z = np.repeat(np.arange(3), n_i)
    f = rng.normal(0, 0.5, z.size)
    y = (rng.random(z.size) < 1 / (1 + np.exp(-(f + b_true[z])))).astype(float)
    b = _legacy_b_hat(z, y, f, 3, 1.0)
    assert np.all(np.isfinite(b))
    assert np.all(np.sign(b) == np.sign(b_true))   # was exactly 0 for every cluster


def test_legacy_posterior_mean_unchanged_for_small_clusters():
    rng = np.random.default_rng(1)
    q, s2b = 8, 0.7
    z = rng.integers(0, q, 120)
    f = rng.normal(0, 1, z.size)
    y = rng.integers(0, 2, z.size).astype(float)
    x_ks, w_ks = np.polynomial.hermite.hermgauss(5)
    expected = np.zeros(q)
    for i in range(q):  # the original plain-exponential formula
        yi, fi = y[z == i], f[z == i]
        sk = np.sqrt(2 * s2b) * x_ks
        k = np.array([np.exp(yi @ fi + yi.sum() * s - np.log1p(np.exp(fi + s)).sum()) for s in sk]) * w_ks
        expected[i] = k @ sk / k.sum()
    np.testing.assert_allclose(_legacy_b_hat(z, y, f, q, s2b), expected, rtol=1e-10, atol=1e-12)


def test_layer_laplace_option_matches_laplace_nll():
    rng = np.random.default_rng(2)
    z = np.sort(rng.integers(0, 6, 200))
    f = rng.normal(0, 1, 200).astype(np.float32)
    y = rng.integers(0, 2, 200).astype(np.float32)
    col = lambda a, d=tf.float32: tf.constant(np.asarray(a).reshape(-1, 1), d)
    lay = NLL('glmm', 1.0, [0.8], glmm_method='laplace')
    got = lay.custom_loss_glm(col(y), col(f), [col(z, tf.int64)])
    ref = glmm_laplace_nll(col(y), col(f), [col(z, tf.int64)], tf.constant([0.8]))
    np.testing.assert_allclose(got.numpy(), ref.numpy(), rtol=1e-6)
    quad = NLL('glmm', 1.0, [0.8]).custom_loss_glm(col(y), col(f), [col(z, tf.int64)])
    assert abs(quad.numpy() - got.numpy()) > 1e-4   # default (paper) path unchanged


def test_estimator_large_clusters_no_grid_snapping():
    rng = np.random.default_rng(3)
    q, n_i, s2b = 40, 80, 0.8
    X = rng.normal(size=(q * n_i, 3)).astype(np.float32)
    g = np.repeat(np.arange(q), n_i)
    b = rng.normal(0, np.sqrt(s2b), q)
    eta = np.sin(X[:, 0]) + 0.5 * X[:, 1] + b[g]
    y = (rng.random(eta.size) < 1 / (1 + np.exp(-eta))).astype(int)
    m = LMMNN('glmm', hidden_units=(16,), epochs=60, patience=10, batch_size=200,
              random_state=0).fit(X, y, groups=g)
    b_hat = m.random_effects_.reindex(np.arange(q)).to_numpy()
    assert np.unique(np.round(b_hat, 3)).size > 20      # a 5-point grid gives at most 5 values
    assert np.corrcoef(b_hat, b)[0, 1] > 0.9
    f = np.log(1 / (1 / m.predict(X, groups=g, include_random_effects=False) - 1))
    s2_ref, _ = glmm_refit_variances([g], [q], y, f, [m.sigma2_b_minibatch_['group0']])
    np.testing.assert_allclose(m.sigma2_b_['group0'], s2_ref[0], rtol=2e-3)
    np.testing.assert_allclose(b_hat, glmm_conditional_modes([g], [q], y, f, [m.sigma2_b_['group0']]),
                               rtol=1e-3, atol=1e-5)


def test_without_refit_minibatch_equals_reported():
    case = CASES[IDS.index('S1_small')]
    y, f, z, _ = _unpack(case)
    X = np.column_stack([f, np.random.default_rng(0).normal(size=f.size)]).astype(np.float32)
    m = LMMNN('glmm', hidden_units=(8,), epochs=5, refit_variances=False, random_state=0).fit(X, y.astype(int), groups=z)
    assert m.sigma2_b_ == m.sigma2_b_minibatch_
