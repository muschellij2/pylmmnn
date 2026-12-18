"""get_config round trip, spatial batch kernel over present locations, single-level
grouping factors rejected, warning when an SGD variance hits its lower bound."""
import numpy as np
import pytest
import tensorflow as tf
from scipy.spatial.distance import pdist, squareform

from lmmnn import LMMNN
from lmmnn.layers import NLL


@pytest.mark.parametrize('kw', [
    dict(mode='intercepts', sig2e=1.0, sig2bs=[0.5, 0.2]),
    dict(mode='slopes', sig2e=1.0, sig2bs=[1.0, 0.5], rhos=[0.3], est_cors=['01']),
    dict(mode='glmm', sig2e=None, sig2bs=[0.7], family='poisson', glmm_method='laplace'),
    dict(mode='spatial', sig2e=1.0, sig2bs=[1.0, 2.0], dist_matrix=np.array([[0., 1.], [1., 0.]])),
])
def test_nll_config_round_trip(kw):
    layer = NLL(**kw, name='nll')
    clone = NLL.from_config(layer.get_config())
    for a in ('mode', 'family', 'glmm_method', 'est_cors'):
        assert getattr(clone, a) == getattr(layer, a)
    for w, v in zip(layer.weights, clone.weights):
        np.testing.assert_allclose(w.numpy(), v.numpy())


def _spatial_V(layer, codes, n):
    y = tf.zeros([n, 1]); f = tf.zeros([n, 1])
    return float(tf.reshape(layer.custom_loss_lm(y + 1.0, f, [tf.constant(codes.reshape(-1, 1))]), []))


def test_spatial_batch_loss_uses_present_locations_only():
    rng = np.random.default_rng(0)
    coords = rng.uniform(size=(500, 2))
    dist = squareform(pdist(coords)) ** 2
    layer = NLL('spatial', 0.7, np.array([1.3, 0.05], np.float32), dist_matrix=dist)
    codes = np.array([3, 3, 7, 499, 250, 7])  # spans almost the whole code range
    loss = _spatial_V(layer, codes, len(codes))
    # reference: dense marginal NLL over just those rows
    D = 1.3 * np.exp(-dist[np.ix_(codes, codes)] / (2 * 0.05))
    V = D + 0.7 * np.eye(len(codes))
    r = np.ones(len(codes))
    ref = 0.5 * (len(codes) * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + r @ np.linalg.solve(V, r))
    assert loss == pytest.approx(ref, rel=1e-4)


def test_single_level_grouping_factor_rejected():
    X = np.random.default_rng(1).normal(size=(20, 2))
    with pytest.raises(ValueError, match='1 level'):
        LMMNN(epochs=1).fit(X, X[:, 0], groups=np.zeros(20))
    G = np.c_[np.repeat([0, 1], 10), np.zeros(20)]
    with pytest.raises(ValueError, match='1 level'):
        LMMNN(epochs=1).fit(X, X[:, 0], groups=G)


def test_warns_when_sgd_variance_hits_floor(monkeypatch):
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(10), 5)
    X = rng.normal(size=(50, 2))
    real = NLL.get_vars
    monkeypatch.setattr(NLL, 'get_vars', lambda self: (lambda v: (v[0], np.array([1e-18], np.float32), v[2], v[3]))(real(self)))
    with pytest.warns(RuntimeWarning, match='lower bound'):
        LMMNN(hidden_units=(4,), epochs=1, patience=None, validation_split=0).fit(X, X[:, 0], groups=g)
