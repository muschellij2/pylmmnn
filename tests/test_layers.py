"""The NLL layer's minibatch loss against a direct dense computation."""
import numpy as np
import pytest
import tensorflow as tf
from scipy.spatial.distance import pdist, squareform
from scipy.stats import multivariate_normal

from lmmnn.layers import NLL

rng = np.random.default_rng(1)


def _tf(a, dtype=tf.float32):
    return tf.constant(np.asarray(a).reshape(-1, 1), dtype=dtype)


def _onehot(idx, q):
    Z = np.zeros((len(idx), q))
    Z[np.arange(len(idx)), idx] = 1
    return Z


def test_intercepts_two_crossed_factors():
    n, sig2e, sig2bs = 40, 0.7, np.array([1.3, 0.4], np.float32)
    z0, z1 = np.sort(rng.integers(3, 9, n)), rng.integers(0, 5, n)
    y, f = rng.normal(size=n), rng.normal(size=n)
    layer = NLL('intercepts', sig2e, sig2bs)
    loss = layer.custom_loss_lm(_tf(y), _tf(f), [_tf(z0, tf.int64), _tf(z1, tf.int64)])
    Z0, Z1 = _onehot(z0 - z0.min(), z0.max() - z0.min() + 1), _onehot(z1 - z1.min(), z1.max() - z1.min() + 1)
    V = sig2e * np.eye(n) + sig2bs[0] * Z0 @ Z0.T + sig2bs[1] * Z1 @ Z1.T
    expected = -multivariate_normal(f, V).logpdf(y)
    assert float(tf.reshape(loss, [])) == pytest.approx(expected, rel=1e-4)


def test_slopes_with_correlation():
    n, sig2e, sig2bs, rho = 30, 0.5, np.array([1.0, 0.6], np.float32), 0.3
    z, t = np.sort(rng.integers(0, 6, n)), rng.uniform(0, 1, n)
    y, f = rng.normal(size=n), rng.normal(size=n)
    layer = NLL('slopes', sig2e, sig2bs, rhos=np.array([rho], np.float32), est_cors=['01'])
    loss = layer.custom_loss_lm(_tf(y), _tf(f), [_tf(z, tf.int64), _tf(t)])
    Z0 = _onehot(z, z.max() + 1)
    Z1 = t[:, None] * Z0
    c = rho * np.sqrt(sig2bs[0] * sig2bs[1])
    V = sig2e * np.eye(n) + sig2bs[0] * Z0 @ Z0.T + sig2bs[1] * Z1 @ Z1.T + c * (Z0 @ Z1.T + Z1 @ Z0.T)
    expected = -multivariate_normal(f, V).logpdf(y)
    assert float(tf.reshape(loss, [])) == pytest.approx(expected, rel=1e-4)


def test_spatial():
    q, n, sig2e, sig2bs = 12, 35, 0.5, np.array([1.5, 2.0], np.float32)
    coords = rng.uniform(-3, 3, (q, 2))
    dist = squareform(pdist(coords)) ** 2
    z = np.sort(rng.integers(2, 10, n))
    y, f = rng.normal(size=n), rng.normal(size=n)
    layer = NLL('spatial', sig2e, sig2bs, dist_matrix=dist)
    loss = layer.custom_loss_lm(_tf(y), _tf(f), [_tf(z, tf.int64)])
    Z = _onehot(z, q)
    V = sig2e * np.eye(n) + Z @ (sig2bs[0] * np.exp(-dist / (2 * sig2bs[1]))) @ Z.T
    expected = -multivariate_normal(f, V).logpdf(y)
    assert float(tf.reshape(loss, [])) == pytest.approx(expected, rel=1e-4)


def test_glmm_matches_original_quadrature_loop():
    n, sig2b = 50, 0.8
    z = np.sort(rng.integers(0, 7, n))
    y, f = rng.integers(0, 2, n).astype(float), rng.normal(scale=0.5, size=n)
    layer = NLL('glmm', None, np.array([sig2b], np.float32))
    loss = float(tf.reshape(layer.custom_loss_glm(_tf(y), _tf(f), [_tf(z, tf.int64)]), []))
    x_ks, w_ks = np.polynomial.hermite.hermgauss(5)
    expected = 0.0
    for i in np.unique(z):  # the loop from the original implementation
        y_i, f_i = y[z == i], f[z == i]
        s = np.sqrt(2 * sig2b) * x_ks
        k_sum = sum(np.exp(y_i @ f_i + y_i.sum() * s[k] - np.sum(np.log1p(np.exp(f_i + s[k])))) * w_ks[k] / np.sqrt(np.pi)
                    for k in range(5))
        expected -= np.log(k_sum)
    assert loss == pytest.approx(expected, rel=1e-4)


def test_survival_loss_is_finite_and_differentiable():
    n = 40
    z = np.sort(rng.integers(0, 5, n))
    y, f, event = rng.exponential(size=n) + 0.01, rng.normal(scale=0.3, size=n), rng.integers(0, 2, n)
    layer = NLL('survival', None, np.array([0.5], np.float32), weibull_init=np.array([1.0, 1.2], np.float32))
    with tf.GradientTape() as tape:
        loss = layer.custom_loss_survival(_tf(y), _tf(f), [_tf(z, tf.int64), _tf(event)])
    grads = tape.gradient(loss, layer.trainable_weights)
    assert np.isfinite(float(tf.reshape(loss, [])))
    assert all(g is not None and np.all(np.isfinite(g.numpy())) for g in grads)


def test_variance_weights_use_constraint_objects():
    # Keras 3 before 3.13 (the newest available on Python 3.10) rejects
    # plain callables as weight constraints.
    from tensorflow import keras
    layer = NLL('intercepts', 1.0, [1.0])
    for w in [layer.sig2bs, layer.sig2e]:
        assert isinstance(w.constraint, keras.constraints.Constraint)
    clipped = layer.sig2e.constraint(tf.constant([-1.0, 2.0]))
    np.testing.assert_allclose(clipped.numpy(), [1e-18, 2.0])



def _corr_from_layer(layer, n):
    R = np.eye(n)
    for k, c in enumerate(layer.est_cors):
        R[int(c[0]), int(c[1])] = R[int(c[1]), int(c[0])] = layer.rhos.numpy()[k]
    return R


@pytest.mark.parametrize('est_cors', [['01'], ['01', '02', '12'], ['01', '12'], ['02']])
def test_slope_correlations_always_positive_definite(est_cors):
    """Correlations come from an unconstrained Cholesky parameterisation: any raw
    value gives a valid correlation matrix (clipping each correlation to [-1, 1]
    separately does not, for three or more random coefficients)."""
    from lmmnn.layers import _corr_cholesky
    rng = np.random.default_rng(0)
    layer = NLL('slopes', 1.0, [1.0, 1.0, 1.0], rhos=np.zeros(len(est_cors)), est_cors=est_cors)
    pairs = layer._cor_pairs
    for _ in range(200):
        layer.rhos_raw.assign(rng.normal(0, 3, len(est_cors)).astype(np.float32))
        R = _corr_from_layer(layer, 3)
        assert np.linalg.eigvalsh(R).min() > 0
        # correlations not estimated are exactly 0 in L L^T, not just left out
        L = np.array([row + [0.0] * (3 - len(row)) for row in
                      _corr_cholesky(layer.rhos_raw.numpy().astype(np.float64), pairs, 3)])
        full = L @ L.T
        np.testing.assert_allclose(np.diag(full), 1.0, atol=1e-12)
        for c, r in [(0, 1), (0, 2), (1, 2)]:
            if '%d%d' % (c, r) not in est_cors:
                assert abs(full[c, r]) < 1e-12


def test_slope_correlations_initial_values_kept():
    layer = NLL('slopes', 1.0, [1.0, 0.5, 0.2], rhos=[0.3, -0.2, 0.4], est_cors=['01', '02', '12'])
    np.testing.assert_allclose(layer.rhos.numpy(), [0.3, -0.2, 0.4], atol=1e-6)
    np.testing.assert_allclose(layer.get_vars()[2], [0.3, -0.2, 0.4], atol=1e-6)
    with pytest.raises(ValueError, match='positive-definite'):
        NLL('slopes', 1.0, [1.0, 1.0, 1.0], rhos=[0.9, 0.9, -0.9], est_cors=['01', '02', '12'])


@pytest.mark.parametrize('rhos, est_cors, match', [
    ([0.1], ['10'], 'two digits'),
    ([0.1], ['03'], 'two digits'),
    ([0.1], ['0-1'], 'two digits'),
    ([0.1, 0.2], ['01', '01'], 'unique'),
    ([0.1], ['01', '02'], 'same length'),
])
def test_slope_est_cors_validated(rhos, est_cors, match):
    with pytest.raises(ValueError, match=match):
        NLL('slopes', 1.0, [1.0, 1.0, 1.0], rhos=np.array(rhos, np.float32), est_cors=est_cors)
