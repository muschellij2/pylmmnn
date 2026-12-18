"""The minibatch Laplace loss: consistent iterates and a reported convergence check."""
import types
import warnings

import numpy as np
import pytest
import tensorflow as tf

from lmmnn import LMMNN
from lmmnn.layers import glmm_laplace_nll


def _hard_case(seed=0):
    # near-separation: one cluster, huge variance, all-ones response mostly
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(2), 50)
    y = (rng.random(100) < np.where(z == 0, 0.98, 0.03)).astype(float)
    return y, np.zeros(100), z, 400.0


@pytest.mark.parametrize('family', ['binomial', 'poisson'])
def test_laplace_step_reported_and_converges(family):
    y, f, z, s2 = _hard_case()
    if family == 'poisson':
        y = np.where(y > 0, 30.0, 0.0)
    args = (tf.constant(y), tf.constant(f), [tf.constant(z)], tf.constant([s2], tf.float64))
    nll20, step20 = glmm_laplace_nll(*args, n_iter=20, out_dtype=tf.float64, family=family, return_step=True)
    nll200 = glmm_laplace_nll(*args, n_iter=200, out_dtype=tf.float64, family=family)
    assert float(step20) < 1e-8
    assert float(nll20) == pytest.approx(float(nll200), abs=1e-9)
    _, step2 = glmm_laplace_nll(*args, n_iter=2, out_dtype=tf.float64, family=family, return_step=True)
    assert float(step2) > 1e-3


def test_quadratic_term_uses_final_iterate():
    # with alpha and a from the same iterate, the loss equals the Laplace formula
    # evaluated at the returned mode, recomputed independently
    y, f, z, s2 = _hard_case(1)
    nll = float(glmm_laplace_nll(tf.constant(y), tf.constant(f), [tf.constant(z)],
                                 tf.constant([s2], tf.float64), n_iter=50, out_dtype=tf.float64))
    from lmmnn.calc_b_hat import glmm_laplace_nll_full
    full = glmm_laplace_nll_full([z], [2], y, f, [s2])
    assert nll == pytest.approx(full, rel=1e-8)


def test_estimator_records_and_warns_on_nonconvergence():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(20), 10)
    X = rng.normal(size=(200, 2))
    y = (rng.random(200) < 1 / (1 + np.exp(-(X[:, 0] + rng.normal(0, 1, 20)[g])))).astype(float)
    m = LMMNN('glmm', hidden_units=(4,), epochs=2, patience=None, validation_split=0,
              random_state=0).fit(X, y, groups=g)
    assert 0 <= m.laplace_max_step_ < 1e-6
    y2, f2, z2, s2 = _hard_case()
    with pytest.warns(RuntimeWarning, match='Laplace mode'):
        m._check_laplace_convergence(types.SimpleNamespace(laplace_iters=1), f2, y2,
                                     z2.reshape(-1, 1), [s2])
    assert m.laplace_max_step_ > 1e-6
