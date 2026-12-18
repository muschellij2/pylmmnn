"""Full-data Gaussian variance refit, restore_best_weights and the convergence
diagnostic of the LMMNN estimator."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.stats import multivariate_normal

from lmmnn import LMMNN
from lmmnn.calc_b_hat import lmm_nll_full, lmm_refit_variances


def _dense_nll(Z_idxs, qs, r, s2e, s2bs):
    V = s2e * np.eye(r.size)
    for z, q, s2b in zip(Z_idxs, qs, s2bs):
        Z = np.eye(q)[z]
        V += s2b * Z @ Z.T
    return -multivariate_normal(np.zeros(r.size), V).logpdf(r)


def _crossed_data(rng, n, qs, s2e, s2bs):
    Z_idxs = [rng.integers(0, q, n) for q in qs]
    r = rng.normal(0, np.sqrt(s2e), n)
    for z, q, s2b in zip(Z_idxs, qs, s2bs):
        r += rng.normal(0, np.sqrt(s2b), q)[z]
    return Z_idxs, r


@pytest.mark.parametrize("qs,s2bs", [([7], [0.8]), ([5, 9], [0.5, 2.0]), ([4, 6, 3], [1.0, 0.1, 3.0])])
def test_nll_matches_dense_mvn(qs, s2bs):
    rng = np.random.default_rng(len(qs))
    Z_idxs, r = _crossed_data(rng, 80, qs, 1.3, s2bs)
    for s2e, s2 in [(1.3, s2bs), (0.4, [2.5] * len(qs)), (3.0, [1e-4] * len(qs))]:
        assert lmm_nll_full(Z_idxs, qs, r, s2e, s2) == pytest.approx(_dense_nll(Z_idxs, qs, r, s2e, s2), rel=1e-10)


@pytest.mark.parametrize("qs", [[10], [8, 12]])
def test_refit_is_the_dense_mle(qs):
    rng = np.random.default_rng(10 + len(qs))
    Z_idxs, r = _crossed_data(rng, 150, qs, 1.0, [0.7] * len(qs))
    f = rng.normal(size=r.size)
    s2e, s2bs, nll = lmm_refit_variances(Z_idxs, qs, r + f, f, 1.0, np.ones(len(qs)))
    dense = minimize(lambda t: _dense_nll(Z_idxs, qs, r, np.exp(t[0]), np.exp(t[1:])),
                     np.zeros(len(qs) + 1), method='Nelder-Mead',
                     options={'xatol': 1e-9, 'fatol': 1e-12, 'maxiter': 20000})
    np.testing.assert_allclose(np.r_[s2e, s2bs], np.exp(dense.x), rtol=1e-4)
    assert nll == pytest.approx(dense.fun, abs=1e-7)


def test_refit_single_intercept_matches_closed_form():
    # balanced one-way layout: the ML estimates have a closed form from the ANOVA
    # mean squares, s2e = MSW and s2b = ((1 - 1/q) MSB - MSW) / m, if positive
    rng = np.random.default_rng(3)
    q, m = 40, 6
    z = np.repeat(np.arange(q), m)
    r = rng.normal(0, 0.9, q)[z] + rng.normal(0, 1.1, q * m)
    means = pd.Series(r).groupby(z).mean().to_numpy()
    msw = np.sum((r - means[z]) ** 2) / (q * (m - 1))
    ssb = m * np.sum((means - r.mean()) ** 2)
    s2b_ml = (ssb / q - msw) / m
    # with no fixed intercept, ML centres at 0 rather than at the grand mean
    r = r - r.mean()
    s2e, s2bs, _ = lmm_refit_variances([z], [q], r, np.zeros_like(r), 1.0, [1.0])
    assert s2e == pytest.approx(msw, rel=1e-5)
    assert s2bs[0] == pytest.approx(s2b_ml, rel=1e-4)


def test_refit_returns_zero_on_the_boundary():
    rng = np.random.default_rng(4)
    q, m = 30, 5
    z = np.repeat(np.arange(q), m)
    # within-group anti-correlation: the between-group mean square is far too small
    r = rng.normal(0, 1, q * m)
    r = r - pd.Series(r).groupby(z).transform('mean').to_numpy()
    _, s2bs, _ = lmm_refit_variances([z], [q], r, np.zeros_like(r), 1.0, [1.0])
    assert s2bs[0] == 0.0


# ------------------------------------------------------------------ estimator
def _fx(X):
    return np.cos(2 * X[:, 0]) + X[:, 1] ** 2 + X[:, 0] * X[:, 2]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    q, m = 150, 12
    g = np.repeat(np.arange(q), m)
    X = rng.uniform(-1, 1, (g.size, 3))
    y = _fx(X) + rng.normal(0, np.sqrt(0.5), q)[g] + rng.normal(0, 1, g.size)
    return X, y, g


FAST = dict(hidden_units=(32, 16), epochs=80, patience=8, random_state=1)


def test_refit_variances_are_the_full_data_mle_given_f(data):
    X, y, g = data
    est = LMMNN(**FAST).fit(X, y, groups=g)
    f = est.predict(X, include_random_effects=False)
    s2e, s2bs, _ = lmm_refit_variances([g], [np.unique(g).size], y, f, 1.0, [1.0])
    assert est.sigma2_e_ == pytest.approx(s2e, rel=1e-5)
    assert est.sigma2_b_['group0'] == pytest.approx(s2bs[0], rel=1e-5)
    assert set(est.variance_gap_) == {'residual', 'group0'}
    assert est.sigma2_e_minibatch_ == pytest.approx(est.variance_history_['sigma2_e'].iloc[est.best_epoch_ - 1], rel=1e-6)


def test_refit_rescues_unconverged_sgd_variances(data):
    # after 10 epochs f has been learnt but the SGD variance of the random
    # intercept still lags it (0.64, start value 1); the full-data refit given
    # that f is already where 40 epochs of SGD end up
    X, y, g = data
    kw = dict(hidden_units=(32, 16), patience=None, learning_rate=0.003, random_state=1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        short = LMMNN(epochs=10, **kw).fit(X, y, groups=g)
        long = LMMNN(epochs=40, **kw).fit(X, y, groups=g)
    assert short.sigma2_b_minibatch_['group0'] > 1.25 * long.sigma2_b_minibatch_['group0']
    assert short.variance_gap_['group0'] > 0.25
    assert short.sigma2_b_['group0'] == pytest.approx(long.sigma2_b_minibatch_['group0'], rel=0.05)
    assert long.variance_gap_['group0'] < 0.05


def test_warns_when_sgd_variances_unconverged_and_refit_disabled(data):
    X, y, g = data
    with pytest.warns(RuntimeWarning, match='had not converged'):
        est = LMMNN(hidden_units=(32, 16), epochs=10, patience=None, learning_rate=0.003, refit_variances=False,
                    random_state=1).fit(X, y, groups=g)
    assert est.sigma2_b_ == est.sigma2_b_minibatch_
    assert est.sigma2_e_ == est.sigma2_e_minibatch_


def test_restore_best_weights(data):
    X, y, g = data
    est = LMMNN(**FAST).fit(X, y, groups=g)
    hist = est.history_.history['val_loss']
    assert est.best_epoch_ == int(np.argmin(hist)) + 1
    # the variance weights returned are those of the best epoch, not the last
    row = est.variance_history_.loc[est.best_epoch_]
    assert est.sigma2_b_minibatch_['group0'] == pytest.approx(row['sigma2_b0'], rel=1e-6)
    off = LMMNN(**dict(FAST, restore_best_weights=False)).fit(X, y, groups=g)
    assert off.best_epoch_ == off.n_epochs_
    assert off.sigma2_b_minibatch_['group0'] == pytest.approx(off.variance_history_['sigma2_b0'].iloc[-1], rel=1e-6)


def test_validation_rows_are_drawn_within_groups(data):
    X, y, g = data
    rng = np.random.default_rng(5)
    perm = rng.permutation(g.size)  # fit on shuffled rows
    est = LMMNN(**dict(FAST, epochs=2, patience=None)).fit(X[perm], y[perm], groups=g[perm])
    vi = est.validation_index_
    gp = g[perm]
    assert abs(vi.size - round(0.1 * g.size)) <= len(np.unique(g))
    # validation rows come from many groups, and every group keeps a training row
    assert len(np.unique(gp[vi])) > 0.5 * min(vi.size, len(np.unique(g)))
    train = np.setdiff1d(np.arange(g.size), vi)
    assert set(np.unique(gp[train])) == set(np.unique(g))
    # reproducible with random_state
    est2 = LMMNN(**dict(FAST, epochs=2, patience=None)).fit(X[perm], y[perm], groups=g[perm])
    np.testing.assert_array_equal(vi, est2.validation_index_)


def test_validation_keeps_singleton_groups_in_training():
    rng = np.random.default_rng(6)
    g = np.r_[np.arange(30), np.repeat(np.arange(30, 40), 10)]  # 30 groups with one row
    X = rng.normal(size=(g.size, 2))
    y = X[:, 0] + rng.normal(size=g.size)
    est = LMMNN(**dict(FAST, epochs=1, patience=None, validation_split=0.5)).fit(X, y, groups=g)
    assert not np.isin(g[est.validation_index_], np.arange(30)).any()


def test_validation_whole_groups_holds_out_complete_groups(data):
    X, y, g = data
    est = LMMNN(**dict(FAST, epochs=1, patience=None, validation_strategy='whole_groups')).fit(X, y, groups=g)
    vi = est.validation_index_
    held = np.unique(g[vi])
    train = np.setdiff1d(np.arange(g.size), vi)
    assert not np.isin(g[train], held).any()           # no group on both sides
    assert vi.size >= 0.1 * g.size and held.size < len(np.unique(g))
    with pytest.raises(ValueError, match='validation_strategy'):
        LMMNN(**dict(FAST, epochs=1, validation_strategy='nope')).fit(X, y, groups=g)
