"""LMMNN's own warnings have a class of their own, and converged_ always says
whether the random effects were computed reliably."""
import warnings

import numpy as np
import pytest

import lmmnn.calc_b_hat as cbh
from lmmnn import LMMNN, LMMNNWarning
from lmmnn.layers import NLL


def _gauss(seed=0, q=15, m=8, crossed=False):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(q), m)
    G = np.c_[g, rng.integers(0, 6, g.size)] if crossed else g
    X = rng.normal(size=(g.size, 2))
    y = X[:, 0] + rng.normal(0, 0.7, q)[g] + rng.normal(size=g.size)
    if crossed:
        y += rng.normal(0, 0.5, 6)[G[:, 1]]
    return X, y, G


def _fit(**kw):
    return LMMNN(hidden_units=(4,), epochs=2, patience=None, validation_split=0, random_state=0, **kw)


def test_lmmnn_warning_is_a_runtime_warning():
    assert issubclass(LMMNNWarning, RuntimeWarning)


def test_variance_gap_warning_has_the_class():
    X, y, G = _gauss()
    with pytest.warns(LMMNNWarning, match='had not converged'):
        _fit(refit_variances=False, variance_tol=1e-8).fit(X, y, groups=G)


def test_floor_warning_has_the_class_and_states_the_threshold(monkeypatch):
    X, y, G = _gauss()
    real = NLL.get_vars
    monkeypatch.setattr(NLL, 'get_vars', lambda self: (lambda v: (v[0], np.array([1e-18], np.float32), v[2], v[3]))(real(self)))
    with pytest.warns(LMMNNWarning, match=r'1e-10 or below \(the lower bound is 1e-18\)'):
        _fit().fit(X, y, groups=G)


def test_solver_failure_warning_has_the_class(monkeypatch):
    X, y, G = _gauss()
    real = cbh.lmm_refit_variances

    def failing(*a, info=None, **k):
        out = real(*a, info=info, **k)
        info.update(refit_success=False, refit_message='ABNORMAL')
        return out
    monkeypatch.setattr('lmmnn.estimator.lmm_refit_variances', failing)
    with pytest.warns(LMMNNWarning, match='ABNORMAL'):
        _fit().fit(X, y, groups=G)


def test_a_clean_fit_raises_no_lmmnn_warning():
    X, y, G = _gauss()
    with warnings.catch_warnings():
        warnings.simplefilter('error', LMMNNWarning)
        _fit().fit(X, y, groups=G)


@pytest.mark.parametrize('crossed, method', [(False, 'closed_form'), (True, 'conjugate_gradient')])
def test_converged_random_effects_for_intercepts(crossed, method):
    X, y, G = _gauss(crossed=crossed)
    m = _fit().fit(X, y, groups=G)
    assert m.converged_['random_effects'] is True
    assert m.converged_['refit'] is True
    assert m.solver_info_['random_effects_method'] == method


def test_converged_random_effects_for_slopes_and_spatial():
    rng = np.random.default_rng(3)
    X, y, G = _gauss()
    t = rng.random(len(y))
    m = _fit(mode='slopes').fit(X, y, groups=G, time=t)
    assert m.converged_ == {'random_effects': True}
    assert m.solver_info_['random_effects_method'].startswith('conjugate_gradient')
    coords = np.round(rng.random((len(y), 2)), 1)
    m = _fit(mode='spatial').fit(X, y, coords=coords)
    assert m.converged_ == {'random_effects': True}
    assert m.solver_info_['random_effects_method'] == 'dense_direct'


def test_glmm_random_effects_status_comes_from_newton():
    X, y, G = _gauss()
    yb = (y > np.median(y)).astype(float)
    m = _fit(mode='glmm').fit(X, yb, groups=G)
    assert set(m.converged_) == {'random_effects', 'refit', 'laplace_loss'}
    assert m.solver_info_['random_effects_method'] == 'newton'
