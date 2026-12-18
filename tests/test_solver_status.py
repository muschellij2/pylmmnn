"""Solver status is recorded (converged_, solver_info_) and failures warn."""
import numpy as np
import pytest
from scipy import sparse

import lmmnn.calc_b_hat as cbh
from lmmnn import LMMNN


def _gauss(seed=0, q=15, m=8, crossed=False):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(q), m)
    G = np.c_[g, rng.integers(0, 6, g.size)] if crossed else g
    X = rng.normal(size=(g.size, 2))
    y = X[:, 0] + rng.normal(0, 0.7, q)[g] + rng.normal(size=g.size)
    if crossed:
        y += rng.normal(0, 0.5, 6)[G[:, 1]]
    return X, y, G


def test_refit_and_modes_report_status():
    rng = np.random.default_rng(1)
    z = np.repeat(np.arange(10), 12)
    f = rng.normal(size=120)
    y = (rng.random(120) < 1 / (1 + np.exp(-(f + rng.normal(0, 1, 10)[z])))).astype(float)
    info = {}
    cbh.glmm_refit_variances([z], [10], y, f, [1.0], info=info)
    assert info['refit_success'] is True
    info = {}
    cbh.lmm_refit_variances([z], [10], y, f, 1.0, [1.0], info=info)
    assert info['refit_success'] is True
    info = {}
    cbh.glmm_conditional_modes([z], [10], y, f, [1.0], info=info)
    assert info['modes_converged'] is True and info['modes_iterations'] < 100
    info = {}
    cbh.glmm_conditional_modes([z], [10], y, f, [1.0], max_iter=1, info=info)
    assert info['modes_converged'] is False


def test_cg_failure_falls_back_to_direct_solve(monkeypatch):
    A = sparse.random(30, 30, density=0.2, random_state=0)
    V = (A @ A.T + sparse.eye(30)).tocsr()
    r = np.arange(30.0)
    monkeypatch.setattr(cbh.sparse.linalg, 'cg', lambda V, r: (np.zeros_like(r), 7))
    info = {}
    x = cbh._cg_solve(V, r, info)
    assert info == {'blup_cg_info': 7, 'blup_direct_fallback': True}
    np.testing.assert_allclose(V @ x, r, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('crossed', [False, True])
def test_estimator_converged_attribute(crossed):
    X, y, G = _gauss(crossed=crossed)
    m = LMMNN(hidden_units=(4,), epochs=3, patience=None, validation_split=0, random_state=0).fit(X, y, groups=G)
    assert m.converged_['refit'] is True
    if crossed:  # crossed BLUP uses conjugate gradients
        assert m.converged_['random_effects'] is True and m.solver_info_['blup_cg_info'] == 0


def test_estimator_warns_on_failed_refit(monkeypatch):
    X, y, G = _gauss()
    real = cbh.lmm_refit_variances

    def failing(*a, info=None, **k):
        out = real(*a, info=info, **k)
        info.update(refit_success=False, refit_message='ABNORMAL')
        return out
    monkeypatch.setattr('lmmnn.estimator.lmm_refit_variances', failing)
    with pytest.warns(RuntimeWarning, match='ABNORMAL'):
        m = LMMNN(hidden_units=(4,), epochs=2, patience=None, validation_split=0, random_state=0).fit(X, y, groups=G)
    assert m.converged_['refit'] is False


class _Res:
    def __init__(self, x, fun, success, message, jac):
        self.x, self.fun, self.success, self.message = np.asarray(x, float), fun, success, message
        self.jac = np.asarray(jac, float)


def _fake_minimize(results):
    it = iter(results)
    return lambda *a, **k: next(it)


def _refit_with(monkeypatch, results):
    import scipy.optimize
    monkeypatch.setattr(scipy.optimize, 'minimize', _fake_minimize(results))
    info = {}
    cbh.lmm_refit_variances([np.arange(20) % 4], [4], np.zeros(20), np.zeros(20), 1.0, [1.0], info=info)
    return info


def test_refit_status_comes_from_the_kept_result(monkeypatch):
    # failed first run kept (lower NLL); successful restart discarded (higher NLL)
    info = _refit_with(monkeypatch, [_Res([0., 0.], 1000.0, False, 'ABNORMAL', [0.5, 0.5]),
                                     _Res([0.1, 0.1], 1001.0, True, 'ok', [0., 0.])])
    assert info['refit_success'] is False
    assert 'ABNORMAL' in info['refit_message']


def test_refit_gradient_tolerance_ignores_nll_scale(monkeypatch):
    # projected gradient 0.005 is not stationary, however large the NLL
    info = _refit_with(monkeypatch, [_Res([0., 0.], 1000.0, False, 'ABNORMAL', [0.005, 0.]),
                                     _Res([0., 0.], 1000.0, False, 'ABNORMAL', [0.005, 0.])])
    assert info['refit_success'] is False


def test_refit_accepts_a_stationary_abnormal_stop(monkeypatch):
    info = _refit_with(monkeypatch, [_Res([0., 0.], 1000.0, False, 'ABNORMAL', [1e-6, 0.]),
                                     _Res([0., 0.], 1000.0, False, 'ABNORMAL', [1e-6, 0.])])
    assert info['refit_success'] is True
