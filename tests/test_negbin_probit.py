"""Negative binomial (NB2, log link) and probit-binomial GLMMs with crossed random intercepts.

Reference values come from glmmTMB (family nbinom2 / binomial(link = "probit")) evaluated
at fixed parameters with the network output as an offset and no intercept, and from
glmmTMB's maximum-likelihood fits; lme4's values at the same parameters are stored too.
See tests/reference/glmmtmb_negbin_probit.R and make_negbin_probit_cases.py (which
regenerate glmmtmb_negbin_probit_cases.json). The tests do not call R.

Both links are non-canonical, so observed and expected information differ. pylmmnn uses
the observed information (the exact Laplace approximation, as glmmTMB); lme4's PIRLS
uses the expected information, which changes its Laplace value (not the modes).
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from scipy import sparse
from scipy.stats import norm

from lmmnn import LMMNN
from lmmnn.calc_b_hat import (GLMM_FAMILIES, _crossed_design, _glmm_modes, glmm_conditional_modes,
                              glmm_laplace_nll_full, glmm_refit_variances)
from lmmnn.inference import glmm_variance_cov, numeric_hessian
from lmmnn.layers import NLL, THETA_MAX, glmm_laplace_nll

HERE = os.path.dirname(__file__)
CASES = json.load(open(os.path.join(HERE, 'reference', 'glmmtmb_negbin_probit_cases.json')))
IDS = [c['id'] for c in CASES]
POISSON = json.load(open(os.path.join(HERE, 'reference', 'glmer_poisson_cases.json')))


def _unpack(case):
    Zs = [np.array(z) for z in case['z']]
    return np.array(case['y'], float), np.array(case['f'], float), Zs, [int(z.max()) + 1 for z in Zs]


def _col(a, dtype=tf.float32):
    return tf.constant(np.asarray(a).reshape(-1, 1), dtype=dtype)


def _stacked_modes(ref, qs):
    return np.concatenate([[ref['g%d' % (k + 1)][str(level)] for level in range(q)] for k, q in enumerate(qs)])


# ------------------------------------------------------------- family table
@pytest.mark.parametrize('family,disp', [('negbin', 0.7), ('negbin', 15.0), ('binomial_probit', None)])
def test_family_derivatives_match_finite_differences(family, disp):
    fam = GLMM_FAMILIES[family]
    y = np.array([0, 1, 3, 12, 0, 1]) if family == 'negbin' else np.array([0, 1, 0, 1, 1, 0])
    eta = np.array([-2.0, 0.3, 1.1, 2.5, 4.0, -6.0])
    h = 1e-5
    g_fd = (fam['loglik'](y, eta + h, disp) - fam['loglik'](y, eta - h, disp)) / (2 * h)
    np.testing.assert_allclose(fam['grad'](y, eta, disp), g_fd, rtol=1e-6, atol=1e-9)
    W_fd = -(fam['grad'](y, eta + h, disp) - fam['grad'](y, eta - h, disp)) / (2 * h)
    np.testing.assert_allclose(fam['W'](y, eta, disp), W_fd, rtol=1e-6, atol=1e-9)
    assert np.all(fam['W'](y, eta, disp) > 0)


def test_negbin_loglik_is_the_nb2_pmf():
    from scipy.stats import nbinom
    y, eta, theta = np.array([0, 1, 4, 30]), np.array([-1.0, 0.2, 1.5, 3.0]), 2.3
    mu = np.exp(eta)
    np.testing.assert_allclose(GLMM_FAMILIES['negbin']['loglik'](y, eta, theta),
                               nbinom.logpmf(y, theta, theta / (theta + mu)), rtol=1e-12)


def test_tf_and_numpy_family_tables_agree():
    from lmmnn.layers import GLMM_FAMILIES as TF_FAMILIES
    assert set(TF_FAMILIES) == set(GLMM_FAMILIES)
    eta = np.linspace(-5, 5, 11)
    for family in GLMM_FAMILIES:
        y = np.arange(11) % 2 if 'binomial' in family else np.arange(11) * 2.0
        disp = 1.7 if GLMM_FAMILIES[family]['n_disp'] else None
        tdisp = None if disp is None else tf.constant(disp, tf.float64)
        for key in ('loglik', 'grad', 'W'):
            np.testing.assert_allclose(
                TF_FAMILIES[family][key](tf.constant(y, tf.float64), tf.constant(eta), tdisp).numpy(),
                GLMM_FAMILIES[family][key](y.astype(float), eta, disp), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(TF_FAMILIES[family]['mean'](tf.constant(eta)).numpy(),
                                   GLMM_FAMILIES[family]['mean'](eta), rtol=1e-12)


# ------------------------------------------------ against glmmTMB and lme4
@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_full_data_laplace_nll_matches_glmmtmb(case):
    y, f, Zs, qs = _unpack(case)
    nll = glmm_laplace_nll_full(Zs, qs, y, f, case['sig2bs'], family=case['family'], theta=case.get('theta'))
    np.testing.assert_allclose(nll, case['nll_tmb_laplace'], rtol=1e-10)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_minibatch_laplace_nll_matches_glmmtmb(case):
    y, f, Zs, _ = _unpack(case)
    nll = glmm_laplace_nll(tf.constant(y), tf.constant(f), [tf.constant(z, tf.int64) for z in Zs],
                           tf.constant(case['sig2bs'], tf.float64), family=case['family'],
                           out_dtype=tf.float64, disp=case.get('theta'))
    np.testing.assert_allclose(float(nll), case['nll_tmb_laplace'], rtol=1e-9)


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_conditional_modes_match_glmmtmb_and_lme4(case):
    # the mode does not depend on the choice of information matrix
    y, f, Zs, qs = _unpack(case)
    b = glmm_conditional_modes(Zs, qs, y, f, case['sig2bs'], family=case['family'], theta=case.get('theta'))
    np.testing.assert_allclose(b, _stacked_modes(case['b_modes'], qs), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(b, _stacked_modes(case['b_modes_lme4'], qs), rtol=1e-5, atol=1e-6)


def _expected_information_nll(case):
    """Laplace value with lme4's expected information in the log-determinant."""
    y, f, Zs, qs = _unpack(case)
    theta = case.get('theta')
    Z, d = _crossed_design(Zs, qs), np.repeat(case['sig2bs'], qs)
    b = _glmm_modes(Z, y, f, d, family=case['family'], disp=theta)
    eta = f + Z @ b
    if case['family'] == 'negbin':
        mu = np.exp(eta)
        W = theta * mu / (theta + mu)
    else:
        p = norm.cdf(eta)
        W = norm.pdf(eta) ** 2 / (p * (1 - p))
    sD = sparse.diags(np.sqrt(d))
    M = (sparse.identity(Z.shape[1]) + sD @ Z.T @ sparse.diags(W) @ Z @ sD).toarray()
    ll = GLMM_FAMILIES[case['family']]['loglik'](y, eta, theta)
    return -np.sum(ll) + 0.5 * np.sum(b ** 2 / d) + 0.5 * np.linalg.slogdet(M)[1]


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_lme4_difference_is_the_expected_information(case):
    # lme4's Laplace value is reproduced by swapping in the expected information (to
    # lme4's PIRLS tolerance); it differs from the exact Laplace value used here
    np.testing.assert_allclose(_expected_information_nll(case), case['nll_lme4_laplace'], rtol=2e-9)
    assert abs(case['nll_lme4_laplace'] - case['nll_tmb_laplace']) > 1e-3


@pytest.mark.parametrize('case', CASES, ids=IDS)
def test_refit_matches_glmmtmb_mle(case):
    y, f, Zs, qs = _unpack(case)
    info = {}
    out = glmm_refit_variances(Zs, qs, y, f, np.ones(len(Zs)), family=case['family'], info=info)
    assert info['refit_success'], info
    if case['family'] == 'negbin':
        s2, theta, nll = out
        np.testing.assert_allclose(theta, case['tmb_mle_theta'], rtol=5e-4)
    else:
        s2, nll = out
    # our optimum is at least as good as glmmTMB's (nlminb, rel.tol 1e-10)
    assert nll <= case['tmb_mle_nll'] + 1e-7
    np.testing.assert_allclose(nll, case['tmb_mle_nll'], rtol=1e-9)
    np.testing.assert_allclose(s2, np.atleast_1d(case['tmb_mle_sig2bs']), rtol=5e-4)


def test_refit_negbin_status_from_lbfgsb():
    case = CASES[IDS.index('NB2')]  # 3 parameters: L-BFGS-B
    y, f, Zs, qs = _unpack(case)
    info = {}
    glmm_refit_variances(Zs, qs, y, f, [0.1, 2.0], family='negbin', theta_init=10.0, info=info)
    assert info['refit_success'] is True and isinstance(info['refit_message'], str)


def test_probit_glmer_estimates_differ_slightly():
    # documents the size of lme4's expected-information effect on the estimates
    for case in CASES:
        if case['family'] == 'binomial_probit':
            rel = np.abs(np.atleast_1d(case['glmer_mle_sig2bs']) / np.atleast_1d(case['tmb_mle_sig2bs']) - 1)
            assert rel.max() < 0.03


# --------------------------------------------------- gradients (minibatch loss)
@pytest.mark.parametrize('cid', ['NB1_small', 'NB2', 'NB1_lowtheta', 'PR2'])
def test_minibatch_gradients_match_finite_differences(cid):
    case = CASES[IDS.index(cid)]
    y, Zs = tf.constant(case['y'], tf.float64), [tf.constant(z, tf.int64) for z in case['z']]
    s2 = tf.Variable(case['sig2bs'], dtype=tf.float64)
    f = tf.Variable(case['f'], dtype=tf.float64)
    nb = case['family'] == 'negbin'
    lt = tf.Variable(np.log(case['theta']) if nb else 0.0, dtype=tf.float64)

    def nll(f_, s2_, lt_):
        return glmm_laplace_nll(y, f_, Zs, s2_, out_dtype=tf.float64, family=case['family'],
                                disp=tf.exp(lt_) if nb else None)

    with tf.GradientTape() as tape:
        loss = nll(f, s2, lt)
    g_s2, g_f, g_lt = tape.gradient(loss, [s2, f, lt])
    h = 1e-6
    for k in range(len(case['sig2bs'])):
        e = np.zeros(len(case['sig2bs'])); e[k] = h
        fd = (float(nll(f, s2 + e, lt)) - float(nll(f, s2 - e, lt))) / (2 * h)
        np.testing.assert_allclose(g_s2.numpy()[k], fd, rtol=1e-4, atol=1e-7)
    for i in [0, 7, len(case['f']) - 1]:
        e = np.zeros(len(case['f'])); e[i] = h
        fd = (float(nll(f + e, s2, lt)) - float(nll(f - e, s2, lt))) / (2 * h)
        np.testing.assert_allclose(g_f.numpy()[i], fd, rtol=1e-4, atol=1e-7)
    if nb:
        fd = (float(nll(f, s2, lt + h)) - float(nll(f, s2, lt - h))) / (2 * h)
        np.testing.assert_allclose(g_lt.numpy(), fd, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize('cid', ['NB1_lowtheta', 'NB2_big', 'PR1_big'])
def test_minibatch_laplace_mode_converges(cid):
    case = CASES[IDS.index(cid)]
    y, f, Zs, _ = _unpack(case)
    _, step = glmm_laplace_nll(y, f, [z for z in Zs], np.array(case['sig2bs']), family=case['family'],
                               return_step=True, disp=case.get('theta'))
    assert float(step) < 1e-6


# ------------------------------------------------------ theta -> infinity
@pytest.mark.parametrize('case', [POISSON[i] for i in (0, 3)], ids=[POISSON[i]['id'] for i in (0, 3)])
def test_large_theta_recovers_poisson(case):
    y, f, Zs, qs = _unpack(case)
    s2 = case['sig2bs']
    pois = glmm_laplace_nll_full(Zs, qs, y, f, s2, family='poisson')
    np.testing.assert_allclose(glmm_laplace_nll_full(Zs, qs, y, f, s2, family='negbin', theta=1e10),
                               pois, rtol=1e-8)
    np.testing.assert_allclose(glmm_conditional_modes(Zs, qs, y, f, s2, family='negbin', theta=1e10),
                               glmm_conditional_modes(Zs, qs, y, f, s2, family='poisson'), atol=1e-7)
    tf_nb = glmm_laplace_nll(y, f, Zs, np.array(s2), family='negbin', out_dtype=tf.float64, disp=1e8)
    np.testing.assert_allclose(float(tf_nb), case['nll_glmer_laplace'], rtol=1e-6)


def test_negbin_refit_on_poisson_data_goes_to_poisson():
    case = POISSON[3]
    y, f, Zs, qs = _unpack(case)
    s2, theta, nll = glmm_refit_variances(Zs, qs, y, f, np.ones(len(Zs)), family='negbin', theta_init=5.0)
    # no overdispersion: theta large, likelihood and variances close to the Poisson fit
    assert theta > 50
    assert nll <= case['glmer_mle_nll'] + 1e-3
    np.testing.assert_allclose(s2, case['glmer_mle_sig2bs'], rtol=0.05)


# ------------------------------------------------------------ inference
def test_negbin_information_includes_theta():
    case = CASES[IDS.index('NB2')]
    y, f, Zs, qs = _unpack(case)
    s2, theta, _ = glmm_refit_variances(Zs, qs, y, f, np.ones(2), family='negbin')
    cov, ok = glmm_variance_cov(Zs, qs, y, f, s2, family='negbin', theta=theta)
    assert ok and cov.shape == (3, 3)

    def fun(x):
        return glmm_laplace_nll_full(Zs, qs, y, f, np.exp(x[:2]), family='negbin', theta=np.exp(x[2]))
    H = numeric_hessian(fun, np.log(np.r_[s2, theta]), 1e-3)
    np.testing.assert_allclose(cov, np.linalg.inv(H), rtol=1e-3)
    with pytest.raises(ValueError, match='theta'):
        glmm_variance_cov(Zs, qs, y, f, s2, family='negbin')


def test_theta_at_bound_has_no_standard_error():
    case = POISSON[3]
    y, f, Zs, qs = _unpack(case)
    cov, ok = glmm_variance_cov(Zs, qs, y, f, case['glmer_mle_sig2bs'], family='negbin', theta=1e6)
    assert np.all(np.isnan(cov[-1])) and np.all(np.isfinite(cov[:2, :2]))


# ------------------------------------------------------------- NLL layer
def test_layer_negbin_theta_weight_and_config():
    layer = NLL('glmm', None, np.array([0.5, 0.2], np.float32), family='negbin', glmm_method='laplace',
                theta=3.0, name='nll')
    assert [w.name.split(':')[0] for w in layer.weights] == ['sig2bs', 'log_theta']  # Keras 2 adds ':0'
    np.testing.assert_allclose(layer.get_vars()[3], [3.0], rtol=1e-6)
    clone = NLL.from_config(layer.get_config())
    assert clone.family == 'negbin'
    np.testing.assert_allclose(float(clone.theta), 3.0, rtol=1e-6)
    layer.log_theta.assign(np.log(1e9))
    layer.log_theta.assign(layer.log_theta.constraint(layer.log_theta))
    assert float(layer.theta) == pytest.approx(THETA_MAX, rel=1e-5)
    # families without dispersion have no extra weight (saved models are unchanged)
    for family in ('binomial', 'poisson', 'binomial_probit'):
        other = NLL('glmm', None, np.array([0.5], np.float32), family=family)
        assert [w.name.split(':')[0] for w in other.weights] == ['sig2bs'] and other.theta is None
        assert other.get_vars()[3] == []


@pytest.mark.parametrize('cid', ['NB2', 'PR1'])
def test_layer_loss_matches_glmmtmb(cid):
    case = CASES[IDS.index(cid)]
    y, f, Zs, _ = _unpack(case)
    layer = NLL('glmm', None, np.array(case['sig2bs'], np.float32), family=case['family'],
                theta=case.get('theta', 1.0))
    loss = layer.custom_loss_glm(_col(y), _col(f), [_col(z, tf.int64) for z in Zs])
    # float32 weights
    np.testing.assert_allclose(float(tf.reshape(loss, [])), case['nll_tmb_laplace'], rtol=1e-6)


def test_dispersion_is_required():
    y, f, Zs, qs = _unpack(CASES[0])
    with pytest.raises(ValueError, match='dispersion'):
        glmm_laplace_nll(y, f, Zs, np.array([0.5]), family='negbin')
    with pytest.raises(ValueError, match='dispersion'):
        glmm_conditional_modes(Zs, qs, y, f, [0.5], family='negbin')


# ------------------------------------------------------------- estimator
def _fx(X):
    return 0.5 * np.cos(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.3 * X[:, 0] * X[:, 2]


def _crossed(seed, family, n=3000, q1=50, q2=30, theta=2.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 3))
    g = np.column_stack([rng.integers(0, q1, n), rng.integers(0, q2, n)])
    b1, b2 = rng.normal(0, np.sqrt(0.3), q1), rng.normal(0, np.sqrt(0.5), q2)
    eta = _fx(X) + b1[g[:, 0]] + b2[g[:, 1]]
    if family == 'negbin':
        mu = np.exp(0.5 + eta)
        y = rng.negative_binomial(theta, theta / (theta + mu))
    else:
        y = rng.binomial(1, norm.cdf(eta - 0.3))
    return X, y, pd.DataFrame({'a': g[:, 0], 'b': g[:, 1]}), b1, b2


KW = dict(hidden_units=(16, 8), epochs=25, patience=5, random_state=1)


@pytest.fixture(scope='module')
def negbin_fit():
    X, y, G, b1, b2 = _crossed(5, 'negbin')
    tr = np.arange(len(y)) < 2500
    m = LMMNN('glmm', family='negbin', **KW).fit(X[tr], y[tr], groups=G[tr])
    return m, X, y, G, tr, b1, b2


def test_estimator_negbin_crossed(negbin_fit):
    m, X, y, G, tr, b1, b2 = negbin_fit
    assert m.theta_ == pytest.approx(2.0, rel=0.4)
    assert m.theta_minibatch_ is not None and m.theta_minibatch_ > 0
    assert set(m.variance_gap_) == {'a', 'b', 'theta'}
    assert 'theta' in m.variance_history_.columns
    assert m.converged_['refit'] and m.converged_['random_effects']
    assert np.corrcoef(m.random_effects_['b'].to_numpy(), b2)[0, 1] > 0.8
    mu = m.predict(X[~tr], groups=G[~tr])
    assert np.all(mu > 0) and np.all(np.isfinite(mu))
    eta = np.log(m.predict(X[tr], include_random_effects=False))
    s2, theta, _ = glmm_refit_variances([G['a'].to_numpy()[tr], G['b'].to_numpy()[tr]],
                                        [len(c) for c in m.categories_], y[tr], eta,
                                        [m.sigma2_b_minibatch_['a'], m.sigma2_b_minibatch_['b']],
                                        family='negbin', theta_init=m.theta_minibatch_)
    np.testing.assert_allclose([m.sigma2_b_['a'], m.sigma2_b_['b']], s2, rtol=2e-3)
    np.testing.assert_allclose(m.theta_, theta, rtol=2e-3)


def test_estimator_negbin_variance_summary(negbin_fit):
    m = negbin_fit[0]
    vs = m.variance_summary()
    assert list(vs.index) == ['a', 'b', 'theta']  # no ICC for negbin
    assert vs.loc['theta', 'estimate'] == pytest.approx(m.theta_)
    assert np.all(np.isfinite(vs['std_error']))
    assert np.all((vs['lower'] < vs['estimate']) & (vs['estimate'] < vs['upper']))


def test_estimator_probit_crossed():
    X, y, G, b1, b2 = _crossed(6, 'binomial_probit')
    m = LMMNN('glmm', family='binomial_probit', **KW).fit(X, y, groups=G)
    assert m.theta_ is None
    p = m.predict(X, groups=G)
    assert np.all((p > 0) & (p < 1))
    vs = m.variance_summary()
    assert list(vs.index) == ['a', 'b', 'icc:a', 'icc:b']
    s2 = np.array([m.sigma2_b_['a'], m.sigma2_b_['b']])
    np.testing.assert_allclose(vs.loc[['icc:a', 'icc:b'], 'estimate'], s2 / (s2.sum() + 1.0))
    assert np.corrcoef(m.random_effects_['b'].to_numpy(), b2)[0, 1] > 0.7


def test_estimator_validates_responses():
    X = np.zeros((10, 2))
    g = np.arange(10) % 2
    with pytest.raises(ValueError, match="'negbin' needs non-negative integer counts"):
        LMMNN('glmm', family='negbin').fit(X, np.r_[np.ones(9), 1.5], groups=g)
    with pytest.raises(ValueError, match="'negbin' needs non-negative integer counts"):
        LMMNN('glmm', family='negbin').fit(X, np.r_[np.ones(9), -1], groups=g)
    with pytest.raises(ValueError, match="'binomial_probit' needs a 0/1 response"):
        LMMNN('glmm', family='binomial_probit').fit(X, np.r_[np.ones(9), 2], groups=g)
    with pytest.raises(ValueError, match="cannot be named 'theta'"):
        LMMNN('glmm', family='negbin').fit(X, np.ones(10), groups=pd.DataFrame({'theta': g}))
