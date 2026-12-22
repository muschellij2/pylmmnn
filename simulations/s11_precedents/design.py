"""S11: precedents. numpy only.

S11a replicates Austin & Leckie (2020, J Stat Comput Simul 90:3175) and extends it to a
learned mean. Random-intercept logistic model, K clusters of n subjects,
  linear cells     LP = -0.25 + a_j + x,  x ~ N(0, 1)          (their design exactly)
  nonlinear cells  LP = 0.8 f(X) - 0.3 + a_j,  X ~ U(-1, 1)^10, f from S3 (5 inputs
                   used, 5 noise inputs), so a network has something to learn and to overfit
a_j ~ N(0, tau2); VPC = ICC = tau2 / (tau2 + pi^2 / 3). Their tau2 grid 0.033 / 0.173 /
0.366 / 0.822 is VPC 0.01 / 0.05 / 0.10 / 0.20.

S11b uses S2's cells (S3 design.py: grid_m4_q100, unbal, actigraphy) seed for seed.
S11c uses the actigraphy generator at large n.
"""
import importlib.util
import os

import numpy as np

S3 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 's3_factorial')
# S3's module is also called design: load it under another name
_spec = importlib.util.spec_from_file_location('s3design', os.path.join(S3, 'design.py'))
s3design = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s3design)

LOGISTIC_VARIANCE = np.pi ** 2 / 3
TAU2 = {'v01': 0.033, 'v05': 0.173, 'v10': 0.366, 'v20': 0.822}


def cells_r():
    """Replication: Austin & Leckie's full grid, 3 K x 2 n x 4 VPC = 24 cells, GLMM arm only."""
    out = {}
    for K in (25, 50, 100):
        for n in (10, 20):
            for v in ('v01', 'v05', 'v10', 'v20'):
                out['al_K%d_n%d_%s' % (K, n, v)] = dict(K=K, n=n, tau2=TAU2[v], kind='linear', p=1,
                                                        net=False, cboot=False)
    return out


def cells_a():
    """Learned mean: 5 cells with the network arms (cluster bootstrap in nl_K100_n20_v10).
    The linear cells reuse the replication cells' data seed for seed."""
    out = {}
    for name in ('al_K25_n20_v20', 'al_K100_n20_v05', 'al_K100_n20_v20'):
        out[name] = dict(cells_r()[name], net=True, cboot=False)
    for K in (25, 100):
        out['nl_K%d_n20_v10' % K] = dict(K=K, n=20, tau2=TAU2['v10'], kind='nonlinear', p=10,
                                          net=True, cboot=K == 100)
    return out


NAMES_A = ['group0', 'icc:group0']


def truth_a(c):
    return {'group0': c['tau2'], 'icc:group0': c['tau2'] / (c['tau2'] + LOGISTIC_VARIANCE)}


def simulate_a(c, rng):
    """X (N, p), y (N,), groups (N,), true linear predictor without a_j (N,)."""
    K, n = c['K'], c['n']
    g = np.repeat(np.arange(K), n)
    a = rng.normal(0, np.sqrt(c['tau2']), K)
    if c['kind'] == 'linear':
        X = rng.normal(0, 1, (K * n, 1))
        f = -0.25 + X[:, 0]
    else:
        X = rng.uniform(-1, 1, (K * n, c['p']))
        f = 0.8 * s3design.f_true(X) - 0.3
    y = rng.binomial(1, 1 / (1 + np.exp(-(f + a[g])))).astype(float)
    return X, y, g, f


def simulate_from_a(rng, eta, groups, tau2):
    K = int(groups.max()) + 1
    e = eta + rng.normal(0, np.sqrt(max(tau2, 0.0)), K)[groups]
    return rng.binomial(1, 1 / (1 + np.exp(-e))).astype(float)


CELLS_B = ('grid_m4_q100', 'unbal', 'actigraphy')


# ------------------------------------------------- S11d / S11e / S11g (Gaussian unless stated)
CELLS_D = ('grid_m4_q100', 'actigraphy')   # B = 1000 bootstrap, first 25 datasets
CELLS_E = ('grid_m4_q100', 'actigraphy')   # 10 network seeds, first 50 datasets


def cells_g():
    """Extra retraining-bootstrap cells: S3's crossed and Poisson cells (same data as S3),
    a large network trained without early stopping, and a mean with a step."""
    c3 = s3design.cells()
    out = {'crossed': dict(c3['crossed'], boot=True, B=200),
           'fam_poisson': dict(c3['fam_poisson'], boot=True, B=100),
           'overfit': dict(c3['grid_m4_q100'], boot=True, B=100, net='overfit'),
           'step': dict(c3['grid_m4_q100'], boot=True, B=100, fstep=True)}
    return out


def lmmnn_kwargs_g(c):
    kw = s3design.lmmnn_kwargs(c)
    if c.get('net') == 'overfit':
        kw.update(hidden_units=(256, 128, 64, 32), patience=None, epochs=200, restore_best_weights=False)
    return kw


def simulate_g(c, rng):
    """S3's generator; 'step' adds a jump of 1 at x0 = 0 (centred) to f and y."""
    X, y, groups, f = s3design.simulate(c, rng)
    if c.get('fstep'):
        s = np.where(X[:, 0] > 0, 0.5, -0.5)
        y, f = y + s, f + s
    return X, y, groups, f


# ------------------------------------------------------------------ part h
# Conditional cells, decided before part g's results were examined: run only if the
# retraining bootstrap fixes Poisson s2b coverage in part g (bcnorm with the boundary
# fallback covering >= 0.90 in fam_poisson; cross-fit covers 0.53 and Wald 0.73 there).
PROBIT_VARIANCE = 1.0


def cells_h():
    """Negative binomial (S3's fam_negbin data) and probit (S3's fam_binomial design,
    probit link) cells with the retraining bootstrap."""
    c3 = s3design.cells()
    return {'fam_negbin': dict(c3['fam_negbin'], boot=True, B=100),
            'fam_probit': dict(c3['fam_binomial'], family='binomial_probit', boot=True, B=100)}


def names_h(c):
    if c['family'] == 'binomial_probit':
        return ['group0', 'icc:group0']
    return s3design.names(c)


def truth_h(c):
    if c['family'] == 'binomial_probit':
        return {'group0': c['s2b'], 'icc:group0': c['s2b'] / (c['s2b'] + PROBIT_VARIANCE)}, None
    return s3design.truth(c)


def simulate_h(c, rng):
    """S3's generator; for probit, S3's binomial design (one balanced grouping factor,
    normal b, f = 0.8 f_true - 0.3) with y ~ Bernoulli(Phi(f + b))."""
    if c['family'] != 'binomial_probit':
        return s3design.simulate(c, rng)
    from scipy.special import ndtr
    q, m = c['q'], c['m']
    g = np.repeat(np.arange(q), m)
    n = g.size
    X = rng.uniform(-1, 1, (n, c['p']))
    b = rng.normal(0, np.sqrt(c['s2b']), q)
    f = 0.8 * s3design.f_true(X) - 0.3
    y = rng.binomial(1, ndtr(f + b[g])).astype(float)
    return X, y, g, f


def simulate_from_fit_h(c, rng, f_hat, groups, est):
    if c['family'] != 'binomial_probit':
        return s3design.simulate_from_fit(c, rng, f_hat, groups, est)
    from scipy.special import ndtr
    g = np.asarray(groups)
    eta = f_hat + rng.normal(0, np.sqrt(max(est['group0'], 0.0)), int(g.max()) + 1)[g]
    return rng.binomial(1, ndtr(eta)).astype(float)
