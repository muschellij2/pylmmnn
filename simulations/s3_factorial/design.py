"""S3: inference for variance components and ICCs when f is learned, across settings.

numpy only (imported by both the LMMNN runner and the GPBoost runner).

Design (q groups, m rows per group, f(X) = 1.5 sin(pi x0) + x1^2 + x2 x3 - 0.5 x4,
s2e = 1, Gaussian unless stated). The base cell (m = 4, q = 100, s2b = 0.25,
balanced) reproduces simulations/wald_coverage cell g_m4_s025_bal seed for seed, so
the S2 remedy run is this runner on cells grid_m4_q100, unbal and actigraphy.

  core grid  m in {2, 4, 10, 30} x q in {30, 100, 300}                 12 cells, bootstrap
  one factor at a time from the base (m = 4, q = 100):
    signal   f x 0.5 ('low'), f x 2 ('high'), linear f ('linear')
    inputs   50 inputs, 45 of them noise ('p50')
    network  dropout 0.25; a small network (20, 10)                   bootstrap
    s2b      0 (boundary), 0.1, 1.0
    sizes    unbalanced, 1 + Poisson(m - 1)                           bootstrap
    family   binomial (m = 10, s2b = 1), Poisson, negative binomial (theta = 2)
    crossed  a second factor with 50 levels, s2b = (0.25, 0.25)
    dist     t5 errors; skewed (centred chi-square, 2 df) random effects
             bootstrap + cluster bootstrap (the parametric one assumes normality)
  actigraphy design from simulations/icc_bootstrap/simlib.py           bootstrap
"""
import numpy as np

LOGISTIC_VARIANCE = np.pi ** 2 / 3

BASE = dict(family='gaussian', m=4, q=100, bal='bal', s2b=0.25, s2e=1.0, fsig='base', p=5,
            reg='default', crossed=False, dist='normal', theta=None, boot=False, cboot=False)


def cells():
    out = {}

    def add(name, **kw):
        c = dict(BASE); c.update(kw); out[name] = c
    for m in (2, 4, 10, 30):
        for q in (30, 100, 300):
            add('grid_m%d_q%d' % (m, q), m=m, q=q, boot=True)
    add('sig_low', fsig='low')
    add('sig_high', fsig='high')
    add('sig_linear', fsig='linear')
    add('p50', p=50)
    add('reg_dropout', reg='dropout', boot=True)
    add('reg_small', reg='small', boot=True)
    add('s2b_0', s2b=0.0)
    add('s2b_01', s2b=0.1)
    add('s2b_1', s2b=1.0)
    add('unbal', bal='unbal', boot=True)
    add('fam_binomial', family='binomial', m=10, s2b=1.0)
    add('fam_poisson', family='poisson')
    add('fam_negbin', family='negbin', theta=2.0)
    add('crossed', crossed=True)
    add('dist_t5', dist='t5', boot=True, cboot=True)
    add('dist_skewb', dist='skewb', boot=True, cboot=True)
    add('actigraphy', family='gaussian', kind='acti', boot=True)
    return out


def f_true(X):
    return 1.5 * np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2 + X[:, 2] * X[:, 3] - 0.5 * X[:, 4]


LIN_BETA = np.array([1.0, -0.8, 0.6, 0.5, -0.5])


def lmmnn_kwargs(c):
    """LMMNN constructor arguments for a cell (beyond random_state)."""
    kw = dict(mode='intercepts') if c['family'] == 'gaussian' else dict(mode='glmm', family=c['family'])
    if c['reg'] == 'dropout':
        kw['dropout'] = 0.25
    elif c['reg'] == 'small':
        kw['hidden_units'] = (20, 10)
    return kw


def names(c):
    """Rows of variance_summary() to score, in order."""
    k = 2 if c['crossed'] else 1
    g = ['group%d' % j for j in range(k)]
    if c['family'] == 'gaussian':
        return ['residual'] + g + ['icc:' + x for x in g]
    if c['family'] == 'binomial':
        return g + ['icc:' + x for x in g]
    if c['family'] == 'negbin':
        return g + ['theta']
    return g


def truth(c):
    """Generating values for names(c); for actigraphy also the attainable targets
    (simulations/icc_bootstrap/REVIEW_NOTES.md)."""
    if c.get('kind') == 'acti':
        return dict(residual=1.0, group0=0.25, **{'icc:group0': 0.2}), \
            dict(residual=1.03, group0=0.252, **{'icc:group0': 0.196})
    s2b = [c['s2b']] * (2 if c['crossed'] else 1)
    t = {'group%d' % j: s for j, s in enumerate(s2b)}
    if c['family'] == 'gaussian':
        t['residual'] = c['s2e']
        tot = sum(s2b) + c['s2e']
    elif c['family'] == 'binomial':
        tot = sum(s2b) + LOGISTIC_VARIANCE
    else:
        tot = None
    if tot is not None:
        for j, s in enumerate(s2b):
            t['icc:group%d' % j] = s / tot
    if c['family'] == 'negbin':
        t['theta'] = c['theta']
    return t, None


def simulate(c, rng):
    """Returns X, y, groups ((n,) or (n, 2)), f (true linear predictor without the
    random effects). The draw order of the base cell matches wald_coverage.simulate."""
    if c.get('kind') == 'acti':
        import os, sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        'icc_bootstrap'))
        from simlib import simulate as sim_acti
        return sim_acti(200, 10, 0.25, 1.0, 'nonlinear', rng)
    q, m = c['q'], c['m']
    sizes = np.full(q, m) if c['bal'] == 'bal' else 1 + rng.poisson(m - 1, q)
    g = np.repeat(np.arange(q), sizes)
    n = g.size
    X = rng.uniform(-1, 1, (n, c['p']))
    if c['dist'] == 'skewb':  # centred chi-square(2), variance s2b
        b = (rng.chisquare(2, q) - 2) / 2 * np.sqrt(c['s2b'])
    else:
        b = rng.normal(0, np.sqrt(c['s2b']), q)
    f = f_true(X) if c['fsig'] != 'linear' else X[:, :5] @ LIN_BETA
    f = f * {'base': 1.0, 'low': 0.5, 'high': 2.0, 'linear': 1.0}[c['fsig']]
    eta_b = b[g]
    if c['crossed']:
        q1 = 50
        g1 = rng.integers(q1, size=n)
        b1 = rng.normal(0, np.sqrt(c['s2b']), q1)
        eta_b = eta_b + b1[g1]
        groups = np.column_stack([g, g1])
    else:
        groups = g
    fam = c['family']
    if fam == 'gaussian':
        if c['dist'] == 't5':  # variance 1
            e = rng.standard_t(5, n) * np.sqrt(3 / 5) * np.sqrt(c['s2e'])
        else:
            e = rng.normal(0, np.sqrt(c['s2e']), n)
        y = f + eta_b + e
    elif fam == 'binomial':
        f = 0.8 * f - 0.3
        y = rng.binomial(1, 1 / (1 + np.exp(-(f + eta_b)))).astype(float)
    else:  # log link; mean count about 2
        f = 0.5 * f + 0.3
        mu = np.exp(f + eta_b)
        if fam == 'poisson':
            y = rng.poisson(mu).astype(float)
        else:
            th = c['theta']
            y = rng.poisson(rng.gamma(th, mu / th)).astype(float)
    return X, y, groups, f


def simulate_from_fit(c, rng, f_hat, groups, est):
    """Parametric bootstrap response from the fitted model: y* = f-hat + b* (+ e*), with
    the variance estimates in ``est`` (a dict over names(c) without ICCs)."""
    groups = np.asarray(groups)
    G = groups if groups.ndim == 2 else groups[:, None]
    n = G.shape[0]
    eta = f_hat.copy()
    for j in range(G.shape[1]):
        qj = int(G[:, j].max()) + 1
        eta = eta + rng.normal(0, np.sqrt(max(est['group%d' % j], 0.0)), qj)[G[:, j]]
    fam = c['family']
    if fam == 'gaussian':
        return eta + rng.normal(0, np.sqrt(est['residual']), n)
    if fam == 'binomial':
        return rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    mu = np.exp(eta)
    if fam == 'poisson':
        return rng.poisson(mu).astype(float)
    th = est['theta']
    return rng.poisson(rng.gamma(th, mu / th)).astype(float)
