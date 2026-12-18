"""Inputs for the negbin / probit reference fixtures (y, offset f, crossed z, sig2bs, theta).

    python tests/reference/make_negbin_probit_cases.py cases_in.json
    R_LIBS=<lib with glmmTMB> Rscript tests/reference/glmmtmb_negbin_probit.R cases_in.json \
        tests/reference/glmmtmb_negbin_probit_cases.json

The fixture in the repository was made with glmmTMB 1.1.14 (TMB 1.9.22), lme4 1.1.36, R 4.4.0.
"""
import json, sys
import numpy as np

def case(id_, family, n, qs, s2, seed, theta=None, fscale=0.5, f0=0.0):
    rng = np.random.default_rng(seed)
    z = [rng.integers(0, q, n) for q in qs]
    for k, q in enumerate(qs):  # every level present
        z[k][:q] = np.arange(q)
    f = f0 + fscale * rng.normal(size=n)
    eta = f + sum(rng.normal(0, np.sqrt(v), q)[zk] for v, q, zk in zip(s2, qs, z))
    if family == 'negbin':
        mu = np.exp(eta)
        y = rng.negative_binomial(theta, theta / (theta + mu))
    else:
        from scipy.stats import norm
        y = rng.binomial(1, norm.cdf(eta))
    # evaluate at parameters near (not at) the truth
    out = dict(id=id_, family=family, y=y.astype(int).tolist(), f=np.round(f, 6).tolist(),
               z=[zk.tolist() for zk in z], sig2bs=[float(v) * 1.2 for v in s2])
    if theta is not None:
        out['theta'] = float(theta) * 0.8
    return out

cases = [
    case('NB1_small', 'negbin', 120, [8], [0.5], 1, theta=2.0),
    case('NB1_big', 'negbin', 800, [40], [0.3], 2, theta=1.0, f0=0.5),
    case('NB1_lowtheta', 'negbin', 300, [15], [0.4], 3, theta=0.5),
    case('NB1_hightheta', 'negbin', 300, [15], [0.4], 4, theta=20.0, f0=1.0),
    case('NB2', 'negbin', 400, [15, 8], [0.4, 0.2], 5, theta=2.0),
    case('NB2_big', 'negbin', 1000, [40, 25], [0.3, 0.6], 6, theta=3.0, f0=0.3),
    case('NB3', 'negbin', 500, [12, 10, 6], [0.3, 0.2, 0.5], 7, theta=1.5),
    case('PR1', 'binomial_probit', 300, [15], [0.5], 11),
    case('PR1_big', 'binomial_probit', 1000, [50], [0.8], 12, fscale=1.0),
    case('PR2', 'binomial_probit', 500, [20, 10], [0.4, 0.3], 13),
    case('PR2_big', 'binomial_probit', 1200, [40, 30], [0.6, 0.2], 14, fscale=0.8),
]
json.dump(cases, open(sys.argv[1], 'w'))
