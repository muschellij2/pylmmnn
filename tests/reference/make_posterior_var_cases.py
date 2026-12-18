"""Inputs for posterior_var.R (written to the path given, default ./posterior_var_in.json):
    python tests/reference/make_posterior_var_cases.py in.json
    Rscript tests/reference/posterior_var.R in.json tests/reference/posterior_var_cases.json
"""
import sys
import json, numpy as np
rng = np.random.default_rng(42)
cases = []
def add(id, family, qs, n, sds):
    z = [rng.integers(0, q, n) for q in qs]
    for k, q in enumerate(qs):  # every level present
        z[k][:q] = np.arange(q)
    f = rng.normal(0, 0.5, n) + (0.3 if family == 'poisson' else 0)
    eta = f + sum(rng.normal(0, s, q)[zk] for s, q, zk in zip(sds, qs, z))
    if family == 'gaussian':
        y = eta + rng.normal(0, 1, n)
    elif family == 'binomial':
        y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    else:
        y = rng.poisson(np.exp(eta)).astype(float)
    cases.append(dict(id=id, family=family, y=np.round(y, 6).tolist(), f=np.round(f, 6).tolist(),
                      z=[zk.tolist() for zk in z]))
add('gaussian_one', 'gaussian', [12], 150, [0.8])
add('gaussian_crossed', 'gaussian', [8, 5], 160, [0.7, 0.9])
add('binomial_one', 'binomial', [15], 300, [1.0])
add('binomial_crossed', 'binomial', [10, 6], 400, [0.8, 1.0])
add('poisson_crossed', 'poisson', [9, 5], 250, [0.6, 0.5])
json.dump(cases, open(sys.argv[1] if len(sys.argv) > 1 else 'posterior_var_in.json', 'w'))
