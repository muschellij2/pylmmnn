"""Inputs for the single-factor logistic GLMM references (one grouping factor).

    python tests/reference/make_single_factor_cases.py
    Rscript tests/reference/glmer_laplace.R tests/reference/single_in.json tests/reference/glmer_single_factor_cases.json
    Rscript tests/reference/glmer_single_linear.R tests/reference/single_linear_in.json tests/reference/glmer_single_linear.json
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def case(cid, q, n_i, s2b, rng, b=None):
    z = np.repeat(np.arange(q), n_i)
    f = rng.normal(-0.5, 1.0, z.size)
    b = rng.normal(0, np.sqrt(s2b), q) if b is None else np.asarray(b)
    y = (rng.random(z.size) < 1 / (1 + np.exp(-(f + b[z])))).astype(int)
    return dict(id=cid, y=y.tolist(), f=np.round(f, 6).tolist(), z=[z.tolist()], sig2bs=[s2b],
                b_true=b.tolist())


rng = np.random.default_rng(20261217)
cases = [case('S1_small', 30, 10, 0.8, rng), case('S1_n40', 100, 40, 1.0, rng),
         case('S1_n3000', 3, 3000, 1.0, rng, b=[-1.0, 0.3, 1.0])]
json.dump(cases, open(os.path.join(HERE, 'single_in.json'), 'w'))

q, n_i = 60, 40
g = np.repeat(np.arange(q), n_i)
X = np.round(rng.normal(size=(q * n_i, 3)), 6)
b = rng.normal(0, 1.0, q)
y = (rng.random(g.size) < 1 / (1 + np.exp(-(-0.3 + X @ [1.0, -0.5, 0.5] + b[g])))).astype(int)
json.dump(dict(X=X.tolist(), y=y.tolist(), g=g.tolist(), b_true=b.tolist()),
          open(os.path.join(HERE, 'single_linear_in.json'), 'w'))
