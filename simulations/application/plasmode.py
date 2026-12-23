"""Plasmode cell for the NHANES application: simulate from the fitted application model at
the real inputs and grouping of a fixed subsample, refit, and score the intervals.

  python plasmode.py --data person_day.csv --truth plasmode_truth.npz --out DIR --rep R
  (or --rep from SLURM_ARRAY_TASK_ID)

Design (fixed for every dataset): 2,000 participants drawn once (seed 12345) with all their
valid days. Truth: f = the seed-0 full-data LMMNN's f_hat on those rows, s2b and s2e of that
fit (plasmode_truth.npz from fit.py). Dataset rep: y = f + b[SEQN] + e with
b ~ N(0, s2b), e ~ N(0, s2e) from default_rng(900000 + rep). Each dataset is refit with
LMMNN (random_state = rep): Wald rows, bootstrap_variances(B = 100) and
residual_variance_crossfit(K = 5, B = 30). Writes DIR/<rep>.json; an existing file is skipped.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(os.path.join(HERE, '..', '..'))]
import design  # noqa: E402
from fit import _table  # noqa: E402

N_PEOPLE, SUB_SEED = 2000, 12345


def plasmode_data(data, truth):
    d = design.subsample(design.load(data), N_PEOPLE, SUB_SEED)
    t = np.load(truth)
    f = pd.Series(t['f_hat'], index=pd.MultiIndex.from_arrays([t['SEQN'], t['PAXDAYM']]))
    fx = f.reindex(pd.MultiIndex.from_arrays([d['SEQN'].to_numpy(str), d['PAXDAYM'].to_numpy()])).to_numpy()
    if np.isnan(fx).any():
        raise ValueError('truth file does not cover the subsample')
    return d, fx, float(t['s2b']), float(t['s2e'])


def one(a, rep):
    path = os.path.join(a.out, '%03d.json' % rep)
    if os.path.exists(path):
        return 'skip'
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from lmmnn import LMMNN
    d, f, s2b, s2e = plasmode_data(a.data, a.truth)
    X, _ = design.inputs(d)
    g = d['SEQN'].to_numpy()
    codes = pd.factorize(g)[0]
    rng = np.random.default_rng(900000 + rep)
    b = rng.normal(0, np.sqrt(s2b), codes.max() + 1)
    y = f + b[codes] + rng.normal(0, np.sqrt(s2e), len(f))
    rec = dict(rep=rep, n_people=N_PEOPLE, n_rows=len(d), B=a.B,
               truth=dict(residual=s2e, group0=s2b, **{'icc:group0': s2b / (s2b + s2e)}), seconds={})
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LMMNN(mode='intercepts', random_state=rep).fit(X, y, groups=g)
        rec['wald'] = _table(m.variance_summary())
        rec['best_epoch'] = int(m.best_epoch_)
        rec['seconds']['fit'] = round(time.time() - t0, 1)
        t = time.time()
        rec['bootstrap'] = _table(m.bootstrap_variances(X, y, g, B=a.B, random_state=10 ** 6 + rep))
        rec['bootstrap_failed'] = int(m.bootstrap_info_['n_failed'])
        rec['seconds']['bootstrap'] = round(time.time() - t)
        t = time.time()
        cf = m.residual_variance_crossfit(X, y, g, K=5, B=a.Bk, random_state=2 * 10 ** 6 + rep)
        rec['crossfit'] = {k: float(v) for k, v in cf.items()}
        rec['crossfit_failed'] = int(m.crossfit_info_['n_failed'])
        rec['seconds']['crossfit'] = round(time.time() - t)
    os.makedirs(a.out, exist_ok=True)
    tmp = path + '.tmp'
    json.dump(rec, open(tmp, 'w'), indent=1)
    os.replace(tmp, path)
    return 'ok %.0fs' % (time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--truth', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rep', type=int, default=None)
    ap.add_argument('--B', type=int, default=100)
    ap.add_argument('--Bk', type=int, default=30)
    a = ap.parse_args()
    rep = a.rep if a.rep is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    print(rep, one(a, rep), flush=True)


if __name__ == '__main__':
    main()
