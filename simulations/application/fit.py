"""Main fits for the NHANES application (prespecification: the paper's notes/application_prespec.md).

  python fit.py --data person_day.csv --out DIR [--n_jobs 4] [--B 200]

On the full person-day table, outcome log TAC centred, one random intercept per SEQN:
  seeds 0-4: LMMNN fit and Wald rows of variance_summary() (seed spread);
  seed 0:    bootstrap_variances(B) and residual_variance_crossfit(K = 5, B = 30);
  sensitivity: inputs plus that day's inclusion-rule wear minutes, seed 0, Wald and
             bootstrap_variances(B / 2).
Writes DIR/fit.json and DIR/plasmode_truth.npz (f_hat on every row, s2b, s2e, SEQN, PAXDAYM
from the seed-0 primary fit), the generating model for plasmode.py.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(os.path.join(HERE, '..', '..'))]
import design  # noqa: E402


def _table(df):
    return {k: {c: (None if v != v else float(v)) for c, v in row.items()
                if isinstance(v, (int, float, np.floating, np.integer))}
            for k, row in df.iterrows()}


def fit_one(X, y, g, seed):
    from lmmnn import LMMNN
    t = time.time()
    m = LMMNN(mode='intercepts', random_state=seed).fit(X, y, groups=g)
    return m, dict(seed=seed, seconds=round(time.time() - t, 1), best_epoch=int(m.best_epoch_),
                   wald=_table(m.variance_summary()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_jobs', type=int, default=4)
    ap.add_argument('--B', type=int, default=200)
    ap.add_argument('--seeds', type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    warnings.simplefilter('ignore')
    d = design.load(a.data)
    X, cols = design.inputs(d)
    y = design.outcome(d)
    g = d['SEQN'].to_numpy()
    res = dict(n_people=int(d.SEQN.nunique()), n_rows=len(d), inputs=cols, y_mean=float(d.log_tac.mean()),
               y_var=float(d.log_tac.var()), seeds=[])
    for s in range(a.seeds):
        m, rec = fit_one(X, y, g, s)
        res['seeds'].append(rec)
        print('seed', s, rec['seconds'], {k: round(v['estimate'], 4) for k, v in rec['wald'].items()}, flush=True)
        if s == 0:
            m0 = m
    np.savez(os.path.join(a.out, 'plasmode_truth.npz'), f_hat=m0._f(X).astype(np.float64),
             s2b=m0.sigma2_b_[m0.group_names_[0]], s2e=m0.sigma2_e_, SEQN=g.astype(str),
             PAXDAYM=d['PAXDAYM'].to_numpy())
    t = time.time()
    res['bootstrap'] = _table(m0.bootstrap_variances(X, y, g, B=a.B, random_state=1, n_jobs=a.n_jobs))
    res['bootstrap_info'] = {k: v for k, v in m0.bootstrap_info_.items() if k != 'random_state'}
    res['bootstrap_seconds'] = round(time.time() - t)
    print('bootstrap', res['bootstrap_seconds'], flush=True)
    t = time.time()
    cf = m0.residual_variance_crossfit(X, y, g, K=5, B=30, random_state=2, n_jobs=a.n_jobs)
    res['crossfit'] = {k: float(v) for k, v in cf.items()}
    res['crossfit_seconds'] = round(time.time() - t)
    print('crossfit', res['crossfit_seconds'], res['crossfit'], flush=True)
    Xw, _ = design.inputs(d, wear=True)
    mw, rec = fit_one(Xw, y, g, 0)
    rec['bootstrap'] = _table(mw.bootstrap_variances(Xw, y, g, B=a.B // 2, random_state=3, n_jobs=a.n_jobs))
    res['sensitivity_wear'] = rec
    json.dump(res, open(os.path.join(a.out, 'fit.json'), 'w'), indent=1)
    print('done', flush=True)


if __name__ == '__main__':
    main()
