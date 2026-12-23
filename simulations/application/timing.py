"""Timing pilot for the NHANES application: seconds per LMMNN fit (one core) on the full
person-day table and on plasmode-sized subsamples, plus the variance estimates, to size the
bootstrap and the plasmode array.

  python timing.py --data person_day.csv --out timing.json [--sizes 2000 full] [--seeds 0 1]
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.abspath(os.path.join(HERE, '..', '..'))]  # design, lmmnn
import design  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sizes', nargs='+', default=['2000', 'full'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    a = ap.parse_args()
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from lmmnn import LMMNN
    d0 = design.load(a.data)
    out = []
    for size in a.sizes:
        d = d0 if size == 'full' else design.subsample(d0, int(size), 12345)
        X, _ = design.inputs(d)
        y = design.outcome(d)
        for seed in a.seeds:
            t = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m = LMMNN(mode='intercepts', random_state=seed).fit(X, y, groups=d['SEQN'].to_numpy())
            s = m.variance_summary()['estimate']
            rec = dict(size=size, n_people=int(d['SEQN'].nunique()), n_rows=len(d), seed=seed,
                       seconds=round(time.time() - t, 1), best_epoch=int(m.best_epoch_),
                       estimates={k: float(v) for k, v in s.items()})
            print(json.dumps(rec), flush=True)
            out.append(rec)
    json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
