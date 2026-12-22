"""S10: fast double bootstrap (calibrated intervals) on S2's cells.

The S2 parametric bootstrap gets the spread of the variance estimates right but not
their bias (with 4 rows per group it overstates the s2e bias, -0.16 against -0.08 on the
log scale), so no single interval covers s2e everywhere. A double bootstrap estimates
how well the bootstrap reproduces the bias, and calibrates the interval for it.

Per dataset (same data, network and outer-bootstrap seeds as S2's run_lmmnn.py, so the
outer draws reproduce S2's `boot` draws):
  fit       LMMNN on (X, y)                                  -> theta_hat, f_hat
  outer b   y*_b from (f_hat, theta_hat); refit             -> theta*_b, f*_b
  inner b   y**_b from (f*_b, theta*_b); refit (one per b)  -> theta**_b
That is 2B + 1 network fits: the fast double bootstrap (Davidson & MacKinnon 2007;
Chang & Hall 2015), which uses one second-level draw per first-level draw in place of a
full inner bootstrap. analyze.py forms the calibrated intervals.

Local:  run.py --cells grid_m4_q100 --reps 1 --B 3
SLURM:  run.py --reps 100 --B 200 --nshards 300   (shard = $SLURM_ARRAY_TASK_ID)
Results: <out>/<cell>/<rep>.json, resumable.
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.join(HERE, '..', 's3_factorial')
sys.path.insert(0, S3)
import design  # noqa: E402

CELLS = ['grid_m4_q100', 'unbal', 'actigraphy']


def one(cell, rep, B, out_dir):
    path = os.path.join(out_dir, cell, '%03d.json' % rep)
    if os.path.exists(path):
        return 'skip'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import warnings
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from lmmnn import LMMNN
    c = design.cells()[cell]
    nm = design.names(c)
    vnames = [k for k in nm if not k.startswith('icc')]
    tr, tg = design.truth(c)
    rng = np.random.default_rng(10000 + rep)           # S2 data seed
    X, y, groups, _ = design.simulate(c, rng)
    kw = design.lmmnn_kwargs(c)
    t0 = time.time()

    def fit(ya, seed):
        return LMMNN(random_state=seed, **kw).fit(X, ya, groups=groups)

    def est_of(m):
        s = m.variance_summary()
        return [float(s.loc[k, 'estimate']) for k in nm]

    rec = dict(cell=cell, rep=rep, names=nm, truth=tr, targets=tg, n=int(len(y)), B=B)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = fit(y, rep)                                 # S2 network seed
        rec['theta_hat'] = est_of(m)
        f_hat = m._f(X).astype(np.float64)
        est = dict(zip(nm, rec['theta_hat']))
        brng = np.random.default_rng(30000 + rep)       # S2 outer-bootstrap seed
        irng = np.random.default_rng(90000 + rep)       # inner draws (new)
        boot, boot2 = [], []
        for bi in range(B):
            ys = design.simulate_from_fit(c, brng, f_hat, groups, est)
            try:
                mb = fit(ys, 100000 + rep * 1000 + bi)  # S2 outer network seed
                tb = est_of(mb)
            except Exception:  # noqa: BLE001
                boot.append(None); boot2.append(None)
                continue
            boot.append(tb)
            eb = dict(zip(nm, tb))
            if not all(np.isfinite(eb[k]) and eb[k] > 0 for k in vnames):
                boot2.append(None)
                continue
            yss = design.simulate_from_fit(c, irng, mb._f(X).astype(np.float64), groups, eb)
            try:
                boot2.append(est_of(fit(yss, 900000 + rep * 1000 + bi)))
            except Exception:  # noqa: BLE001
                boot2.append(None)
        rec['boot'], rec['boot2'] = boot, boot2
    rec['seconds'] = time.time() - t0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(rec, fh)
    os.replace(tmp, path)
    return 'ok %.0fs' % rec['seconds']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='+', default=CELLS)
    ap.add_argument('--rep-start', type=int, default=0)
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--B', type=int, default=200)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    tasks = [(c, r) for r in range(a.rep_start, a.reps) for c in a.cells]
    for c, r in tasks[a.shard::a.nshards]:
        try:
            print(c, r, one(c, r, a.B, a.out), flush=True)
        except Exception as e:  # noqa: BLE001
            print('FAILED', c, r, repr(e), flush=True)


if __name__ == '__main__':
    main()
