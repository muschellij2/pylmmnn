"""Package check: coverage of LMMNN.bootstrap_variances() itself, on S2's datasets.

S2 and S3 run the retraining bootstrap through run_lmmnn.py's own loop. This runs the
shipped method instead (pylmmnn >= 00e1c25), on the same datasets (data seed 10000 + rep,
network seed rep), so the coverage reported for the package is the package's:

  wald     variance_summary() of the fit
  pkgboot  bootstrap_variances(kind='parametric', B, random_state=30000 + rep): its draws
           are stored, and analyze.py forms the basic / bias-corrected normal / percentile
           intervals from them exactly as for S2's 'boot'. The package's own intervals are
           stored too (pkg_intervals) so the two can be compared.
  pkgboot_warm  with --warm, the same bootstrap with warm_start=True (refits start from the
           fitted weights; needs pylmmnn after PR #26), to measure what the 2x speed costs
           in coverage.

Its resampling seeds differ from run_lmmnn.py's (SeedSequence(random_state).spawn(B)), so
it is not the same bootstrap draw for draw: coverage should agree within Monte Carlo error.

Usage:  package_check.py --cells grid_m4_q100 --reps 40 --B 200 [--nshards N --shard i]
Results: results_pkgcheck/<cell>/<rep>.json; summary: analyze.py results_pkgcheck
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design  # noqa: E402

WALD_COLS = ['estimate', 'std_error', 'lower', 'upper']


def one(cell, rep, B, out_dir, warm=False):
    path = os.path.join(out_dir, cell, '%03d.json' % rep)
    if os.path.exists(path):
        return 'skip'
    import warnings
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    import lmmnn
    from lmmnn import LMMNN
    if not hasattr(LMMNN, 'bootstrap_variances'):
        raise SystemExit('lmmnn at %s has no bootstrap_variances (needs main 00e1c25 or later)'
                         % lmmnn.__file__)
    c = design.cells()[cell]
    nm = design.names(c)
    tr, tg = design.truth(c)
    X, y, groups, f = design.simulate(c, np.random.default_rng(10000 + rep))
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LMMNN(random_state=rep, **design.lmmnn_kwargs(c)).fit(X, y, groups=groups)
        s = m.variance_summary()
        iv = m.bootstrap_variances(X, y, groups, B=B, kind='parametric', random_state=30000 + rep)
        draws = m.bootstrap_draws_
        info = dict(m.bootstrap_info_)
        t_cold = time.time() - t0
        warm_draws = warm_info = None
        if warm:
            m.bootstrap_variances(X, y, groups, B=B, kind='parametric', random_state=30000 + rep,
                                  warm_start=True)
            warm_draws = m.bootstrap_draws_
            warm_info = dict(m.bootstrap_info_)
    rec = dict(cell=cell, rep=rep, names=nm, truth=tr, targets=tg, n=int(len(y)), B=B,
               lmmnn_file=lmmnn.__file__,
               wald={k: list(map(float, s.loc[k, WALD_COLS])) for k in nm},
               theta_hat=[float(s.loc[k, 'estimate']) for k in nm],
               pkgboot=[None if row.isna().all() else [float(row[k]) for k in nm]
                        for _, row in draws.iterrows()],
               pkg_intervals={k: {col: (None if not np.isfinite(v) else float(v))
                                  for col, v in iv.loc[k].items()} for k in nm},
               bootstrap_info={k: (v if not isinstance(v, np.generic) else v.item())
                               for k, v in info.items()})
    if warm_draws is not None:
        rec['pkgboot_warm'] = [None if row.isna().all() else [float(row[k]) for k in nm]
                               for _, row in warm_draws.iterrows()]
        rec['seconds_warm'] = time.time() - t0 - t_cold
        rec['bootstrap_info_warm'] = {k: (v if not isinstance(v, np.generic) else v.item())
                                      for k, v in warm_info.items()}
    rec['seconds'] = time.time() - t0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as fh:
        json.dump(rec, fh)
    os.replace(path + '.tmp', path)
    return 'ok %.0fs' % rec['seconds']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='+', default=['grid_m4_q100'])
    ap.add_argument('--rep-start', type=int, default=0)
    ap.add_argument('--reps', type=int, default=40)
    ap.add_argument('--B', type=int, default=200)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--warm', action='store_true', help='also run warm_start=True')
    ap.add_argument('--out', default=os.path.join(HERE, 'results_pkgcheck'))
    a = ap.parse_args()
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    tasks = [(c, r) for r in range(a.rep_start, a.reps) for c in a.cells][a.shard::a.nshards]
    for c, r in tasks:
        try:
            print(c, r, one(c, r, a.B, a.out, a.warm), flush=True)
        except Exception as e:  # noqa: BLE001
            print('FAILED', c, r, repr(e), flush=True)


if __name__ == '__main__':
    main()
