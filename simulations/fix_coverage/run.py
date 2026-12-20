"""Fixes for the under-coverage of Wald intervals when f is learned (simulations/wald_coverage).

Per dataset (same generators and seeds as wald_coverage), three interval methods:
  wald      : variance_summary() of the LMMNN fit (f treated as known)
  crossfit  : K-fold cross-fitting with folds drawn within groups; out-of-fold f-hat as the
              offset; full-data refit + Wald on that refit (residuals out of sample for f)
  boot      : parametric bootstrap that RETRAINS the network: y* = f-hat(X) + b* + e*,
              b* ~ N(0, s2b-hat), e* ~ N(0, s2e-hat) (refit estimates), B refits from scratch.
              Intervals (basic, bias-corrected normal, percentile) are formed in analyze.py.
Gaussian cells only (the worst ones) and the actigraphy design.

Usage: run.py --cells g_m4_s025_unbal actigraphy --reps 40 --B 40 --workers 4
Results: results/<cell>/<rep>.json (resumable).
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'wald_coverage'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'icc_bootstrap'))


def vc(m):
    s2e = float(m.sigma2_e_); s2b = float(list(m.sigma2_b_.values())[0])
    return [s2e, s2b, s2b / (s2b + s2e)]


def one(args):
    cell, rep, B, K, out_dir = args
    path = os.path.join(out_dir, cell, '%03d.json' % rep)
    if os.path.exists(path):
        return cell, rep, 'skip'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import warnings
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from lmmnn import LMMNN
    from lmmnn.calc_b_hat import lmm_refit_variances
    from lmmnn.inference import lmm_variance_cov, variance_table, icc_table
    import run as wc  # wald_coverage/run.py
    c = wc.cells()[cell]
    rng = np.random.default_rng(10000 + rep)  # same data as wald_coverage
    if c['kind'] == 'acti':
        from simlib import simulate as sim_acti
        X, y, g, f = sim_acti(200, 10, 0.25, 1.0, 'nonlinear', rng)
        truth = [1.0, 0.25, 0.2]; targets = [1.03, 0.252, 0.196]
    else:
        X, y, g, f = wc.simulate(c, rng)
        truth = [1.0, c['s2b'], c['s2b'] / (c['s2b'] + 1.0)]; targets = truth
    q = int(g.max()) + 1
    names = ['residual', 'group0', 'icc:group0']

    def wald(f_off):
        e, b, _ = lmm_refit_variances([g], [q], y, f_off, 1.0, [1.0])
        cov, ok = lmm_variance_cov([g], [q], y - f_off, e, b)
        th = np.r_[e, b]
        rows = variance_table(['residual', 'group0'], th, cov) + icc_table(['group0'], th, cov, None)
        return {r[0]: [float(v) for v in r[1:]] for r in rows}

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LMMNN(random_state=rep).fit(X, y, groups=g)
        s = m.variance_summary()
        res = dict(wald={k: list(map(float, s.loc[k, ['estimate', 'std_error', 'lower', 'upper']])) for k in names})
        theta_hat = vc(m)
        f_hat = m._f(X).astype(np.float64)
        # cross-fitting: folds within groups
        frng = np.random.default_rng(20000 + rep)
        fold = np.empty(len(y), int)
        for lev in range(q):
            idx = np.flatnonzero(g == lev)
            fold[idx] = (frng.permutation(len(idx)) + frng.integers(K)) % K
        f_oof = np.empty(len(y))
        for k in range(K):
            tr = fold != k
            mk = LMMNN(random_state=rep * 10 + k).fit(X[tr], y[tr], groups=g[tr])
            f_oof[~tr] = mk._f(X[~tr])
        res['crossfit'] = wald(f_oof)
        # parametric bootstrap, retraining the network
        s2e, s2b = theta_hat[0], theta_hat[1]
        brng = np.random.default_rng(30000 + rep)
        boot = []
        for bi in range(B):
            ys = f_hat + brng.normal(0, np.sqrt(s2b), q)[g] + brng.normal(0, np.sqrt(s2e), len(y))
            mb = LMMNN(random_state=100000 + rep * 1000 + bi).fit(X, ys, groups=g)
            boot.append(vc(mb))
    rec = dict(cell=cell, rep=rep, truth=truth, targets=targets, names=names, theta_hat=theta_hat,
               boot=boot, K=K, B=B, **res)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(rec, fh)
    return cell, rep, 'ok'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='+', default=['g_m4_s025_unbal', 'actigraphy'])
    ap.add_argument('--reps', type=int, default=40)
    ap.add_argument('--B', type=int, default=40)
    ap.add_argument('--K', type=int, default=5)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    tasks = [(c, r, a.B, a.K, a.out) for r in range(a.reps) for c in a.cells]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, t) for t in tasks]
        for i, fu in enumerate(as_completed(futs)):
            try:
                print(i, *fu.result(), flush=True)
            except Exception as e:
                print('FAILED', repr(e), flush=True)
