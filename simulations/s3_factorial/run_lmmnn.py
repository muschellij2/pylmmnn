"""S2 / S3 runner for the LMMNN-based interval methods (see design.py for the cells).

Per dataset:
  wald      variance_summary() of the LMMNN fit (f treated as known)
  oracle    the true f as offset: full-data refit + Wald (the f-known reference)
  split     sample splitting: f learned on a random half of the groups (factor 0),
            refit + Wald on the other half with f-hat as offset (valid, inefficient)
  crossfit  K-fold cross-fitting, folds within groups; out-of-fold f-hat as offset
  boot      (cells with boot) parametric bootstrap that retrains the network: B refits
            on y* = f-hat + b* + e* from the refit estimates
  cboot     (cells with cboot) cluster bootstrap that retrains the network: groups
            resampled with replacement (factor 0), B refits
Bootstrap intervals are formed in analyze.py. Seeds depend only on (cell, rep), and the
data, cross-fit and bootstrap seeds match simulations/fix_coverage for the cells that
reproduce its designs.

Local:  run_lmmnn.py --cells grid_m4_q100 --reps 2 --B 3 --workers 2
SLURM:  run_lmmnn.py --cells ... --rep-start 0 --reps 200 --nshards 600 --workers 1
        (shard = $SLURM_ARRAY_TASK_ID; task list is (rep, cell) interleaved)
Results: <out>/<cell>/<rep>.json, resumable.
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design  # noqa: E402

WALD_COLS = ['estimate', 'std_error', 'lower', 'upper']


def offset_wald(c, groups, y, f_off, theta_init=None):
    """Full-data refit with f_off as offset, then Wald rows {name: [est, se, lo, hi]}."""
    from lmmnn.calc_b_hat import lmm_refit_variances, glmm_refit_variances
    from lmmnn.inference import lmm_variance_cov, glmm_variance_cov, variance_table, icc_table
    G = np.asarray(groups)
    G = G if G.ndim == 2 else G[:, None]
    Z = [G[:, j] for j in range(G.shape[1])]
    qs = [int(G[:, j].max()) + 1 for j in range(G.shape[1])]
    gn = ['group%d' % j for j in range(G.shape[1])]
    fam = c['family']
    if fam == 'gaussian':
        e, b, _ = lmm_refit_variances(Z, qs, y, f_off, 1.0, [1.0] * len(qs))
        cov, ok = lmm_variance_cov(Z, qs, y - f_off, e, b)
        th = np.r_[e, b]
        rows = variance_table(['residual'] + gn, th, cov) + icc_table(gn, th, cov, None)
    elif fam == 'negbin':
        b, theta, _ = glmm_refit_variances(Z, qs, y, f_off, [1.0] * len(qs), family=fam)
        cov, ok = glmm_variance_cov(Z, qs, y, f_off, b, family=fam, theta=theta)
        rows = variance_table(gn + ['theta'], np.r_[b, theta], cov)
    else:
        b, _ = glmm_refit_variances(Z, qs, y, f_off, [1.0] * len(qs), family=fam)
        cov, ok = glmm_variance_cov(Z, qs, y, f_off, b, family=fam)
        rows = variance_table(gn, b, cov)
        if fam == 'binomial':
            rows += icc_table(gn, b, cov, design.LOGISTIC_VARIANCE)
    return {r[0]: [float(v) for v in r[1:]] for r in rows}


def one(args):
    cell, rep, B, K, out_dir, methods = args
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
    c = design.cells()[cell]
    nm = design.names(c)
    tr, tg = design.truth(c)
    rng = np.random.default_rng(10000 + rep)
    X, y, groups, f = design.simulate(c, rng)
    G = np.asarray(groups)
    g0 = G if G.ndim == 1 else G[:, 0]
    q0 = int(g0.max()) + 1
    kw = design.lmmnn_kwargs(c)
    t0 = time.time()

    def fit(Xa, ya, ga, seed):
        return LMMNN(random_state=seed, **kw).fit(Xa, ya, groups=ga)

    def est_of(m):
        s = m.variance_summary()
        return [float(s.loc[k, 'estimate']) for k in nm]

    rec = dict(cell=cell, rep=rep, names=nm, truth=tr, targets=tg, n=int(len(y)), K=K, B=B)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = fit(X, y, groups, rep)
        s = m.variance_summary()
        rec['wald'] = {k: list(map(float, s.loc[k, WALD_COLS])) for k in nm}
        rec['theta_hat'] = est_of(m)
        rec['best_epoch'] = int(m.best_epoch_)
        rec['converged'] = {k: bool(v) for k, v in m.converged_.items()}
        f_hat = m._f(X).astype(np.float64)
        if 'oracle' in methods:
            rec['oracle'] = offset_wald(c, groups, y, f)
        if 'split' in methods:
            srng = np.random.default_rng(40000 + rep)
            ga = np.zeros(q0, bool); ga[srng.permutation(q0)[:q0 // 2]] = True
            a = ga[g0]
            ms = fit(X[a], y[a], G[a], 200000 + rep)
            Gb = G[~a]
            # relabel factor levels on the estimation half to 0..q-1
            Gb = np.column_stack([np.unique(Gb[:, j], return_inverse=True)[1] for j in range(Gb.shape[1])]) \
                if Gb.ndim == 2 else np.unique(Gb, return_inverse=True)[1]
            rec['split'] = offset_wald(c, Gb, y[~a], ms._f(X[~a]).astype(np.float64))
        if 'crossfit' in methods:
            frng = np.random.default_rng(20000 + rep)
            fold = np.empty(len(y), int)
            for lev in range(q0):
                idx = np.flatnonzero(g0 == lev)
                fold[idx] = (frng.permutation(len(idx)) + frng.integers(K)) % K
            f_oof = np.empty(len(y))
            for k in range(K):
                trk = fold != k
                mk = fit(X[trk], y[trk], G[trk], rep * 10 + k)
                f_oof[~trk] = mk._f(X[~trk])
            rec['crossfit'] = offset_wald(c, groups, y, f_oof)
        if 'boot' in methods and c['boot'] and B > 0:
            est = dict(zip(nm, rec['theta_hat']))
            brng = np.random.default_rng(30000 + rep)
            boot = []
            for bi in range(B):
                ys = design.simulate_from_fit(c, brng, f_hat, groups, est)
                try:
                    boot.append(est_of(fit(X, ys, groups, 100000 + rep * 1000 + bi)))
                except Exception:  # noqa: BLE001
                    boot.append(None)
            rec['boot'] = boot
        if 'cboot' in methods and c['cboot'] and B > 0 and G.ndim == 1:
            crng = np.random.default_rng(50000 + rep)
            members = [np.flatnonzero(g0 == lev) for lev in range(q0)]
            cboot = []
            for bi in range(B):
                pick = crng.integers(q0, size=q0)
                idx = np.concatenate([members[j] for j in pick])
                gnew = np.repeat(np.arange(q0), [len(members[j]) for j in pick])
                try:
                    cboot.append(est_of(fit(X[idx], y[idx], gnew, 500000 + rep * 1000 + bi)))
                except Exception:  # noqa: BLE001
                    cboot.append(None)
            rec['cboot'] = cboot
    rec['seconds'] = time.time() - t0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(rec, fh)
    os.replace(tmp, path)
    return cell, rep, 'ok %.0fs' % rec['seconds']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='+', default=None, help='default: all cells in design.py')
    ap.add_argument('--rep-start', type=int, default=0)
    ap.add_argument('--reps', type=int, default=200, help='replicates rep-start .. reps-1')
    ap.add_argument('--B', type=int, default=50)
    ap.add_argument('--K', type=int, default=5)
    ap.add_argument('--methods', nargs='+', default=['oracle', 'split', 'crossfit', 'boot', 'cboot'])
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    cl = a.cells or list(design.cells())
    unknown = set(cl) - set(design.cells())
    if unknown:
        raise SystemExit('unknown cells: %s' % sorted(unknown))
    tasks = [(c, r, a.B, a.K, a.out, tuple(a.methods)) for r in range(a.rep_start, a.reps) for c in cl]
    tasks = tasks[a.shard::a.nshards]
    if a.workers == 1:
        for t in tasks:
            try:
                print(*one(t), flush=True)
            except Exception as e:  # noqa: BLE001
                print('FAILED', t[0], t[1], repr(e), flush=True)
        return
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one, t): t for t in tasks}
        for fu in as_completed(futs):
            try:
                print(*fu.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print('FAILED', futs[fu][0], futs[fu][1], repr(e), flush=True)


if __name__ == '__main__':
    main()
