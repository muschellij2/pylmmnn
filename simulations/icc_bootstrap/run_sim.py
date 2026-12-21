"""Run the residual-ICC / bootstrap simulation.

    python simulations/icc_bootstrap/run_sim.py points  [--reps 40] [--workers 14]
    python simulations/icc_bootstrap/run_sim.py fullboot [--reps 30] [--B 100] [--workers 14]

points   : for each scenario and replicate dataset, the variance components from
           the linear functional LMM and from LMMNN (joint / in-sample refit /
           5-fold cross-fit), plus fixed-f cluster-bootstrap intervals (B = 500,
           the same subject resamples for every estimator, so differences are paired).
fullboot : for the nonlinear scenario, a cluster bootstrap that retrains the
           network on every resample (B per dataset), for coverage.

Results go to simulations/icc_bootstrap/results/<stage>/<task>.pkl (one per task,
so an interrupted run resumes where it stopped).
"""
import argparse
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

SCENARIOS = {
    'nonlinear': dict(s2b=0.25, s2e=1.0, scenario='nonlinear'),
    'linear': dict(s2b=0.25, s2e=1.0, scenario='linear'),
    'null': dict(s2b=0.0, s2e=1.0, scenario='nonlinear'),
}
N_SUBJ, M = 200, 10
B_FIXED = 500
NN_KEYS_POINTS = ('joint', 'refit', 'val', 'mid_val', 'crossfit', 'mid_cf', 'p632_cf')
NN_KEYS_FULLBOOT = ('joint', 'refit', 'val', 'mid_val')


def _init_worker():
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    os.environ['OMP_NUM_THREADS'] = '1'
    sys.path[:0] = [HERE, ROOT]
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def _vc(d):
    return (d['s2e'], d['s2b'], d['icc'])


def task_points(name, rep):
    import numpy as np
    from simlib import fit_linear, fit_nn, reml_intercept, resample_subjects, simulate
    cfg = SCENARIOS[name]
    seed = 1000 * list(SCENARIOS).index(name) + rep
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    lin = fit_linear(X, y, sid)
    nn = fit_nn(X, y, sid, seed, cross_fit=5)
    est = {'linear': _vc(lin)}
    est.update({k: _vc(nn[k]) for k in NN_KEYS_POINTS})
    # fixed-f cluster bootstrap with shared resamples
    rng = np.random.default_rng(seed + 55555)
    boot = {k: np.empty((B_FIXED, 3)) for k in ('linear', 'refit', 'crossfit', 'mid_cf', 'p632_cf')}
    Xd = X.astype(np.float64)
    for b in range(B_FIXED):
        idx, lab = resample_subjects(sid, rng)
        boot['linear'][b] = _vc(reml_intercept(y[idx], lab, Xd[idx]))
        # the estimator's refit: ML, f(X) a fixed offset, no extra intercept
        rf = reml_intercept(nn['resid_in'][idx], lab, method='ml', intercept=False)
        cf = reml_intercept(nn['resid_oof'][idx], lab)
        boot['refit'][b] = _vc(rf)
        boot['crossfit'][b] = _vc(cf)
        for key, w in (('mid_cf', 0.5), ('p632_cf', 0.632)):
            s2e = (1 - w) * rf['s2e'] + w * cf['s2e']
            boot[key][b] = (s2e, rf['s2b'], rf['s2b'] / (rf['s2b'] + s2e))
    return dict(scenario=name, rep=rep, truth=cfg, n_epochs=nn['n_epochs'], best_epoch=nn['best_epoch'],
                est=est, boot=boot)


def task_fullboot(name, rep, B):
    import numpy as np
    from simlib import fit_linear, fit_nn, resample_subjects, simulate
    cfg = SCENARIOS[name]
    seed = 1000 * list(SCENARIOS).index(name) + rep
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    nn0 = fit_nn(X, y, sid, seed)
    est = {'linear': _vc(fit_linear(X, y, sid))}
    est.update({k: _vc(nn0[k]) for k in NN_KEYS_FULLBOOT})
    rng = np.random.default_rng(seed + 77777)
    boot = {k: np.empty((B, 3)) for k in est}
    for b in range(B):
        idx, lab = resample_subjects(sid, rng)
        nb = fit_nn(X[idx], y[idx], lab, seed + 13 * (b + 1))
        boot['linear'][b] = _vc(fit_linear(X[idx], y[idx], lab))
        for k in NN_KEYS_FULLBOOT:
            boot[k][b] = _vc(nb[k])
    return dict(scenario=name, rep=rep, truth=cfg, est=est, boot=boot)


def task_subboot(name, rep, B):
    """Half-sampling: draw n/2 subjects without replacement (no duplicated
    subjects) and retrain. With m = n/2 the delete-d jackknife factor
    m / (n - m) is 1, so Var(theta_n) ~ Var(theta*_m) and, for a bias of order
    1/n, bias(theta_n) ~ mean(theta*_m) - theta_n: no rescaling is needed."""
    import numpy as np
    from simlib import fit_linear, fit_nn, simulate
    cfg = SCENARIOS[name]
    seed = 1000 * list(SCENARIOS).index(name) + rep
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    nn0 = fit_nn(X, y, sid, seed)
    est = {'linear': _vc(fit_linear(X, y, sid))}
    est.update({k: _vc(nn0[k]) for k in NN_KEYS_FULLBOOT})
    rng = np.random.default_rng(seed + 99991)
    subj = np.unique(sid)
    boot = {k: np.empty((B, 3)) for k in est}
    for b in range(B):
        keep = np.sort(rng.choice(subj, subj.size // 2, replace=False))
        idx = np.flatnonzero(np.isin(sid, keep))
        nb = fit_nn(X[idx], y[idx], sid[idx], seed + 17 * (b + 1))
        boot['linear'][b] = _vc(fit_linear(X[idx], y[idx], sid[idx]))
        for k in NN_KEYS_FULLBOOT:
            boot[k][b] = _vc(nb[k])
    return dict(scenario=name, rep=rep, truth=cfg, est=est, boot=boot, m=subj.size // 2, n=subj.size)


def task_seedvar(name, rep, S):
    """Training-noise variance: refit the same data with S seeds, on (a) the full
    dataset, (b) one fixed half of the subjects, (c) one fixed cluster-bootstrap
    resample (with duplicated subjects)."""
    import numpy as np
    from simlib import fit_nn, resample_subjects, simulate
    cfg = SCENARIOS[name]
    seed = 1000 * list(SCENARIOS).index(name) + rep
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    rng = np.random.default_rng(seed + 31337)
    subj = np.unique(sid)
    keep = np.sort(rng.choice(subj, subj.size // 2, replace=False))
    half = np.flatnonzero(np.isin(sid, keep))
    bidx, blab = resample_subjects(sid, rng)
    designs = {'full': (X, y, sid), 'half': (X[half], y[half], sid[half]),
               'boot': (X[bidx], y[bidx], blab)}
    out = {}
    for d, (Xd, yd, sd) in designs.items():
        vals = {k: np.empty((S, 3)) for k in NN_KEYS_FULLBOOT}
        epochs = np.empty(S)
        for s_ in range(S):
            nn = fit_nn(Xd, yd, sd, seed + 7777 * (s_ + 1))
            for k in NN_KEYS_FULLBOOT:
                vals[k][s_] = _vc(nn[k])
            epochs[s_] = nn['best_epoch']
        out[d] = dict(vals=vals, best_epoch=epochs)
    return dict(scenario=name, rep=rep, truth=cfg, seedvar=out)


RATE_SIZES = (50, 150)   # m = 100 comes from the subboot stage
ORACLE_N = (50, 100, 200, 400)
N_SEEDS_FULL = 5


def task_ratesub(name, rep, B):
    """Subsampling without replacement at m = 50 and 150 subjects (B each), plus
    N_SEEDS_FULL extra seeds on the full data (seed-noise estimate)."""
    import numpy as np
    from simlib import fit_nn, simulate
    cfg = SCENARIOS[name]
    seed = 1000 * list(SCENARIOS).index(name) + rep
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    subj = np.unique(sid)
    out = {}
    for m in RATE_SIZES:
        rng = np.random.default_rng(seed + 424242 + m)
        boot = {k: np.empty((B, 3)) for k in NN_KEYS_FULLBOOT}
        for b in range(B):
            keep = np.sort(rng.choice(subj, m, replace=False))
            idx = np.flatnonzero(np.isin(sid, keep))
            nb = fit_nn(X[idx], y[idx], sid[idx], seed + 19 * (b + 1) + m)
            for k in NN_KEYS_FULLBOOT:
                boot[k][b] = _vc(nb[k])
        out[m] = boot
    seeds = {k: np.empty((N_SEEDS_FULL, 3)) for k in NN_KEYS_FULLBOOT}
    for s_ in range(N_SEEDS_FULL):
        nb = fit_nn(X, y, sid, seed + 5555 * (s_ + 1))
        for k in NN_KEYS_FULLBOOT:
            seeds[k][s_] = _vc(nb[k])
    return dict(scenario=name, rep=rep, truth=cfg, sub=out, seeds_full=seeds, n=subj.size)


def task_oracle(name, rep, n_subj):
    """One fresh dataset with n_subj subjects; the estimates (Monte Carlo variance vs n)."""
    import numpy as np
    from simlib import fit_nn, simulate
    cfg = SCENARIOS[name]
    seed = 500000 + 1000 * n_subj + rep
    X, y, sid, g = simulate(n_subj, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    nn = fit_nn(X, y, sid, seed)
    return dict(scenario=name, rep=rep, n_subj=n_subj, truth=cfg,
                est={k: _vc(nn[k]) for k in NN_KEYS_FULLBOOT})


def task_lastlayer(name, rep):
    """Same datasets and seeds as the oracle stage at n = 200 (paired): REML of y
    on the last-hidden-layer features, against the refit / midpoint estimates."""
    import numpy as np
    from simlib import fit_nn, simulate
    cfg = SCENARIOS[name]
    seed = 500000 + 1000 * N_SUBJ + rep
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    nn = fit_nn(X, y, sid, seed, lastlayer=True)
    est = {k: _vc(nn[k]) for k in NN_KEYS_FULLBOOT + ('lastlayer', 'lastlayer_ml', 'll_mid')}
    return dict(scenario=name, rep=rep, truth=cfg, est=est, p=nn['lastlayer_p'])


def task_parboot(name, rep, B):
    """Parametric bootstrap from the offset-LMM fit (what lme4's simulate() does
    on lmer(y ~ 0 + offset(f_hat) + (1|subject))): y* = f_hat(X) + b* + e*,
    b* ~ N(0, s2b_refit), e* ~ N(0, s2e) with s2e the midpoint estimate (also
    stored: the ML refit s2e as generator), then retrain the network on (X, y*)
    at the same n. No rescaling across sample sizes is needed."""
    import numpy as np
    from simlib import fit_nn, simulate
    cfg = SCENARIOS[name]
    seed = 1000 * list(SCENARIOS).index(name) + rep
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    nn0 = fit_nn(X, y, sid, seed, keep_f=True)
    est = {k: _vc(nn0[k]) for k in NN_KEYS_FULLBOOT}
    f_hat = nn0['f_hat']
    gen = dict(s2b=nn0['refit']['s2b'], s2e=nn0['mid_val']['s2e'])
    _, inv = np.unique(sid, return_inverse=True)
    q = inv.max() + 1
    rng = np.random.default_rng(seed + 271828)
    boot = {k: np.empty((B, 3)) for k in NN_KEYS_FULLBOOT}
    for b in range(B):
        ys = (f_hat + np.sqrt(gen['s2b']) * rng.standard_normal(q)[inv]
              + np.sqrt(gen['s2e']) * rng.standard_normal(y.size))
        nb = fit_nn(X, ys, sid, seed + 23 * (b + 1))
        for k in NN_KEYS_FULLBOOT:
            boot[k][b] = _vc(nb[k])
    return dict(scenario=name, rep=rep, truth=cfg, est=est, boot=boot, gen=gen)


LL_KEYS = ('refit', 'mid_val', 'lastlayer', 'll_mid')


def task_parboot_ll(name, rep, B):
    """Parametric bootstrap with the last-layer generator: y* = [1, H] beta_hat
    + b* + e*, b* ~ N(0, s2b from last-layer REML), e* ~ N(0, midpoint s2e);
    retrain at the same n and record refit, midpoint, last-layer and the
    combination (last-layer s2b, midpoint s2e)."""
    import numpy as np
    from simlib import fit_nn, simulate
    cfg = SCENARIOS[name]
    seed = 1000 * list(SCENARIOS).index(name) + rep
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    nn0 = fit_nn(X, y, sid, seed, lastlayer=True)
    est = {k: _vc(nn0[k]) for k in LL_KEYS}
    gen = dict(s2b=nn0['lastlayer']['s2b'], s2e=nn0['mid_val']['s2e'])
    _, inv = np.unique(sid, return_inverse=True)
    q = inv.max() + 1
    rng = np.random.default_rng(seed + 314159)
    boot = {k: np.empty((B, 3)) for k in LL_KEYS}
    for b in range(B):
        ys = (nn0['f_ll'] + np.sqrt(gen['s2b']) * rng.standard_normal(q)[inv]
              + np.sqrt(gen['s2e']) * rng.standard_normal(y.size))
        nb = fit_nn(X, ys, sid, seed + 29 * (b + 1), lastlayer=True)
        for k in LL_KEYS:
            boot[k][b] = _vc(nb[k])
    return dict(scenario=name, rep=rep, truth=cfg, est=est, boot=boot, gen=gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['points', 'fullboot', 'subboot', 'seedvar', 'ratesub', 'oracle', 'lastlayer', 'parboot', 'parboot_ll'])
    ap.add_argument('--reps', type=int, default=None)
    ap.add_argument('--B', type=int, default=100)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--scenarios', nargs='*', default=None)
    ap.add_argument('--rep-start', type=int, default=0,
                    help='first replicate index (reps are [rep-start, reps)); seeds depend only on the index')
    ap.add_argument('--shard', type=int, default=None,
                    help='run only tasks[shard::nshards] (default: $SLURM_ARRAY_TASK_ID if set)')
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--results', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    if a.shard is None:
        a.shard = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
    if (a.reps or 0) > 1000:
        raise SystemExit('--reps > 1000 would reuse seeds of another scenario')
    out_dir = os.path.join(a.results, a.stage)
    os.makedirs(out_dir, exist_ok=True)
    if a.stage == 'points':
        names = a.scenarios or list(SCENARIOS)
        tasks = [(task_points, (n, r)) for n in names for r in range(a.rep_start, a.reps or 40)]
    elif a.stage == 'lastlayer':
        names = a.scenarios or ['nonlinear']
        tasks = [(task_lastlayer, (nm, r)) for nm in names for r in range(a.rep_start, a.reps or 60)]
    elif a.stage == 'oracle':
        names = a.scenarios or ['nonlinear']
        tasks = [(task_oracle, (nm, r, n_)) for nm in names for n_ in ORACLE_N for r in range(a.rep_start, a.reps or 60)]
    else:
        names = a.scenarios or ['nonlinear']
        fn = {'fullboot': task_fullboot, 'subboot': task_subboot, 'seedvar': task_seedvar,
              'ratesub': task_ratesub, 'parboot': task_parboot, 'parboot_ll': task_parboot_ll}[a.stage]
        tasks = [(fn, (n, r, a.B)) for n in names for r in range(a.rep_start, a.reps or 30)]
    tasks = tasks[a.shard::a.nshards]  # slice the full list, so shards never overlap
    todo = []
    for fn, args in tasks:
        tag = '%s_%03d' % (args[0], args[1]) if fn is not task_oracle else '%s_n%03d_%03d' % (args[0], args[2], args[1])
        path = os.path.join(out_dir, tag + '.pkl')
        if not os.path.exists(path):
            todo.append((fn, args, path))
    print('%d tasks, %d to run' % (len(tasks), len(todo)), flush=True)
    if a.workers == 1:  # e.g. one core per SLURM array task: no process pool
        _init_worker()
        for i, (fn, args, path) in enumerate(todo, 1):
            try:
                res = fn(*args)
            except Exception as e:
                print('FAILED', os.path.basename(path), repr(e), flush=True)
                continue
            with open(path, 'wb') as fh:
                pickle.dump(res, fh)
            print('[%d/%d] %s' % (i, len(todo), os.path.basename(path)), flush=True)
        return
    with ProcessPoolExecutor(a.workers, initializer=_init_worker) as ex:
        futs = {ex.submit(fn, *args): path for fn, args, path in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            path = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # keep going; report at the end
                print('FAILED', os.path.basename(path), repr(e), flush=True)
                continue
            with open(path, 'wb') as fh:
                pickle.dump(res, fh)
            print('[%d/%d] %s' % (i, len(todo), os.path.basename(path)), flush=True)


if __name__ == '__main__':
    main()
