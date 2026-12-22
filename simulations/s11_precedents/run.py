"""S11 runner (see README.md and design.py). One --part per call:

  r  Austin & Leckie (2020) replication: their 24 logistic cells, GLMM arm only.
       glmm       random-intercept logistic GLMM, linear predictor, ML by adaptive
                  Gauss-Hermite quadrature with 7 nodes (as they fit it)
       glmm_boot  its parametric bootstrap (refits beta and tau2), --Bg draws of tau2
       glmm_wald  Wald interval from a Laplace refit with the GLMM's linear predictor as offset
  a  the same logistic designs with a learned mean (5 cells): the arms of r plus
       wald       LMMNN (binomial GLMM mode) variance_summary
       oracle     true linear predictor as offset, refit + Wald
       fixedf     parametric bootstrap with f-hat held fixed (variance refit only):
                  Austin & Leckie's procedure with a learned mean plugged in, --Bf draws
       boot       parametric bootstrap that retrains the network, --B draws (+ Wald SEs)
       cboot      cluster bootstrap that retrains the network (cells with cboot)
  b  Mendez & Lohr (2011) / Krennmair & Schmid (2022) residual-variance correction on
     S2's cells, same data: 5-fold cross-fit refit (S2's folds and seeds), then --Bk
     parametric bootstraps around the cross-fit f-hat, each cross-fitted again;
     K-hat = mean_b mean_i (f_oof - f_oof^(b))^2 and the cross-fit refit on each y*.
  c  actigraphy pseudo-true values: LMMNN fit and true-g oracle refit at 200, 1000 and
     5000 subjects (10 days each).
  d  B sensitivity: S2's parametric bootstrap extended to --B 1000 draws on the first
     25 datasets of grid_m4_q100 and actigraphy (draws 0-199 are S2's, seed for seed).
  e  training randomness: 10 network seeds (S2's first) per dataset, first 50 datasets.
  g  extra retraining-bootstrap cells: crossed and Poisson (S3's data), a large network
     without early stopping, and a mean with a step (S2's base-cell data).
  h  conditional (see design.cells_h): negative binomial (S3's data) and probit (S3's
     binomial design, probit link) with the retraining bootstrap; run only if part g's
     bootstrap fixes Poisson s2b coverage.

Every bootstrap refit stores its estimates and its Wald standard errors (for bootstrap-t).
Results: <out>/<part>/<cell>/<rep>.json, resumable. Tasks are (rep, cell) interleaved and
sharded with --nshards / --shard (default $SLURM_ARRAY_TASK_ID).

Local smoke test:  run.py --part a --cells al_K25_n20_v20 --reps 1 --B 2 --Bf 5 --Bg 5
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design  # noqa: E402
from design import s3design  # noqa: E402

sys.path.insert(0, design.S3)
# run_lmmnn's own "import design" finds this package's design module (already loaded);
# offset_wald only needs LOGISTIC_VARIANCE from it, which both define identically.
from run_lmmnn import offset_wald  # noqa: E402


def offset_wald_h(c, groups, y, f_off):
    """offset_wald, plus the probit link (latent residual variance 1 for the ICC)."""
    if c['family'] != 'binomial_probit':
        return offset_wald(c, groups, y, f_off)
    from lmmnn.calc_b_hat import glmm_refit_variances
    from lmmnn.inference import glmm_variance_cov, variance_table, icc_table
    g = np.asarray(groups)
    Z, qs = [g], [int(g.max()) + 1]
    b, _ = glmm_refit_variances(Z, qs, y, f_off, [1.0], family='binomial_probit')
    cov, ok = glmm_variance_cov(Z, qs, y, f_off, b, family='binomial_probit')
    rows = variance_table(['group0'], b, cov) + icc_table(['group0'], b, cov, design.PROBIT_VARIANCE)
    return {r[0]: [float(v) for v in r[1:]] for r in rows}

BIN = dict(family='binomial')
ACTI_SIZES = (200, 1000, 5000)
COLS = ['estimate', 'std_error', 'lower', 'upper']


def _tf_quiet():
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)


def _save(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(rec, fh)
    os.replace(tmp, path)


def _icc(tau2):
    return tau2 / (tau2 + design.LOGISTIC_VARIANCE)


def _est_se(m, nm):
    s = m.variance_summary()
    return [float(s.loc[k, 'estimate']) for k in nm], [float(s.loc[k, 'std_error']) for k in nm]


def _wald(m, nm):
    s = m.variance_summary()
    return {k: list(map(float, s.loc[k, COLS])) for k in nm}


def _boot_loop(n, make, fit_one):
    """n refits; make(b) -> arguments for fit_one; returns (estimates, ses), None on failure."""
    est, se = [], []
    for b in range(n):
        try:
            e, s = fit_one(*make(b))
            est.append(e); se.append(s)
        except Exception:  # noqa: BLE001
            est.append(None); se.append(None)
    return est, se


# ------------------------------------------------- logistic GLMM by adaptive quadrature
_GH = np.polynomial.hermite.hermgauss(7)


def _agq_loglik(eta, y, g, K, s2):
    """log L of the random-intercept logistic model, 7-node adaptive Gauss-Hermite."""
    xk, wk = _GH
    u = np.zeros(K)
    for _ in range(100):
        p = 1 / (1 + np.exp(-(eta + u[g])))
        H = np.bincount(g, p * (1 - p), K) + 1 / s2
        step = (np.bincount(g, y - p, K) - u / s2) / H
        u = u + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-(eta + u[g])))
    sd = np.sqrt(2 / (np.bincount(g, p * (1 - p), K) + 1 / s2))
    vals = np.empty((K, len(xk)))
    for j, (x, w) in enumerate(zip(xk, wk)):
        uk = u + sd * x
        e = eta + uk[g]
        vals[:, j] = np.log(w) + x * x + np.bincount(g, y * e - np.logaddexp(0, e), K) - uk ** 2 / (2 * s2)
    mx = vals.max(1)
    return float(np.sum(mx + np.log(np.exp(vals - mx[:, None]).sum(1)) + np.log(sd) - 0.5 * np.log(2 * np.pi * s2)))


def glmm_fit(X, y, g, start=None):
    """Random-intercept logistic GLMM with linear predictor [1, X] beta, ML by AGQ(7).
    Returns (beta, tau2, eta); ``start`` = (beta, tau2) warm-starts the optimiser."""
    from scipy.optimize import minimize
    X1 = np.column_stack([np.ones(len(y)), X])
    K = int(g.max()) + 1
    if start is None:
        beta = np.zeros(X1.shape[1])
        for _ in range(25):  # logistic IRLS
            mu = 1 / (1 + np.exp(-(X1 @ beta)))
            w = np.clip(mu * (1 - mu), 1e-6, None)
            step = np.linalg.solve(X1.T @ (w[:, None] * X1) + 1e-8 * np.eye(X1.shape[1]), X1.T @ (y - mu))
            beta = beta + step
            if np.max(np.abs(step)) < 1e-8:
                break
        x0 = np.r_[beta, np.log(0.3)]
    else:
        x0 = np.r_[start[0], np.log(max(start[1], 0.1))]  # off the flat region near 0
    res = minimize(lambda par: -_agq_loglik(X1 @ par[:-1], y, g, K, np.exp(par[-1])), x0,
                   method='L-BFGS-B', bounds=[(None, None)] * X1.shape[1] + [(np.log(1e-6), np.log(1e3))])
    beta = res.x[:-1]
    return beta, float(np.exp(res.x[-1])), X1 @ beta


def _glmm_arms(rec, X, y, g, rep, Bg):
    t0 = time.time()
    beta, tau2, eta = glmm_fit(X, y, g)
    rec['glmm_beta'] = beta.tolist()
    rec['glmm_hat'] = [tau2, _icc(tau2)]
    rec['glmm_wald'] = offset_wald(BIN, g, y, eta)
    rng = np.random.default_rng(150000 + rep)
    draws = []
    for _ in range(Bg):
        ys = design.simulate_from_a(rng, eta, g, tau2)
        try:
            draws.append(glmm_fit(X, ys, g, start=(beta, tau2))[1])
        except Exception:  # noqa: BLE001
            draws.append(None)
    rec['glmm_boot'] = draws  # tau2 only; zeros (1e-6, the bound) kept
    rec['timing']['glmm'] = time.time() - t0


# ------------------------------------------------------------------ parts r and a
def one_a(part, cell, rep, a):
    path = os.path.join(a.out, part, cell, '%03d.json' % rep)
    if os.path.exists(path):
        return cell, rep, 'skip'
    c = (design.cells_r() if part == 'r' else design.cells_a())[cell]
    nm = design.NAMES_A
    X, y, g, f = design.simulate_a(c, np.random.default_rng(110000 + rep))
    K = c['K']
    t0 = time.time()
    rec = dict(part=part, cell=cell, rep=rep, names=nm, truth=design.truth_a(c), targets=None,
               n=int(len(y)), B=a.B, Bf=a.Bf, Bg=a.Bg, timing={})
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _glmm_arms(rec, X, y, g, rep, a.Bg)
        if part == 'a':
            _tf_quiet()
            from lmmnn import LMMNN
            from lmmnn.calc_b_hat import glmm_refit_variances

            def fit_one(Xa, ya, ga, seed):
                return _est_se(LMMNN(mode='glmm', family='binomial', random_state=seed).fit(Xa, ya, groups=ga), nm)
            t1 = time.time()
            m = LMMNN(mode='glmm', family='binomial', random_state=1100000 + rep).fit(X, y, groups=g)
            rec['timing']['fit'] = time.time() - t1
            rec['wald'] = _wald(m, nm)
            rec['theta_hat'] = _est_se(m, nm)[0]
            rec['best_epoch'] = int(m.best_epoch_)
            f_hat = m._f(X).astype(np.float64)
            rec['oracle'] = offset_wald(BIN, g, y, f)
            tau2 = rec['theta_hat'][0]
            t1 = time.time()
            rng = np.random.default_rng(140000 + rep)
            fb = []
            for _ in range(a.Bf):
                ys = design.simulate_from_a(rng, f_hat, g, tau2)
                try:
                    t2 = float(glmm_refit_variances([g], [K], ys, f_hat, [max(tau2, 0.1)], family='binomial')[0][0])
                    fb.append([t2, _icc(t2)])
                except Exception:  # noqa: BLE001
                    fb.append(None)
            rec['fixedf'] = fb
            rec['timing']['fixedf'] = time.time() - t1
            t1 = time.time()
            rng = np.random.default_rng(120000 + rep)
            rec['boot'], rec['boot_se'] = _boot_loop(
                a.B, lambda b: (X, design.simulate_from_a(rng, f_hat, g, tau2), g, 2000000 + rep * 1000 + b), fit_one)
            rec['timing']['boot'] = time.time() - t1
            if c['cboot']:
                t1 = time.time()
                rng = np.random.default_rng(130000 + rep)
                members = [np.flatnonzero(g == j) for j in range(K)]

                def make(b):
                    pick = rng.integers(K, size=K)
                    idx = np.concatenate([members[j] for j in pick])
                    gnew = np.repeat(np.arange(K), [len(members[j]) for j in pick])
                    return X[idx], y[idx], gnew, 3000000 + rep * 1000 + b
                rec['cboot'], rec['cboot_se'] = _boot_loop(a.B, make, fit_one)
                rec['timing']['cboot'] = time.time() - t1
    rec['seconds'] = time.time() - t0
    _save(path, rec)
    return cell, rep, 'ok %.0fs' % rec['seconds']


# ------------------------------------------------------------------ part b
def _crossfit(fit, X, y, G, folds, K, seed0):
    f_oof = np.empty(len(y))
    for k in range(K):
        trk = folds != k
        f_oof[~trk] = fit(X[trk], y[trk], G[trk], seed0 + k)._f(X[~trk])
    return f_oof


def one_b(cell, rep, a, K=5):
    path = os.path.join(a.out, 'b', cell, '%03d.json' % rep)
    if os.path.exists(path):
        return cell, rep, 'skip'
    _tf_quiet()
    import warnings
    from lmmnn import LMMNN
    from lmmnn.calc_b_hat import lmm_refit_variances
    c = s3design.cells()[cell]
    nm = s3design.names(c)
    tr, tg = s3design.truth(c)
    X, y, groups, f = s3design.simulate(c, np.random.default_rng(10000 + rep))  # = S2's data
    g0 = np.asarray(groups)
    q0 = int(g0.max()) + 1
    kw = s3design.lmmnn_kwargs(c)
    t0 = time.time()

    def fit(Xa, ya, ga, seed):
        return LMMNN(random_state=seed, **kw).fit(Xa, ya, groups=ga)

    rec = dict(part='b', cell=cell, rep=rep, names=nm, truth=tr, targets=tg, n=int(len(y)), K=K, Bk=a.Bk)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        frng = np.random.default_rng(20000 + rep)  # S2's folds and fit seeds
        fold = np.empty(len(y), int)
        for lev in range(q0):
            idx = np.flatnonzero(g0 == lev)
            fold[idx] = (frng.permutation(len(idx)) + frng.integers(K)) % K
        f_oof = _crossfit(fit, X, y, g0, fold, K, rep * 10)
        cf = offset_wald(c, groups, y, f_oof)
        rec['crossfit'] = cf
        est = {'residual': cf['residual'][0], 'group0': cf['group0'][0]}
        rng = np.random.default_rng(170000 + rep)
        kb, draws = [], []
        for b in range(a.Bk):
            ys = s3design.simulate_from_fit(c, rng, f_oof, groups, est)
            try:
                fb = _crossfit(fit, X, ys, g0, fold, K, 7000000 + rep * 1000 + b * 10)
                kb.append(float(np.mean((f_oof - fb) ** 2)))
                s2e, s2b, _ = lmm_refit_variances([g0], [q0], ys, fb, 1.0, [1.0])
                draws.append([float(s2e), float(s2b[0])])
            except Exception:  # noqa: BLE001
                kb.append(None)
                draws.append(None)
        rec['K_b'] = kb
        rec['crossfit_boot'] = draws  # [s2e, s2b] of the cross-fit refit on each y*
    rec['seconds'] = time.time() - t0
    _save(path, rec)
    return cell, rep, 'ok %.0fs' % rec['seconds']


# ------------------------------------------------------------------ part c
def one_c(cell, rep, a):
    path = os.path.join(a.out, 'c', cell, '%03d.json' % rep)
    if os.path.exists(path):
        return cell, rep, 'skip'
    _tf_quiet()
    import warnings
    from lmmnn import LMMNN
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'icc_bootstrap'))
    from simlib import simulate as sim_acti
    n_subj = int(cell.split('_')[1])
    c = s3design.cells()['actigraphy']
    nm = s3design.names(c)
    X, y, sid, gfun = sim_acti(n_subj, 10, 0.25, 1.0, 'nonlinear', np.random.default_rng(160000 + rep))
    t0 = time.time()
    rec = dict(part='c', cell=cell, rep=rep, names=nm, n=int(len(y)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LMMNN(random_state=1600000 + rep).fit(X, y, groups=sid)
        rec['wald'] = _wald(m, nm)
        rec['theta_hat'] = _est_se(m, nm)[0]
        rec['best_epoch'] = int(m.best_epoch_)
        rec['mse_f'] = float(np.mean((m._f(X).astype(np.float64) - gfun) ** 2))
        rec['oracle'] = offset_wald(c, sid, y, gfun)
    rec['seconds'] = time.time() - t0
    _save(path, rec)
    return cell, rep, 'ok %.0fs' % rec['seconds']


# ------------------------------------------------------------------ parts d, e, g
def one_deg(part, cell, rep, a):
    path = os.path.join(a.out, part, cell, '%03d.json' % rep)
    if os.path.exists(path):
        return cell, rep, 'skip'
    _tf_quiet()
    import warnings
    from lmmnn import LMMNN
    nm_f, tr_f, sim_fit = s3design.names, s3design.truth, s3design.simulate_from_fit
    if part == 'g':
        c = design.cells_g()[cell]
        kw = design.lmmnn_kwargs_g(c)
        X, y, groups, f = design.simulate_g(c, np.random.default_rng(10000 + rep))
        B = a.B or c['B']  # --B overrides the cell's value (smoke tests)
    elif part == 'h':
        c = design.cells_h()[cell]
        kw = s3design.lmmnn_kwargs(c)
        X, y, groups, f = design.simulate_h(c, np.random.default_rng(10000 + rep))  # negbin: S3's data
        B = a.B or c['B']
        nm_f, tr_f, sim_fit = design.names_h, design.truth_h, design.simulate_from_fit_h
    else:
        c = s3design.cells()[cell]
        kw = s3design.lmmnn_kwargs(c)
        X, y, groups, f = s3design.simulate(c, np.random.default_rng(10000 + rep))  # = S2's data
        B = a.B
    nm = nm_f(c)
    tr, tg = tr_f(c)
    t0 = time.time()

    def fit_one(Xa, ya, ga, seed):
        return _est_se(LMMNN(random_state=seed, **kw).fit(Xa, ya, groups=ga), nm)

    rec = dict(part=part, cell=cell, rep=rep, names=nm, truth=tr, targets=tg, n=int(len(y)), timing={})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if part == 'e':  # S2's seed first, then 9 more
            seeds = [rep] + [8000000 + rep * 100 + s for s in range(1, 10)]
            rec['seeds'] = seeds
            rec['seed_fits'], rec['seed_se'] = _boot_loop(len(seeds), lambda b: (X, y, groups, seeds[b]), fit_one)
        else:
            m = LMMNN(random_state=rep, **kw).fit(X, y, groups=groups)  # S2 / S3's fit seed
            rec['timing']['fit'] = time.time() - t0
            rec['wald'] = _wald(m, nm)
            rec['theta_hat'] = _est_se(m, nm)[0]
            rec['best_epoch'] = int(m.best_epoch_)
            f_hat = m._f(X).astype(np.float64)
            if part in ('g', 'h'):
                rec['oracle'] = offset_wald_h(c, groups, y, f)
            est = dict(zip(nm, rec['theta_hat']))
            brng = np.random.default_rng(30000 + rep)  # S2 / S3's bootstrap seeds
            t1 = time.time()
            rec['B'] = B
            rec['boot'], rec['boot_se'] = _boot_loop(
                B, lambda b: (X, sim_fit(c, brng, f_hat, groups, est), groups,
                              100000 + rep * 1000 + b), fit_one)
            rec['timing']['boot'] = time.time() - t1
    rec['seconds'] = time.time() - t0
    _save(path, rec)
    return cell, rep, 'ok %.0fs' % rec['seconds']


CELLS = {'r': lambda: list(design.cells_r()), 'a': lambda: list(design.cells_a()),
         'b': lambda: list(design.CELLS_B), 'c': lambda: ['acti_%d' % n for n in ACTI_SIZES],
         'd': lambda: list(design.CELLS_D), 'e': lambda: list(design.CELLS_E),
         'g': lambda: list(design.cells_g()), 'h': lambda: list(design.cells_h())}
REPS = {'r': 200, 'a': 200, 'b': 200, 'c': 10, 'd': 25, 'e': 50, 'g': 200, 'h': 200}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=sorted(CELLS), required=True)
    ap.add_argument('--cells', nargs='+', default=None)
    ap.add_argument('--rep-start', type=int, default=0)
    ap.add_argument('--reps', type=int, default=None, help='default: r, a, b, g 200; c 10; d 25; e 50')
    ap.add_argument('--B', type=int, default=None, help='retraining bootstrap draws: a 100, d 1000; g: per cell unless given')
    ap.add_argument('--Bf', type=int, default=1000, help='part a: fixed-f bootstrap draws')
    ap.add_argument('--Bg', type=int, default=2000, help='parts r, a: GLMM bootstrap draws (as Austin & Leckie)')
    ap.add_argument('--Bk', type=int, default=30, help='part b: bootstraps for K-hat')
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    if a.B is None:
        a.B = {'a': 100, 'd': 1000}.get(a.part, 0)  # 0 for g: each cell's own B
    reps = a.reps if a.reps is not None else REPS[a.part]
    allc = CELLS[a.part]()
    cl = a.cells or allc
    unknown = set(cl) - set(allc)
    if unknown:
        raise SystemExit('unknown cells: %s' % sorted(unknown))
    tasks = [(c, r) for r in range(a.rep_start, reps) for c in cl][a.shard::a.nshards]
    for c, r in tasks:
        try:
            if a.part in ('r', 'a'):
                res = one_a(a.part, c, r, a)
            elif a.part == 'b':
                res = one_b(c, r, a)
            elif a.part == 'c':
                res = one_c(c, r, a)
            else:
                res = one_deg(a.part, c, r, a)
            print(*res, flush=True)
        except Exception as e:  # noqa: BLE001
            print('FAILED', c, r, repr(e), flush=True)


if __name__ == '__main__':
    main()
