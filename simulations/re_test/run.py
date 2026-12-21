"""Size and power of tests of H0: s2b = 0 when the mean is a neural network.

Cells (from simulations/s3_factorial/design.py's base design, nonlinear f, one factor):
  g_s2b{0,002,005,01,025}   Gaussian, 4 rows per group, 100 groups, s2b 0 .. 0.25 (s2e 1)
  g_q30_s2b{0,01}           Gaussian, 4 rows per group, 30 groups
  b_s2b{0,01,03}            binomial (logit), 10 rows per group, 100 groups
Within a design the data seed depends only on the replicate, so the power curve is paired.

Per dataset, the p-value of each test:
  boot        LMMNN.test_random_effect(B, warm_start=False): null refits retrain the network
  boot_warm   the same with warm_start=True (null cells only)
  chibar      LMMNN's statistic with the asymptotic 50:50 chi2_0 / chi2_1 reference (f known)
  oracle      the statistic at the true f, chibar reference (the f-known benchmark)
  linear      Gaussian cells: linear mixed model [1, X] by ML vs OLS, chibar reference

Usage:  run.py --cells ... --reps 200 --B 99 [--nshards N --shard i]
Results: results/<cell>/<rep>.json, resumable; summary: analyze.py
Needs pylmmnn with LMMNN.test_random_effect (after PR #26).
"""
import argparse, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 's3_factorial'))
import design  # noqa: E402


def cells():
    out = {}

    def add(name, **kw):
        c = dict(design.BASE); c.update(kw); out[name] = c
    for s, tag in ((0.0, '0'), (0.02, '002'), (0.05, '005'), (0.1, '01'), (0.25, '025')):
        add('g_s2b' + tag, s2b=s)
    for s, tag in ((0.0, '0'), (0.1, '01')):
        add('g_q30_s2b' + tag, q=30, s2b=s)
    for s, tag in ((0.0, '0'), (0.1, '01'), (0.3, '03')):
        add('b_s2b' + tag, family='binomial', m=10, s2b=s)
    return out


def chibar_p(t):
    from scipy.stats import chi2
    return 0.5 * chi2.sf(t, 1) if t > 0 else 1.0


def linear_lrt(X, y, g):
    """ML LRT of a random intercept in y ~ [1, X] (statsmodels-free: profile over s2b/s2e)."""
    from scipy.optimize import minimize_scalar
    A = np.column_stack([np.ones(len(y)), X])
    _, inv, n_i = np.unique(g, return_inverse=True, return_counts=True)

    def nll(loglam):
        lam = np.exp(loglam)
        c = 1.0 - np.sqrt(1.0 / (1.0 + n_i * lam))
        def cm(v):
            s = np.zeros((n_i.size,) + v.shape[1:]); np.add.at(s, inv, v)
            return s / n_i.reshape((-1,) + (1,) * (v.ndim - 1))
        rt = y - c[inv] * cm(y)[inv]
        At = A - c[inv, None] * cm(A)[inv]
        beta = np.linalg.lstsq(At, rt, rcond=None)[0]
        s2e = np.sum((rt - At @ beta) ** 2) / len(y)
        return 0.5 * (len(y) * np.log(2 * np.pi * s2e) + len(y) + np.sum(np.log1p(n_i * lam)))
    n1 = minimize_scalar(nll, bounds=(-15, 5), method='bounded', options={'xatol': 1e-7}).fun
    return max(0.0, 2 * (nll(-30.0) - min(n1, nll(-30.0))))


def one(cell, rep, B, out_dir):
    path = os.path.join(out_dir, cell, '%03d.json' % rep)
    if os.path.exists(path):
        return 'skip'
    import warnings
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from lmmnn import LMMNN
    from lmmnn.bootstrap import lr_statistic
    c = cells()[cell]
    X, y, g, f = design.simulate(c, np.random.default_rng(60000 + rep))
    rec = dict(cell=cell, rep=rep, s2b=c['s2b'], family=c['family'], n=int(len(y)), B=B)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LMMNN(random_state=rep, **design.lmmnn_kwargs(c)).fit(X, y, groups=g)
        rec['s2b_hat'] = float(m.sigma2_b_['group0'])
        t = m.test_random_effect(X, y, g, B=B, random_state=70000 + rep)
        rec['statistic'] = float(t['statistic'])
        rec['p'] = dict(boot=float(t['p_value']), chibar=float(t['p_value_chibar']))
        rec['null_draws'] = [None if not np.isfinite(v) else float(v) for v in m.random_effect_test_['null_draws']]
        rec['seconds'] = dict(boot=time.time() - t0)
        if c['s2b'] == 0:
            t1 = time.time()
            tw = m.test_random_effect(X, y, g, B=B, random_state=70000 + rep, warm_start=True)
            rec['p']['boot_warm'] = float(tw['p_value'])
            rec['seconds']['boot_warm'] = time.time() - t1
    mode = 'intercepts' if c['family'] == 'gaussian' else 'glmm'
    t_or, _ = lr_statistic(mode, c['family'], [g], [c['q']], y, f, 0)
    rec['oracle_statistic'] = float(t_or)
    rec['p']['oracle'] = chibar_p(t_or)
    if c['family'] == 'gaussian':
        t_lin = linear_lrt(X, y, g)
        rec['linear_statistic'] = float(t_lin)
        rec['p']['linear'] = chibar_p(t_lin)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as fh:
        json.dump(rec, fh)
    os.replace(path + '.tmp', path)
    return 'ok %.0fs' % sum(rec['seconds'].values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='+', default=list(cells()))
    ap.add_argument('--rep-start', type=int, default=0)
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--B', type=int, default=99)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    tasks = [(c, r) for r in range(a.rep_start, a.reps) for c in a.cells][a.shard::a.nshards]
    for c, r in tasks:
        try:
            print(c, r, one(c, r, a.B, a.out), flush=True)
        except Exception as e:  # noqa: BLE001
            print('FAILED', c, r, repr(e), flush=True)


if __name__ == '__main__':
    main()
