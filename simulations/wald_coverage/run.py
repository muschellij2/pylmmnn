"""Coverage of Wald intervals for variance components and the ICC when f is LEARNED.

For each dataset: fit LMMNN (defaults: restore_best_weights, within-group validation,
full-data refit) and take variance_summary() (Wald, f treated as known). On the same
data, the oracle uses the TRUE f as the offset (lmer-equivalent refit + Wald), which is
the "f known" reference. Coverage of the generating values (and, for the actigraphy
design, also of the attainable targets from icc_bootstrap/pseudo_true.py).

Cells (Gaussian unless stated; q = 100 groups; f(X) = 1.5 sin(pi x0) + x1^2 + x2 x3 - 0.5 x4):
  m in {4, 10} rows per group, s2b in {0.25, 1.0}, balanced / unbalanced sizes  (8 cells)
  binomial, m = 10, s2b = 1.0, latent ICC                                           (1 cell)
  actigraphy (simulations/icc_bootstrap/simlib.py), nonlinear, 200 x 10             (1 cell)

Usage: run.py --reps 200 --workers 3 [--cells ...]
Results: results/<cell>/<rep>.json (resumable).
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'icc_bootstrap'))


def cells():
    out = {}
    for m in (4, 10):
        for s2b in (0.25, 1.0):
            for bal in ('bal', 'unbal'):
                out['g_m%d_s%s_%s' % (m, str(s2b).replace('.', ''), bal)] = dict(kind='gauss', m=m, s2b=s2b, bal=bal)
    out['binom_m10_s1'] = dict(kind='binom', m=10, s2b=1.0, bal='bal')
    out['actigraphy'] = dict(kind='acti')
    return out


def f_true(X):
    return 1.5 * np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2 + X[:, 2] * X[:, 3] - 0.5 * X[:, 4]


def simulate(c, rng):
    q = 100
    if c['bal'] == 'bal':
        sizes = np.full(q, c['m'])
    else:  # mean m, sizes 1 .. ~3m
        sizes = 1 + rng.poisson(c['m'] - 1, q)
    g = np.repeat(np.arange(q), sizes)
    X = rng.uniform(-1, 1, (g.size, 5))
    b = rng.normal(0, np.sqrt(c['s2b']), q)
    if c['kind'] == 'gauss':
        f = f_true(X)
        y = f + b[g] + rng.normal(size=g.size)
    else:
        f = 0.8 * f_true(X) - 0.3
        y = rng.binomial(1, 1 / (1 + np.exp(-(f + b[g]))))
    return X, y, g, f


def one(args):
    cell, rep, out_dir = args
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
    from lmmnn.calc_b_hat import lmm_refit_variances, glmm_refit_variances
    from lmmnn.inference import (lmm_variance_cov, glmm_variance_cov, variance_table, icc_table,
                                 LOGISTIC_VARIANCE)
    c = cells()[cell]
    rng = np.random.default_rng(10000 + rep)
    targets = {}
    if c['kind'] == 'acti':
        from simlib import simulate as sim_acti
        X, y, g, f = sim_acti(200, 10, 0.25, 1.0, 'nonlinear', rng)
        truth = {'residual': 1.0, 'group0': 0.25, 'icc:group0': 0.2}
        targets = {'residual': 1.03, 'group0': 0.252, 'icc:group0': 0.196}  # attainable, icc_bootstrap/pseudo_true.py
        fam = 'gaussian'
    else:
        X, y, g, f = simulate(c, rng)
        fam = 'gaussian' if c['kind'] == 'gauss' else 'binomial'
        if fam == 'gaussian':
            truth = {'residual': 1.0, 'group0': c['s2b'], 'icc:group0': c['s2b'] / (c['s2b'] + 1.0)}
        else:
            truth = {'group0': c['s2b'], 'icc:group0': c['s2b'] / (c['s2b'] + LOGISTIC_VARIANCE)}
    kw = dict(mode='intercepts') if fam == 'gaussian' else dict(mode='glmm', family='binomial')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LMMNN(random_state=rep, **kw).fit(X, y, groups=g)
        s = m.variance_summary()
    learned = {k: list(map(float, s.loc[k, ['estimate', 'std_error', 'lower', 'upper']])) for k in s.index}
    # oracle: true f as offset
    if fam == 'gaussian':
        e, bb, _ = lmm_refit_variances([g], [g.max() + 1], y, f, 1.0, [1.0])
        cov, ok = lmm_variance_cov([g], [g.max() + 1], y - f, e, bb)
        theta = np.r_[e, bb]
        rows = variance_table(['residual', 'group0'], theta, cov) + icc_table(['group0'], theta, cov, None)
    else:
        bb, _ = glmm_refit_variances([g], [g.max() + 1], y, f, [1.0], family='binomial')
        cov, ok = glmm_variance_cov([g], [g.max() + 1], y, f, bb, family='binomial')
        rows = variance_table(['group0'], bb, cov) + icc_table(['group0'], bb, cov, LOGISTIC_VARIANCE)
    oracle = {r[0]: [float(v) for v in r[1:]] for r in rows}
    rec = dict(cell=cell, rep=rep, truth=truth, targets=targets, learned=learned, oracle=oracle,
               best_epoch=int(m.best_epoch_), n_epochs=int(m.n_epochs_), n=int(len(y)),
               converged=m.converged_)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(rec, fh)
    return cell, rep, 'ok'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--cells', nargs='*', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    names = a.cells or list(cells())
    # interleave cells so partial results cover every cell
    tasks = [(c, r, a.out) for r in range(a.reps) for c in names]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, t) for t in tasks]
        for i, fu in enumerate(as_completed(futs)):
            try:
                print(i, *fu.result(), flush=True)
            except Exception as e:
                print('FAILED', repr(e), flush=True)
