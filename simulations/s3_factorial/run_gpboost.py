"""S3 comparators from GPBoost on the same datasets as run_lmmnn.py (Gaussian cells only:
GPBoost reports standard errors of the covariance parameters only for Gaussian data).

  gpboost   tree boosting + grouped random effects, tuned as in the benchmark (grid over
            learning_rate {0.05, 0.1} x num_leaves {4, 16} x min_data_in_leaf {5, 20},
            rounds by early stopping on one 80/20 split), then get_cov_pars(std_err=True)
  linear    GPModel with linear fixed effects [1, X]: the classical LMM (misspecified mean)

Intervals: log-scale Wald, est * exp(-/+ z se / est), as for LMMNN. GPBoost gives no
covariance between the parameters, so no ICC interval is formed.

Usage: run_gpboost.py --cells ... --reps 200 [--nshards N --shard i]
Results: <out>/<cell>/<rep>.json, resumable.
"""
import argparse, json, os, sys, time
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import design  # noqa: E402

Z95 = 1.959963984540054
GRID = {'learning_rate': [0.05, 0.1], 'num_leaves': [4, 16], 'min_data_in_leaf': [5, 20],
        'max_depth': [-1]}
BASE = {'verbose': -1, 'num_threads': 1}


def rows(cov, names):
    vals, ses = cov.loc['Param.'].values, cov.loc['Std. err.'].values
    out, k = {}, 0
    for col, v, s in zip(cov.columns, vals, ses):
        key = 'residual' if col in ('Error_term', 'Error_var') else 'group%d' % k
        if key != 'residual':
            k += 1
        v, s = float(v), float(s)
        lo, hi = (v * np.exp(-Z95 * s / v), v * np.exp(Z95 * s / v)) if v > 0 and np.isfinite(s) else (np.nan, np.nan)
        out[key] = [v, s, lo, hi]
    return {k: out[k] for k in names if k in out}


def one(cell, rep, out_dir):
    import gpboost as gpb
    path = os.path.join(out_dir, cell, '%03d.json' % rep)
    if os.path.exists(path):
        return 'skip'
    c = design.cells()[cell]
    nm = [k for k in design.names(c) if not k.startswith('icc')]
    tr, tg = design.truth(c)
    X, y, groups, f = design.simulate(c, np.random.default_rng(10000 + rep))
    G = np.asarray(groups)
    G = G if G.ndim == 2 else G[:, None]
    rec = dict(cell=cell, rep=rep, names=nm, truth=tr, targets=tg)
    t0 = time.time()
    # linear LMM
    Xi = np.column_stack([np.ones(len(X)), X])
    gm = gpb.GPModel(group_data=G, likelihood='gaussian')
    gm.fit(y=y, X=Xi)
    rec['linear'] = rows(gm.get_cov_pars(std_err=True), nm)
    # tuned boosting
    perm = np.random.default_rng(1000 + rep).permutation(len(y))
    cut = int(0.8 * len(y))
    gm = gpb.GPModel(group_data=G, likelihood='gaussian')
    opt = gpb.grid_search_tune_parameters(param_grid=GRID, params=dict(BASE), train_set=gpb.Dataset(X, y),
                                          gp_model=gm, folds=[(perm[:cut], perm[cut:])],
                                          num_boost_round=1000, early_stopping_rounds=20,
                                          verbose_eval=0, metric='mse', seed=4)
    best = dict(BASE); best.update(opt['best_params'])
    gm = gpb.GPModel(group_data=G, likelihood='gaussian')
    gpb.train(params=best, train_set=gpb.Dataset(X, y), gp_model=gm, num_boost_round=int(opt['best_iter']))
    rec['gpboost'] = rows(gm.get_cov_pars(std_err=True), nm)
    rec['gpboost_params'] = {k: (v.item() if hasattr(v, 'item') else v) for k, v in opt['best_params'].items()}
    rec['gpboost_iter'] = int(opt['best_iter'])
    rec['seconds'] = time.time() - t0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as fh:
        json.dump(rec, fh)
    os.replace(path + '.tmp', path)
    return 'ok %.0fs' % rec['seconds']


def main():
    ap = argparse.ArgumentParser()
    gauss = [k for k, c in design.cells().items() if c['family'] == 'gaussian']
    ap.add_argument('--cells', nargs='+', default=gauss)
    ap.add_argument('--rep-start', type=int, default=0)
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--out', default=os.path.join(HERE, 'results_gpboost'))
    a = ap.parse_args()
    bad = [k for k in a.cells if design.cells()[k]['family'] != 'gaussian']
    if bad:
        raise SystemExit('GPBoost SEs are Gaussian only; drop %s' % bad)
    tasks = [(c, r) for r in range(a.rep_start, a.reps) for c in a.cells][a.shard::a.nshards]
    for c, r in tasks:
        try:
            print(c, r, one(c, r, a.out), flush=True)
        except Exception as e:  # noqa: BLE001
            print('FAILED', c, r, repr(e), flush=True)


if __name__ == '__main__':
    main()
