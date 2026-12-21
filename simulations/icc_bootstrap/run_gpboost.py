"""S4 comparator: GPBoost on the raw activity curves, on the same datasets as run_sim.py points.

For each scenario (nonlinear / linear / null) and replicate, the dataset is the one
run_sim.py's ``points`` stage draws (same seed), so the GPBoost estimates pair with
the linear functional LMM and LMMNN rows of results/summary.md.

  gpboost   tree boosting on the 48-bin curve + a random intercept per subject, tuned
            as in S3 and the benchmark (learning_rate {0.05, 0.1} x num_leaves {4, 16}
            x min_data_in_leaf {5, 20}; rounds by early stopping on one 80/20 split),
            then get_cov_pars(std_err=True)
  linear    GPModel with fixed effects [1, X] (the linear functional LMM, by ML)

Intervals: log-scale Wald from GPBoost's standard errors, as in S3. GPBoost gives no
covariance between the parameters, so the ICC has a point estimate only.

Usage:  run_gpboost.py [--reps 40]     (needs gpboost; numpy-only otherwise)
Results: results_gpboost/<scenario>_<rep>.json, resumable; summary: analyze_gpboost.py
"""
import argparse, json, os, sys, time
import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_sim import SCENARIOS, N_SUBJ, M  # noqa: E402
from simlib import simulate  # noqa: E402


def _s3_gpboost():
    """S3's GPBoost settings (tuning grid, Wald rows), loaded by path: same file name."""
    import importlib.util
    s3 = os.path.join(os.path.dirname(HERE), 's3_factorial')
    sys.path.insert(0, s3)  # for its `import design`
    spec = importlib.util.spec_from_file_location('s3_run_gpboost', os.path.join(s3, 'run_gpboost.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.GRID, mod.BASE, mod.rows


GRID, BASE, rows = _s3_gpboost()

NAMES = ['residual', 'group0']


def one(name, rep, out_dir):
    import gpboost as gpb
    path = os.path.join(out_dir, '%s_%03d.json' % (name, rep))
    if os.path.exists(path):
        return 'skip'
    cfg = SCENARIOS[name]
    seed = 1000 * list(SCENARIOS).index(name) + rep  # as run_sim.task_points
    X, y, sid, g = simulate(N_SUBJ, M, cfg['s2b'], cfg['s2e'], cfg['scenario'], np.random.default_rng(seed))
    X = X.astype(np.float64)
    G = sid[:, None]
    rec = dict(scenario=name, rep=rep, truth=dict(s2e=cfg['s2e'], s2b=cfg['s2b']))
    t0 = time.time()
    gm = gpb.GPModel(group_data=G, likelihood='gaussian')
    gm.fit(y=y, X=np.column_stack([np.ones(len(y)), X]))
    rec['linear'] = rows(gm.get_cov_pars(std_err=True), NAMES)
    perm = np.random.default_rng(1000 + seed).permutation(len(y))
    cut = int(0.8 * len(y))
    gm = gpb.GPModel(group_data=G, likelihood='gaussian')
    opt = gpb.grid_search_tune_parameters(param_grid=GRID, params=dict(BASE), train_set=gpb.Dataset(X, y),
                                          gp_model=gm, folds=[(perm[:cut], perm[cut:])],
                                          num_boost_round=1000, early_stopping_rounds=20,
                                          verbose_eval=0, metric='mse', seed=4)
    best = dict(BASE); best.update(opt['best_params'])
    gm = gpb.GPModel(group_data=G, likelihood='gaussian')
    bst = gpb.train(params=best, train_set=gpb.Dataset(X, y), gp_model=gm, num_boost_round=int(opt['best_iter']))
    rec['gpboost'] = rows(gm.get_cov_pars(std_err=True), NAMES)
    # how well the boosted mean recovers g (in-sample, fixed-effect part only)
    f_hat = bst.predict(data=X, group_data_pred=G, predict_var=False, pred_latent=True)['fixed_effect']
    rec['gpboost_f_mse'] = float(np.mean((f_hat - g) ** 2))
    rec['gpboost_params'] = {k: (v.item() if hasattr(v, 'item') else v) for k, v in opt['best_params'].items()}
    rec['gpboost_iter'] = int(opt['best_iter'])
    rec['seconds'] = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    with open(path + '.tmp', 'w') as fh:
        json.dump(rec, fh)
    os.replace(path + '.tmp', path)
    return 'ok %.0fs' % rec['seconds']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', nargs='+', default=list(SCENARIOS))
    ap.add_argument('--reps', type=int, default=40)
    ap.add_argument('--out', default=os.path.join(HERE, 'results_gpboost'))
    a = ap.parse_args()
    for r in range(a.reps):
        for s in a.scenarios:
            try:
                print(s, r, one(s, r, a.out), flush=True)
            except Exception as e:  # noqa: BLE001
                print('FAILED', s, r, repr(e), flush=True)


if __name__ == '__main__':
    main()
