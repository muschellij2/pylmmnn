"""Validation study for the variance-refit / restore_best_weights and Poisson changes.

Scenarios (nonlinear f, random intercepts):
  gauss1  Gaussian, one factor   q=100, m=10, s2b=0.5, s2e=1
  gauss2  Gaussian, crossed      q=(50, 40), n=1500, s2b=(0.5, 0.3), s2e=1
  pois1   Poisson,  one factor   q=100, m=10, s2b=0.3
  pois2   Poisson,  crossed      q=(50, 40), n=1500, s2b=(0.3, 0.2)
  binom1  binomial, one factor   q=100, m=10, s2b=1.0   (regression check for #8)
  probit1 binomial (probit), one factor  q=100, m=10, s2b=0.5
  probit2 binomial (probit), crossed     q=(50, 40), n=1500, s2b=(0.5, 0.3)
  nb1     negative binomial (NB2, theta=2), one factor  q=100, m=10, s2b=0.3
  nb2     negative binomial (NB2, theta=2), crossed     q=(50, 40), n=1500, s2b=(0.3, 0.2)

Each replicate is fitted twice (restore_best_weights True / False). Recorded:
SGD (minibatch) and refit variances, an oracle refit with the true f as offset
(lmm_refit_variances / glmm_refit_variances, which equal lmer / glmer), the
correlation of predicted with true random effects, and test loss on new rows of
seen groups with and without random effects. For nb1 / nb2 also the dispersion theta
(SGD, refit and oracle); the oracle equals glmmTMB::nbinom2 with the true f as offset.

Usage: python run.py --reps 30 --workers 8 --out results
       python run.py --scenarios probit1,probit2,nb1,nb2 --reps 100 --restore true \
           --workers 4 --out results_families
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

SCEN = {
    'gauss1': dict(family='gaussian', qs=(100,), n=1000, s2b=(0.5,), s2e=1.0),
    'gauss2': dict(family='gaussian', qs=(50, 40), n=1500, s2b=(0.5, 0.3), s2e=1.0),
    'pois1': dict(family='poisson', qs=(100,), n=1000, s2b=(0.3,)),
    'pois2': dict(family='poisson', qs=(50, 40), n=1500, s2b=(0.3, 0.2)),
    'binom1': dict(family='binomial', qs=(100,), n=1000, s2b=(1.0,)),
    'probit1': dict(family='binomial_probit', qs=(100,), n=1000, s2b=(0.5,)),
    'probit2': dict(family='binomial_probit', qs=(50, 40), n=1500, s2b=(0.5, 0.3)),
    'nb1': dict(family='negbin', qs=(100,), n=1000, s2b=(0.3,), theta=2.0),
    'nb2': dict(family='negbin', qs=(50, 40), n=1500, s2b=(0.3, 0.2), theta=2.0),
}
N_TEST_PER = 3  # test rows per level of the first factor


def f_true(X, family):
    f = 1.5 * np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2 + X[:, 2] * X[:, 3] - 0.5 * X[:, 4]
    if family in ('poisson', 'negbin'):
        return 0.4 * f + 0.5   # mean count around 2
    if family == 'binomial':
        return 0.8 * f - 0.3
    if family == 'binomial_probit':
        return 0.5 * f - 0.2   # probit scale: latent residual variance 1 (vs pi^2/3)
    return f


def simulate(sc, rng):
    q1 = sc['qs'][0]
    n_tr = sc['n']
    n_te = q1 * N_TEST_PER
    n = n_tr + n_te
    X = rng.uniform(-1, 1, size=(n, 5))
    # first factor: balanced in training; test rows cover every level
    g1 = np.r_[np.repeat(np.arange(q1), n_tr // q1), np.repeat(np.arange(q1), N_TEST_PER)]
    G = [g1]
    for q in sc['qs'][1:]:
        G.append(rng.integers(0, q, size=n))
    G = np.column_stack(G)
    b = [rng.normal(0, np.sqrt(s), q) for s, q in zip(sc['s2b'], sc['qs'])]
    f = f_true(X, sc['family'])
    eta = f + sum(bk[G[:, k]] for k, bk in enumerate(b))
    if sc['family'] == 'gaussian':
        y = eta + rng.normal(0, np.sqrt(sc['s2e']), n)
    elif sc['family'] == 'poisson':
        y = rng.poisson(np.exp(eta)).astype(float)
    elif sc['family'] == 'negbin':  # NB2 as a Poisson-gamma mixture, Var = mu + mu^2 / theta
        mu = np.exp(eta)
        y = rng.poisson(rng.gamma(sc['theta'], mu / sc['theta'])).astype(float)
    elif sc['family'] == 'binomial_probit':
        from scipy.special import ndtr
        y = rng.binomial(1, ndtr(eta)).astype(float)
    else:
        y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    tr = np.arange(n) < n_tr
    return X, y, G, f, b, tr


def loss(y, mu, family):
    if family == 'gaussian':
        return float(np.mean((y - mu) ** 2))
    if family in ('poisson', 'negbin'):  # mean Poisson deviance (also for negbin)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(y > 0, y * np.log(y / mu), 0.0)
        return float(np.mean(2 * (t - (y - mu))))
    mu = np.clip(mu, 1e-12, 1 - 1e-12)  # log loss
    return float(-np.mean(y * np.log(mu) + (1 - y) * np.log(1 - mu)))


def one(name, rep, restore):
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import warnings
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from lmmnn import LMMNN
    from lmmnn.calc_b_hat import lmm_refit_variances, glmm_refit_variances

    sc = SCEN[name]
    seed = 1000 * (list(SCEN).index(name) + 1) + rep
    rng = np.random.default_rng(seed)
    X, y, G, f, b, tr = simulate(sc, rng)
    fam = sc['family']
    mode = 'intercepts' if fam == 'gaussian' else 'glmm'
    kw = dict(mode=mode, random_state=seed)
    if mode == 'glmm':
        kw['family'] = fam
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = LMMNN(restore_best_weights=restore, **kw).fit(X[tr], y[tr], groups=G[tr])
    z_list = [G[tr, k] for k in range(G.shape[1])]
    qs = list(sc['qs'])
    out = dict(scenario=name, rep=rep, restore=restore, n_epochs=m.n_epochs_, best_epoch=m.best_epoch_)
    names = list(m.sigma2_b_)
    out['s2b_sgd'] = [m.sigma2_b_minibatch_[k] for k in names]
    out['s2b_refit'] = [m.sigma2_b_[k] for k in names]
    out['gap'] = m.variance_gap_
    if fam == 'gaussian':
        out['s2e_sgd'] = m.sigma2_e_minibatch_
        out['s2e_refit'] = m.sigma2_e_
        s2e_o, s2b_o, _ = lmm_refit_variances(z_list, qs, y[tr], f[tr], 1.0, np.ones(len(qs)))
        out['s2e_oracle'], out['s2b_oracle'] = s2e_o, s2b_o.tolist()
    elif fam == 'negbin':
        s2b_o, th_o, _ = glmm_refit_variances(z_list, qs, y[tr], f[tr], np.ones(len(qs)), family=fam)
        out['s2b_oracle'] = s2b_o.tolist()
        out['theta_sgd'], out['theta_refit'], out['theta_oracle'] = m.theta_minibatch_, m.theta_, float(th_o)
    else:
        s2b_o, _ = glmm_refit_variances(z_list, qs, y[tr], f[tr], np.ones(len(qs)), family=fam)
        out['s2b_oracle'] = s2b_o.tolist()
    # random effects vs truth
    re = m.random_effects_
    cors = []
    for k, nm in enumerate(names):
        est = re[nm] if isinstance(re, dict) else re
        est = np.asarray(est.reindex(range(qs[k])).values if hasattr(est, 'reindex') else est, float).reshape(-1)
        ok = np.isfinite(est)
        cors.append(float(np.corrcoef(est[ok], b[k][:len(est)][ok])[0, 1]))
    out['re_cor'] = cors
    # f quality on training X (scale of the linear predictor)
    out['f_mse'] = float(np.mean((m._f(X[~tr]).reshape(-1) - f[~tr]) ** 2))
    te = ~tr
    mu_re = m.predict(X[te], groups=G[te])
    mu_no = m.predict(X[te], groups=G[te], include_random_effects=False)
    out['test_loss_re'] = loss(y[te], mu_re, fam)
    out['test_loss_nore'] = loss(y[te], mu_no, fam)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=30)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--scenarios', default=','.join(SCEN))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'results'))
    ap.add_argument('--restore', default='both', choices=['both', 'true', 'false'])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tasks = []
    for name in a.scenarios.split(','):
        for rep in range(a.reps):
            for restore in {'both': (True, False), 'true': (True,), 'false': (False,)}[a.restore]:
                path = os.path.join(a.out, '%s_%03d_%d.json' % (name, rep, restore))
                if not os.path.exists(path):
                    tasks.append((name, rep, restore, path))
    print('%d fits to run' % len(tasks), flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=min(a.workers, 8)) as ex:
        futs = {ex.submit(one, n, r, s): p for n, r, s, p in tasks}
        for fu in as_completed(futs):
            p = futs[fu]
            try:
                res = fu.result()
            except Exception as e:  # keep going; record the failure
                res = dict(error=repr(e), path=p)
                print('FAILED', p, e, flush=True)
            with open(p, 'w') as fh:
                json.dump(res, fh)
            done += 1
            if done % 20 == 0:
                print('%d / %d' % (done, len(tasks)), flush=True)


if __name__ == '__main__':
    main()
