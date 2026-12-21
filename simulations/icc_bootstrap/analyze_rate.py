"""Convergence rate of the LMMNN variance-component estimators, and variance
corrections for subsampling that do not assume a 1/n rate.

Model: Var(theta_n) = T(n) = C n^(-2 beta) (data and training noise together).
A subsample of m of the n subjects, drawn without replacement and refit with a
new seed, has conditional variance about

    v_m = T(m) - T(n) + s_n          (s_n: seed-to-seed variance on the full data)

because the data part of T(n) is shared with the full-sample estimate while the
training-noise part is redrawn. Delete-d jackknife scaling is the beta = 1/2,
s_n = 0 special case: V = v_m * m / (n - m).

Writes results/rate_summary.md.
"""
import glob
import os
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from analyze import RES, fmt, load

TARGETS = [('refit', 1, 's2b (refit)'), ('mid_val', 0, 's2e (midpoint)'), ('mid_val', 2, 'ICC (midpoint)')]
Z = 1.959963984540054


def oracle_rate(rows, est, k, n_boot=2000, seed=0):
    by_n = {}
    for r in rows:
        by_n.setdefault(r['n_subj'], []).append(r['est'][est][k])
    ns = np.array(sorted(by_n))
    vals = [np.array(by_n[n]) for n in ns]

    def slope(vs):
        lv = np.log([v.var(ddof=1) for v in vs])
        return np.polyfit(np.log(ns), lv, 1)

    b, a = slope(vals)
    rng = np.random.default_rng(seed)
    bs = [slope([v[rng.integers(0, v.size, v.size)] for v in vals])[0] for _ in range(n_boot)]
    return dict(ns=ns, var=[v.var(ddof=1) for v in vals], mean=[v.mean() for v in vals],
                beta=-b / 2, beta_ci=tuple(-np.quantile(bs, [0.975, 0.025]) / 2), a=a)


def fit_rate(ms, vm, n, s_n=0.0):
    """Fit v_m = C (m^-2b - n^-2b) + s_n on the log scale; return (C, beta)."""
    vm = np.maximum(np.asarray(vm) - s_n, 1e-12)
    ms = np.asarray(ms, float)

    def resid(p):
        C, beta = np.exp(p[0]), p[1]
        return np.log(C * (ms ** (-2 * beta) - n ** (-2 * beta))) - np.log(vm)

    best = None
    for b0 in (0.25, 0.5, 0.75):
        C0 = vm[0] / (ms[0] ** (-2 * b0) - n ** (-2 * b0))
        r = least_squares(resid, [np.log(C0), b0], bounds=([-50, 0.02], [50, 3.0]))
        if best is None or r.cost < best.cost:
            best = r
    return np.exp(best.x[0]), best.x[1]


def main():
    orc = load('oracle')
    rs = {(r['scenario'], r['rep']): r for r in load('ratesub')}
    sb = {(r['scenario'], r['rep']): r for r in load('subboot')}
    fb = {(r['scenario'], r['rep']): r for r in load('fullboot')}
    keys = sorted(set(rs) & set(sb) & set(fb))
    lines = ['# Convergence rate and rate-aware subsampling variance\n',
             'Nonlinear scenario. Oracle: %d datasets at each n in %s. Subsampling: %d datasets, '
             'B = 100 subsamples at m = 50, 100, 150 of n = 200 subjects.\n'
             % (len(orc) // 4, sorted({r['n_subj'] for r in orc}), len(keys))]

    # ---------------------------------------------------------------- oracle
    lines.append('## Oracle rate: Var(estimate) across datasets vs number of subjects\n')
    orates, otab = {}, {}
    for est, k, lab in TARGETS:
        o = oracle_rate(orc, est, k)
        orates[lab] = o
        row = {'beta (Var ~ n^-2beta)': o['beta'], 'beta 95% CI lo': o['beta_ci'][0],
               'beta 95% CI hi': o['beta_ci'][1]}
        for n_, v, mu in zip(o['ns'], o['var'], o['mean']):
            row['Var n=%d (x1e-4)' % n_] = v * 1e4
            row['mean n=%d' % n_] = mu
        otab[lab] = row
    lines.append(fmt(pd.DataFrame(otab)) + '\n')
    lines.append('beta = 0.5 is the parametric (1/n) rate that delete-d and bootstrap scaling assume.\n')

    # --------------------------------------------------------- corrections
    lines.append('## Variance corrections at n = 200, per dataset\n')
    tabs, cover, betas = {}, {}, {}
    for est, k, lab in TARGETS:
        truth_var = dict(zip(orates[lab]['ns'], orates[lab]['var']))[200]
        tru = None
        V = {m: [] for m in ['full bootstrap', 'delete-d m=50', 'delete-d m=100', 'delete-d m=150',
                             'rate fit', 'rate fit + seed term', 'oracle beta']}
        cov = {m: [] for m in V}
        bfit = []
        for key in keys:
            r, h, f = rs[key], sb[key], fb[key]
            if tru is None:
                s2b, s2e = r['truth']['s2b'], r['truth']['s2e']
                tru = (s2e, s2b, s2b / (s2b + s2e))[k]
            n = r['n']
            theta = f['est'][est][k]
            vm = {50: r['sub'][50][est][:, k].var(ddof=1), 100: h['boot'][est][:, k].var(ddof=1),
                  150: r['sub'][150][est][:, k].var(ddof=1)}
            bias = h['boot'][est][:, k].mean() - theta  # half-sample bias, 1/n scaling
            s_n = r['seeds_full'][est][:, k].var(ddof=1)
            ms = [50, 100, 150]
            C, beta = fit_rate(ms, [vm[m] for m in ms], n)
            Cs, betas_ = fit_rate(ms, [vm[m] for m in ms], n, s_n)
            bfit.append(beta)
            bo = orates[lab]['beta']
            ests = {
                'full bootstrap': f['boot'][est][:, k].var(ddof=1),
                'delete-d m=50': vm[50] * 50 / (n - 50),
                'delete-d m=100': vm[100] * 100 / (n - 100),
                'delete-d m=150': vm[150] * 150 / (n - 150),
                'rate fit': C * n ** (-2 * beta),
                'rate fit + seed term': Cs * n ** (-2 * betas_),
                'oracle beta': np.mean([vm[m] * n ** (-2 * bo) / (m ** (-2 * bo) - n ** (-2 * bo)) for m in ms]),
            }
            for m_, v in ests.items():
                V[m_].append(v)
                cov[m_].append(abs(theta - bias - tru) <= Z * np.sqrt(max(v, 0)))
        tabs[lab] = {m_: np.sqrt(np.mean(v) / truth_var) for m_, v in V.items()}
        cover[lab] = {m_: np.mean(c) for m_, c in cov.items()}
        betas[lab] = np.quantile(bfit, [0.25, 0.5, 0.75])
    lines.append('SD ratio: sqrt(mean estimated variance / oracle Var at n = 200); 1 = calibrated.\n')
    lines.append(fmt(pd.DataFrame(tabs)) + '\n')
    lines.append('Coverage of theta - bias +/- 1.96 sqrt(V), bias from the m = 100 subsamples (nominal 0.95):\n')
    lines.append(fmt(pd.DataFrame(cover)) + '\n')
    lines.append('Per-dataset fitted beta (quartiles): ' + '; '.join(
        '%s %.2f / %.2f / %.2f (oracle %.2f)' % (lab, *betas[lab], orates[lab]['beta']) for lab in betas) + '\n')
    out = os.path.join(RES, 'rate_summary.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
