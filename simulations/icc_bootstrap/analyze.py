"""Summarise simulations/icc_bootstrap/results into results/summary.md."""
import glob
import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
PARS = ['s2e', 's2b', 'icc']
LABEL = {'linear': 'linear functional LMM', 'joint': 'LMMNN SGD (best epoch)',
         'refit': 'LMMNN refit (in-sample)', 'val': 'LMMNN validation subjects',
         'mid_val': 'LMMNN midpoint (train, val)', 'crossfit': 'LMMNN 5-fold cross-fit',
         'mid_cf': 'LMMNN midpoint (refit, cross-fit)', 'p632_cf': 'LMMNN .632 (refit, cross-fit)'}
ORDER = list(LABEL)


def load(stage):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, stage, '*.pkl'))):
        with open(p, 'rb') as fh:
            out.append(pickle.load(fh))
    return out


def truth_of(r):
    s2b, s2e = r['truth']['s2b'], r['truth']['s2e']
    return dict(s2e=s2e, s2b=s2b, icc=s2b / (s2b + s2e))


def pct_ci(boot, a=0.05):
    return np.quantile(boot, a / 2, axis=0), np.quantile(boot, 1 - a / 2, axis=0)


def fmt(df):
    """Markdown table without the tabulate dependency."""
    def name(c):
        return ' '.join(map(str, c)) if isinstance(c, tuple) else str(c)
    head = '| ' + ' | '.join([''] + [name(c) for c in df.columns]) + ' |'
    sep = '|' + '---|' * (df.shape[1] + 1)
    body = ['| ' + ' | '.join([name(i)] + ['%.3f' % v for v in row]) + ' |'
            for i, row in zip(df.index, df.to_numpy(dtype=float))]
    return '\n'.join([head, sep] + body)


def summarise_points(rows):
    lines = ['## Point estimates and fixed-f bootstrap (B = 500)\n']
    recs, drecs = [], []
    for r in rows:
        tr = truth_of(r)
        for est, v in r['est'].items():
            rec = dict(scenario=r['scenario'], estimator=est)
            for k, p in enumerate(PARS):
                rec[p] = v[k]
                rec[p + '_err'] = v[k] - tr[p]
                if est in r['boot']:
                    lo, hi = pct_ci(r['boot'][est][:, k])
                    rec[p + '_cover'] = float(lo <= tr[p] <= hi)
                    rec[p + '_width'] = hi - lo
            if est in r['boot']:
                lo, _ = pct_ci(r['boot'][est][:, 1])
                rec['s2b_lo_pos'] = float(lo > 1e-4)  # CI says heterogeneity > 0
            recs.append(rec)
        # paired difference linear - NN, same resamples
        for nn in ('refit', 'crossfit'):
            for k, p in enumerate(PARS):
                d_hat = r['est']['linear'][k] - r['est'][nn][k]
                db = r['boot']['linear'][:, k] - r['boot'][nn][:, k]
                lo, hi = pct_ci(db)
                drecs.append(dict(scenario=r['scenario'], nn=nn, par=p, delta=d_hat,
                                  reject=float(lo > 0 or hi < 0), reject_pos=float(lo > 0)))
    df, dd = pd.DataFrame(recs), pd.DataFrame(drecs)
    order = [k for k in ORDER if k in set(df.estimator)]
    for sc in ['nonlinear', 'linear', 'null']:
        s = df[df.scenario == sc]
        if s.empty:
            continue
        tr = truth_of(next(r for r in rows if r['scenario'] == sc))
        lines.append('### Scenario `%s` (truth s2e = %.2f, s2b = %.2f, ICC = %.3f; %d datasets)\n'
                     % (sc, tr['s2e'], tr['s2b'], tr['icc'], s.shape[0] // s.estimator.nunique()))
        g = s.groupby('estimator')
        tab = pd.DataFrame({'mean s2e': g.s2e.mean(), 'mean s2b': g.s2b.mean(), 'mean ICC': g.icc.mean(),
                            'RMSE s2e': g.s2e_err.apply(lambda e: np.sqrt(np.mean(e ** 2))),
                            'RMSE s2b': g.s2b_err.apply(lambda e: np.sqrt(np.mean(e ** 2))),
                            'RMSE ICC': g.icc_err.apply(lambda e: np.sqrt(np.mean(e ** 2))),
                            'cover s2e': g.s2e_cover.mean(), 'cover s2b': g.s2b_cover.mean(),
                            'cover ICC': g.icc_cover.mean(), 'CI lo(s2b)>0': g.s2b_lo_pos.mean()})
        tab = tab.reindex(order).rename(index=LABEL)
        lines.append(fmt(tab) + '\n')
        t2 = dd[dd.scenario == sc].groupby(['nn', 'par']).agg(mean_delta=('delta', 'mean'),
                                                              reject=('reject', 'mean'),
                                                              reject_pos=('reject_pos', 'mean'))
        lines.append('Linear minus LMMNN, paired bootstrap 95% CI: mean difference, and how often '
                     'the CI excludes 0 (`reject`) or lies above 0 (`reject_pos`):\n')
        lines.append(fmt(t2.unstack('par').swaplevel(axis=1).sort_index(axis=1)) + '\n')
    return lines, df


def summarise_fullboot(rows, title='Full cluster bootstrap (network retrained on every resample)'):
    """Intervals per dataset: percentile, basic (2 theta - q), and bias-corrected
    normal (theta - bias* +/- 1.96 sd*). For half-sampling with m = n/2 these
    need no rescaling (see run_sim.task_subboot). Also the calibration ratio of
    the mean resampling SD to the Monte Carlo SD of the estimate across datasets."""
    lines = ['## %s\n' % title]
    recs = []
    for r in rows:
        tr = truth_of(r)
        for est, v in r['est'].items():
            bt = r['boot'][est]
            rec = dict(scenario=r['scenario'], estimator=est)
            for k, p in enumerate(PARS):
                lo, hi = pct_ci(bt[:, k])
                rec[p + '_pct'] = float(lo <= tr[p] <= hi)
                blo, bhi = 2 * v[k] - hi, 2 * v[k] - lo  # basic bootstrap
                rec[p + '_basic'] = float(blo <= tr[p] <= bhi)
                sd, bias = bt[:, k].std(ddof=1), bt[:, k].mean() - v[k]
                rec[p + '_nbc'] = float(abs(v[k] - bias - tr[p]) <= 1.96 * sd)
                rec[p + '_width'] = hi - lo
                rec[p + '_sd'] = sd
                rec[p + '_bc'] = v[k] - bias
                rec[p] = v[k]
            recs.append(rec)
    df = pd.DataFrame(recs)
    for sc, s in df.groupby('scenario'):
        tr = truth_of(next(r for r in rows if r['scenario'] == sc))
        B = rows[0]['boot']['linear'].shape[0]
        lines.append('### Scenario `%s` (%d datasets, B = %d; truth s2e = %.2f, s2b = %.2f, ICC = %.3f)\n'
                     % (sc, s.shape[0] // s.estimator.nunique(), B, tr['s2e'], tr['s2b'], tr['icc']))
        g = s.groupby('estimator')
        cols = {}
        for p in PARS:
            cols['mean %s' % p] = g[p].mean()
            cols['bias-corr %s' % p] = g[p + '_bc'].mean()
            cols['pct cover %s' % p] = g[p + '_pct'].mean()
            cols['basic cover %s' % p] = g[p + '_basic'].mean()
            cols['normal-bc cover %s' % p] = g[p + '_nbc'].mean()
            cols['width %s' % p] = g[p + '_width'].mean()
            cols['sd ratio %s' % p] = g[p + '_sd'].mean() / g[p].std(ddof=1)
        tab = pd.DataFrame(cols).reindex([k for k in ORDER if k in set(s.estimator)]).rename(index=LABEL)
        lines.append(fmt(tab.T) + '\n')
    lines.append('`sd ratio` = mean resampling SD / SD of the estimate across datasets (1 = calibrated).\n')
    return lines, df


def summarise_seedvar(sv_rows, fb_rows, sb_rows):
    """Decompose the resampling variance into data and training-noise parts.
    Var_MC (across datasets, one seed each) = V_data + S_full.
    A resampling replicate trains on new data AND a new seed, so its variance is
    about V_data + S_design, where S_design is the seed variance on that kind of
    training set (bootstrap resample or half-sample). The prediction to check:
    mean resampling variance ~ Var_MC - S_full + S_design. The correction it
    suggests: Var* - S_design + S_full."""
    lines = ['## Training-noise (seed) variance\n',
             '%d datasets x %d seeds on each design. Variances, not SDs.\n'
             % (len(sv_rows), sv_rows[0]['seedvar']['full']['vals']['refit'].shape[0])]
    targets = [('refit', 1, 's2b (refit)'), ('mid_val', 0, 's2e (midpoint)'), ('mid_val', 2, 'ICC (midpoint)')]
    tab = {}
    for est, k, lab in targets:
        S = {d: np.mean([r['seedvar'][d]['vals'][est][:, k].var(ddof=1) for r in sv_rows]) for d in ('full', 'half', 'boot')}
        mc = np.var([r['est'][est][k] for r in fb_rows], ddof=1)
        vb = np.mean([r['boot'][est][:, k].var(ddof=1) for r in fb_rows])
        vh = np.mean([r['boot'][est][:, k].var(ddof=1) for r in sb_rows]) if sb_rows else np.nan
        tab[lab] = {
            'Var_MC (truth)': mc, 'seed var: full': S['full'], 'seed var: half': S['half'],
            'seed var: boot resample': S['boot'], 'seed share of Var_MC': S['full'] / mc,
            'full boot: observed Var*': vb, 'full boot: predicted': mc - S['full'] + S['boot'],
            'half: observed Var*': vh, 'half: predicted': mc - S['full'] + S['half'],
            'sd ratio full boot': np.sqrt(vb / mc),
            'sd ratio full boot, corrected': np.sqrt(max(vb - S['boot'] + S['full'], 1e-12) / mc),
            'sd ratio half': np.sqrt(vh / mc),
            'sd ratio half, corrected': np.sqrt(max(vh - S['half'] + S['full'], 1e-12) / mc),
        }
    ep = {d: np.mean([r['seedvar'][d]['best_epoch'].std(ddof=1) for r in sv_rows]) for d in ('full', 'half', 'boot')}
    lines.append(fmt(pd.DataFrame(tab)) + '\n')
    lines.append('Mean within-dataset SD of the best epoch across seeds: full %.1f, half %.1f, boot resample %.1f.\n'
                 % (ep['full'], ep['half'], ep['boot']))
    return lines


def main():
    lines = ['# Residual ICC diagnostic and bootstrap for LMMNN variance components\n',
             'Generated by `analyze.py`. 200 subjects x 10 days, 48-bin curves. '
             'Coverage is of nominal 95% intervals.\n']
    pts = load('points')
    if pts:
        l, df = summarise_points(pts)
        lines += l
        df.to_csv(os.path.join(RES, 'points.csv'), index=False)
    fb = load('fullboot')
    if fb:
        l, df = summarise_fullboot(fb)
        lines += l
        df.to_csv(os.path.join(RES, 'fullboot.csv'), index=False)
    sb = load('subboot')
    if sb:
        l, df = summarise_fullboot(sb, 'Half-sampling (n/2 subjects without replacement, network retrained)')
        lines += l
        df.to_csv(os.path.join(RES, 'subboot.csv'), index=False)
    sv = load('seedvar')
    if sv and fb:
        lines += summarise_seedvar(sv, fb, sb)
    with open(os.path.join(RES, 'summary.md'), 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
