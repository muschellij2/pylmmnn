"""What an lmer (RE)ML fit adds: last-layer REML and the parametric bootstrap
from the offset-LMM fit (lme4 simulate()), judged against the oracle variance
at n = 200. Writes results/lmer_summary.md.

    python simulations/icc_bootstrap/analyze_lmer.py
"""
import glob
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
TARGETS = [('refit', 1, 's2b (refit)'), ('mid_val', 0, 's2e (midpoint)'), ('mid_val', 2, 'ICC (midpoint)')]
TRUTH = (1.0, 0.25, 0.2)


def load(stage, pat='*.pkl'):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, stage, pat))):
        with open(f, 'rb') as fh:
            out.append(pickle.load(fh))
    return out


def md(rows, cols, fmt='%.3f'):
    lines = ['|  | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for name, vals in rows:
        lines.append('| %s | ' % name + ' | '.join(v if isinstance(v, str) else fmt % v for v in vals) + ' |')
    return '\n'.join(lines)


def oracle_var():
    orc = load('oracle', 'nonlinear_n200_*.pkl')
    return {lab: np.var([o['est'][k][j] for o in orc], ddof=1) for k, j, lab in TARGETS}, len(orc), orc


def section_lastlayer(orc):
    ll = load('lastlayer', 'nonlinear_*.pkl')
    if not ll:
        return '## Last-layer REML\n\nNo results yet.\n'
    by_rep = {o['rep']: o for o in orc}
    same = [abs(r['est']['refit'][1] - by_rep[r['rep']]['est']['refit'][1]) < 1e-6
            for r in ll if r['rep'] in by_rep]
    keys = [('refit', 'ML refit, f fixed'), ('mid_val', 'midpoint (s2e)'),
            ('lastlayer_ml', 'last-layer ML'), ('lastlayer', 'last-layer REML')]
    rows = []
    for k, lab in keys:
        v = np.array([r['est'][k] for r in ll])
        rows.append((lab, ['%.3f (%.3f)' % (v[:, j].mean(), v[:, j].std(ddof=1)) for j in range(3)]))
    p = np.array([r['p'] for r in ll])
    gap = np.array([r['est']['lastlayer'][0] - r['est']['lastlayer_ml'][0] for r in ll])
    mid_gap = np.array([r['est']['mid_val'][0] - r['est']['refit'][0] for r in ll])
    txt = ['## Last-layer REML: lmer(y ~ H + (1|subject)), H = last hidden layer',
           '',
           '%d datasets (n = 200), paired with the oracle datasets (refit identical in %d of %d).'
           % (len(ll), sum(same), len(same)),
           'Truth: s2e = 1, s2b = 0.25, ICC = 0.2. Mean (SD across datasets).', '',
           md(rows, ['s2e', 's2b', 'ICC']), '',
           'Active last-layer features: median %d (range %d-%d). REML minus ML s2e: mean %.4f; '
           'midpoint minus refit s2e: mean %.4f, so REML removes %.0f%% of the gap the midpoint closes.'
           % (np.median(p), p.min(), p.max(), gap.mean(), mid_gap.mean(), 100 * gap.mean() / mid_gap.mean()), '']
    return '\n'.join(txt)


def section_parboot(ovar, n_orc):
    pb = load('parboot')
    if not pb:
        return '## Parametric bootstrap\n\nNo results yet.\n'
    rows_sd, rows_cov, rows_bias = [], [], []
    sd, cov = {}, {k: {} for k in ('percentile', 'basic', 'normal, bias-corrected')}
    for k, j, lab in TARGETS:
        th = np.array([r['est'][k][j] for r in pb])
        bs = [r['boot'][k][:, j] for r in pb]
        gen = np.array([(r['gen']['s2e'], r['gen']['s2b'],
                         r['gen']['s2b'] / (r['gen']['s2b'] + r['gen']['s2e']))[j] for r in pb])
        v = np.array([np.var(b, ddof=1) for b in bs])
        sd[lab] = np.sqrt(v.mean() / ovar[lab])
        lo = np.array([np.quantile(b, 0.025) for b in bs])
        hi = np.array([np.quantile(b, 0.975) for b in bs])
        bias = np.array([b.mean() for b in bs]) - gen
        t = TRUTH[j]
        cov['percentile'][lab] = np.mean((lo <= t) & (t <= hi))
        cov['basic'][lab] = np.mean((2 * th - hi <= t) & (t <= 2 * th - lo))
        cov['normal, bias-corrected'][lab] = np.mean(np.abs(th - bias - t) <= 1.96 * np.sqrt(v))
        rows_bias.append((lab, ['%.3f' % (th.mean() - t), '%.3f' % bias.mean(),
                                '%.3f' % (th - bias).mean()]))
    labs = [t[2] for t in TARGETS]
    txt = ['## Parametric bootstrap from the offset-LMM fit (retrain at the same n)', '',
           '%d datasets, B = %d. Generator: f_hat, s2b = refit, s2e = midpoint.' % (len(pb), pb[0]['boot']['refit'].shape[0]),
           'SD ratio = sqrt(mean bootstrap variance / oracle Var at n = 200, %d datasets); 1 = calibrated.' % n_orc, '',
           md([('SD ratio', [sd[l] for l in labs])], labs), '',
           'Coverage of the truth (nominal 0.95):', '',
           md([(m, [cov[m][l] for l in labs]) for m in cov], labs), '',
           'Bias: actual (estimate - truth), parametric-bootstrap estimate (mean* - generator), and the bias-corrected mean:', '',
           md(rows_bias, ['actual bias', 'bootstrap bias', 'corrected mean'], '%s'), '']
    return '\n'.join(txt)


LL_TARGETS = [('refit', 1, 's2b refit'), ('lastlayer', 1, 's2b last-layer'), ('mid_val', 0, 's2e midpoint'),
              ('mid_val', 2, 'ICC midpoint'), ('ll_mid', 2, 'ICC last-layer + midpoint')]
SCEN_TRUTH = {'nonlinear': (1.0, 0.25), 'linear': (1.0, 0.25), 'null': (1.0, 0.0)}


def _ll_mid(e):
    s2e, s2b = e['mid_val'][0], e['lastlayer'][1]
    return (s2e, s2b, s2b / (s2b + s2e))


def section_parboot_ll():
    txt = ['## Parametric bootstrap with the last-layer generator, by scenario', '',
           'Generator: [1, H] beta_hat from last-layer REML, s2b from last-layer REML, s2e midpoint. '
           'Retrain at n = 200. Oracle: 60 fresh datasets per scenario (lastlayer stage). '
           'Coverage: basic / bias-corrected normal / percentile (nominal 0.95).', '']
    labs = [t[2] for t in LL_TARGETS]
    for scen, (t_e, t_b) in SCEN_TRUTH.items():
        pb = load('parboot_ll', scen + '_*.pkl')
        orc = load('lastlayer', scen + '_*.pkl')
        if not pb or not orc:
            txt += ['### %s: no results yet' % scen, '']
            continue
        for o in orc:
            o['est'].setdefault('ll_mid', _ll_mid(o['est']))
        truth = (t_e, t_b, t_b / (t_b + t_e))
        rows = {r: [] for r in ('mean (oracle)', 'oracle SD', 'SD ratio', 'actual bias', 'bootstrap bias',
                                'corrected mean', 'coverage basic', 'coverage bc-normal', 'coverage percentile')}
        for k, j, lab in LL_TARGETS:
            ov = np.array([o['est'][k][j] for o in orc])
            th = np.array([r['est'][k][j] for r in pb])
            bs = [r['boot'][k][:, j] for r in pb]
            gen = np.array([(r['gen']['s2e'], r['gen']['s2b'],
                             r['gen']['s2b'] / (r['gen']['s2b'] + r['gen']['s2e']))[j] for r in pb])
            v = np.array([np.var(b, ddof=1) for b in bs])
            lo = np.array([np.quantile(b, 0.025) for b in bs])
            hi = np.array([np.quantile(b, 0.975) for b in bs])
            bias = np.array([b.mean() for b in bs]) - gen
            t = truth[j]
            rows['mean (oracle)'].append(ov.mean())
            rows['oracle SD'].append(ov.std(ddof=1))
            rows['SD ratio'].append(np.sqrt(v.mean()) / ov.std(ddof=1))
            rows['actual bias'].append(th.mean() - t)
            rows['bootstrap bias'].append(bias.mean())
            rows['corrected mean'].append((th - bias).mean())
            rows['coverage basic'].append(np.mean((2 * th - hi <= t) & (t <= 2 * th - lo)))
            rows['coverage bc-normal'].append(np.mean(np.abs(th - bias - t) <= 1.96 * np.sqrt(v)))
            rows['coverage percentile'].append(np.mean((lo <= t) & (t <= hi)))
        txt += ['### %s (truth s2e = %g, s2b = %g; %d datasets, B = %d; oracle %d)'
                % (scen, t_e, t_b, len(pb), pb[0]['boot']['refit'].shape[0], len(orc)), '',
                md(list(rows.items()), labs), '']
    return '\n'.join(txt)


def main():
    ovar, n_orc, orc = oracle_var()
    out = ('# What an lmer fit adds\n\nNonlinear scenario unless stated.\n\n' + section_lastlayer(orc) + '\n'
           + section_parboot(ovar, n_orc) + '\n' + section_parboot_ll())
    with open(os.path.join(RES, 'lmer_summary.md'), 'w') as fh:
        fh.write(out)
    print(out)


if __name__ == '__main__':
    main()
