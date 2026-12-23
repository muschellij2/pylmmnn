"""Summaries for the NHANES application.

  python analyze.py --main DIR_WITH_fit.json --linear linear.json --plasmode PLASMODE_DIR --out summary.md

Any of --main/--linear/--plasmode may be omitted. Plasmode coverage is scored against the
generating values; an undefined interval counts as a miss (as in S3).
"""
import argparse
import glob
import json
import os

import numpy as np

Q = ['residual', 'group0', 'icc:group0']
LABEL = {'residual': 's2e', 'group0': 's2b', 'icc:group0': 'ICC'}


def days_needed(icc, r=0.8):
    return r * (1 - icc) / ((1 - r) * icc)


def main_section(fit, lin):
    L = ['## Main analysis (%d participants, %d person-days; outcome log TAC, variance %.4f)' % (
        fit['n_people'], fit['n_rows'], fit['y_var']), '',
        '| model | quantity | estimate | interval | method |', '|---|---|---|---|---|']
    if lin:
        for mdl in ('intercept_only', 'linear'):
            for k, kk in zip(('residual', 'group0', 'icc'), Q):
                r = lin[mdl][k]
                L.append('| %s LMM | %s | %.4f | %.4f – %.4f | parametric bootstrap percentile (B = 500) |' % (
                    mdl.replace('_', '-'), LABEL[kk], r['estimate'], r['lower'], r['upper']))
    w, bt = fit['seeds'][0]['wald'], fit['bootstrap']
    for k in Q:
        L.append('| LMMNN | %s | %.4f | %.4f – %.4f | Wald (f̂ as known) |' % (
            LABEL[k], w[k]['estimate'], w[k]['lower'], w[k]['upper']))
        L.append('| LMMNN | %s | %.4f | %.4f – %.4f | retraining bootstrap, normal_fb (B = %d) |' % (
            LABEL[k], bt[k]['estimate'], bt[k]['lower'], bt[k]['upper'], fit['bootstrap_info']['B']))
    cf = fit['crossfit']
    L.append('| LMMNN | s2e | %.4f | %.4f – %.4f | cross-fit minus K̂ (ml_boot; cross-fit %.4f, K̂ %.4f) |' % (
        cf['estimate'], cf['lower'], cf['upper'], cf['crossfit'], cf['K_hat']))
    sw = fit['sensitivity_wear']
    for k in Q:
        L.append('| LMMNN + wear minutes | %s | %.4f | %.4f – %.4f | retraining bootstrap, normal_fb (B = %d) |' % (
            LABEL[k], sw['bootstrap'][k]['estimate'], sw['bootstrap'][k]['lower'], sw['bootstrap'][k]['upper'],
            fit['bootstrap_info']['B'] // 2))
    est = np.array([[s['wald'][k]['estimate'] for k in Q] for s in fit['seeds']])
    L += ['', 'Seed spread (%d LMMNN fits, seeds 0–%d): %s.' % (
        len(est), len(est) - 1, '; '.join('%s %.4f–%.4f' % (LABEL[k], est[:, j].min(), est[:, j].max())
                                          for j, k in enumerate(Q)))]
    icc = {'LMMNN': bt['icc:group0']['estimate']}
    if lin:
        icc = {'intercept-only LMM': lin['intercept_only']['icc']['estimate'],
               'linear LMM': lin['linear']['icc']['estimate'], **icc}
    L.append('Days of wear for reliability 0.8 (Spearman–Brown): %s.' % '; '.join(
        '%s %.1f' % (k, days_needed(v)) for k, v in icc.items()))
    return L + ['']


def plasmode_section(d):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, '*.json')))]
    if not recs:
        return []
    tr = recs[0]['truth']
    L = ['## Plasmode (%d datasets, %d participants, %d person-days, B = %d; median %.0f min per dataset)' % (
        len(recs), recs[0]['n_people'], recs[0]['n_rows'], recs[0]['B'],
        np.median([sum(r['seconds'].values()) for r in recs]) / 60), '',
        'Truth: s2e %.4f, s2b %.4f, ICC %.4f. Undefined intervals count as misses. MC SE in parentheses.' % (
            tr['residual'], tr['group0'], tr['icc:group0']), '',
        '| quantity | method | mean estimate | coverage | median width |', '|---|---|---|---|---|']

    def row(k, name, get):
        est, hit, wid = [], [], []
        for r in recs:
            e, lo, hi = get(r)
            est.append(e)
            ok = lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi)
            hit.append(ok and lo <= tr[k] <= hi)
            if ok:
                wid.append(hi - lo)
        c = np.mean(hit)
        L.append('| %s | %s | %.4f | %.3f (%.3f) | %.4f |' % (
            LABEL[k], name, np.nanmean(est), c, np.sqrt(c * (1 - c) / len(hit)), np.median(wid) if wid else np.nan))

    for k in Q:
        row(k, 'Wald', lambda r: (r['wald'][k]['estimate'], r['wald'][k]['lower'], r['wald'][k]['upper']))
        for form, lo, hi in (('bootstrap normal_fb', 'lower', 'upper'),
                             ('bootstrap percentile', 'percentile_lower', 'percentile_upper')):
            row(k, form, lambda r: (r['bootstrap'][k]['estimate'], r['bootstrap'][k].get(lo),
                                    r['bootstrap'][k].get(hi)))
        if k == 'residual':
            row(k, 'cross-fit ml_boot', lambda r: (r['crossfit']['estimate'], r['crossfit']['lower'],
                                                   r['crossfit']['upper']))
    nf = sum(r['bootstrap_failed'] for r in recs), sum(r['crossfit_failed'] for r in recs)
    return L + ['', 'Failed refits: bootstrap %d, cross-fit replicates %d.' % nf, '']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--main')
    ap.add_argument('--linear')
    ap.add_argument('--plasmode')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    L = ['# NHANES 2011–14 application (wrist AC, daily log TAC, random intercept per participant)', '']
    if a.main:
        lin = json.load(open(a.linear)) if a.linear and os.path.exists(a.linear) else None
        L += main_section(json.load(open(os.path.join(a.main, 'fit.json'))), lin)
    if a.plasmode:
        L += plasmode_section(a.plasmode)
    open(a.out, 'w').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
