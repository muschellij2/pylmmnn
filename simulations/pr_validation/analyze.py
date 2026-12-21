"""Summarise results/ from run.py into results/summary.md."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from run import SCEN  # noqa: E402

here = os.path.dirname(__file__)
res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'results')
rows, failed = [], []
for p in sorted(glob.glob(os.path.join(res_dir, '*.json'))):
    r = json.load(open(p))
    (failed if 'error' in r else rows).append(r)

lines = ['# Validation of the variance refit, restore_best_weights and GLMM families', '',
         '%d fits, %d failed. Truth: the generating variance. Oracle: full-data ML/Laplace refit '
         'with the true f as offset (equals lmer/glmer; glmmTMB::nbinom2 for negbin). SGD: the minibatch estimate. '
         'Refit: the package estimate. Mean (SD) over replicates.' % (len(rows) + len(failed), len(failed)), '']
for r in failed:
    lines.append('- FAILED %s: %s' % (r['path'], r['error'][:200]))


def ms(x):
    x = np.asarray(x, float)
    return '%.3f (%.3f)' % (np.nanmean(x), np.nanstd(x))


for name, sc in SCEN.items():
    R = [r for r in rows if r['scenario'] == name]
    if not R:
        continue
    lines += ['## %s: %s, qs=%s, s2b=%s%s' % (name, sc['family'], sc['qs'], sc['s2b'],
                                             ', s2e=%s' % sc['s2e'] if 's2e' in sc else ''), '']
    hdr = ['restore', 'n', 'epochs', 'best<last']
    for k in range(len(sc['qs'])):
        hdr += ['s2b%d SGD' % k, 's2b%d refit' % k, 's2b%d oracle' % k]
    if sc['family'] == 'gaussian':
        hdr += ['s2e SGD', 's2e refit', 's2e oracle']
    if sc['family'] == 'negbin':
        hdr += ['theta SGD', 'theta refit', 'theta oracle']
    hdr += ['RE cor', 'f MSE (test X)', 'test loss RE', 'test loss no RE']
    lines += ['| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)]
    by = {}
    for restore in (True, False):
        S = [r for r in R if r['restore'] == restore]
        by[restore] = {(r['rep']): r for r in S}
        if not S:
            continue
        row = [str(restore), str(len(S)), '%.1f' % np.mean([r['n_epochs'] for r in S]),
               '%.0f%%' % (100 * np.mean([r['best_epoch'] < r['n_epochs'] for r in S]))]
        for k in range(len(sc['qs'])):
            row += [ms([r['s2b_sgd'][k] for r in S]), ms([r['s2b_refit'][k] for r in S]),
                    ms([r['s2b_oracle'][k] for r in S])]
        if sc['family'] == 'gaussian':
            row += [ms([r['s2e_sgd'] for r in S]), ms([r['s2e_refit'] for r in S]),
                    ms([r['s2e_oracle'] for r in S])]
        if sc['family'] == 'negbin':
            row += [ms([r['theta_%s' % e] for r in S]) for e in ('sgd', 'refit', 'oracle')]
        row += [ms([np.mean(r['re_cor']) for r in S]), ms([r['f_mse'] for r in S]),
                ms([r['test_loss_re'] for r in S]), ms([r['test_loss_nore'] for r in S])]
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.append('')
    # paired comparisons and errors
    reps = sorted(set(by[True]) & set(by[False]))
    if reps:
        def paired(key, fn=lambda v: v):
            d = np.array([fn(by[True][i][key]) - fn(by[False][i][key]) for i in reps], float)
            return '%+.4f (SE %.4f)' % (d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
        lines.append('Paired restore=True minus False (%d reps): test loss RE %s; f MSE %s.'
                     % (len(reps), paired('test_loss_re'), paired('f_mse')))
    for restore in (True, False):
        S = [r for r in R if r['restore'] == restore]
        if not S:
            continue
        parts = []
        for k, s2 in enumerate(sc['s2b']):
            for est in ('sgd', 'refit', 'oracle'):
                v = np.array([r['s2b_%s' % est][k] for r in S])
                parts.append('s2b%d %s bias %+.3f RMSE %.3f' % (k, est, v.mean() - s2, np.sqrt(np.mean((v - s2) ** 2))))
            v = np.array([r['s2b_refit'][k] - r['s2b_oracle'][k] for r in S])
            parts.append('s2b%d refit-oracle %+.3f (SD %.3f)' % (k, v.mean(), v.std()))
        if sc['family'] == 'gaussian':
            for est in ('sgd', 'refit', 'oracle'):
                v = np.array([r['s2e_%s' % est] for r in S])
                parts.append('s2e %s bias %+.3f RMSE %.3f' % (est, v.mean() - sc['s2e'], np.sqrt(np.mean((v - sc['s2e']) ** 2))))
        if sc['family'] == 'negbin':
            for est in ('sgd', 'refit', 'oracle'):
                v = np.array([r['theta_%s' % est] for r in S])
                parts.append('theta %s median %.2f (truth %.1f), bias %+.3f' % (est, np.median(v), sc['theta'], v.mean() - sc['theta']))
        lines.append('')
        lines.append('restore=%s: ' % restore + '; '.join(parts) + '.')
    lines.append('')

out = os.path.join(res_dir, 'summary.md')
open(out, 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
