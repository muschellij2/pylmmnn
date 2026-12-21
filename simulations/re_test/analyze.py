"""Rejection rates of the s2b = 0 tests (run.py results) -> results/summary.md.

Size where s2b = 0, power otherwise; Monte Carlo SE in parentheses. With B = 99 null
refits the bootstrap p-value is a multiple of 1/(n_boot + 1).
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import cells  # noqa: E402

METHODS = ['boot', 'boot_warm', 'chibar', 'oracle', 'linear']
LABEL = dict(boot='bootstrap (retrain)', boot_warm='bootstrap (warm start)', chibar='chi-bar, f known',
             oracle='chi-bar at the true f', linear='linear LMM, chi-bar')


def main(res=os.path.join(HERE, 'results')):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(res, '*', '*.json')))]
    lines = ['# Tests of s2b = 0 with a neural-network mean', '',
             'Rejection rate at level 0.05 (and 0.01); size where s2b = 0, power otherwise. '
             'Monte Carlo SE in parentheses.', '',
             '| cell | s2b | n datasets | ' + ' | '.join(LABEL[m] for m in METHODS) + ' |',
             '|---|---|---|' + '---|' * len(METHODS)]
    for name, c in cells().items():
        R = [r for r in recs if r['cell'] == name]
        if not R:
            continue
        row = ['%s' % name, '%g' % c['s2b'], str(len(R))]
        for m in METHODS:
            p = np.array([r['p'][m] for r in R if m in r['p']])
            if not p.size:
                row.append('')
                continue
            r05, r01 = np.mean(p <= 0.05), np.mean(p <= 0.01)
            row.append('%.3f (%.3f); %.3f' % (r05, np.sqrt(r05 * (1 - r05) / p.size), r01))
        lines.append('| ' + ' | '.join(row) + ' |')
    secs = {}
    for r in recs:
        for k, v in r['seconds'].items():
            secs.setdefault((r['family'], k), []).append(v)
    lines += ['', 'Median seconds per dataset: ' + '; '.join(
        '%s %s %.0f' % (fam, k, np.median(v)) for (fam, k), v in sorted(secs.items())) + '.']
    out = os.path.join(res, 'summary.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:])
