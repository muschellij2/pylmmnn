"""Summarise results_gpboost/ (run_gpboost.py) into results_gpboost/summary.md.

Per scenario: mean, RMSE and Wald coverage (GPBoost's standard errors, log scale) of
s2e and s2b, the ICC point estimate, and the boosted mean's error in recovering g. Truth:
the generating values, as in results/summary.md, whose linear-LMM and LMMNN rows come
from the same datasets.
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_sim import SCENARIOS  # noqa: E402

LABEL = {'linear': 'linear functional LMM (GPModel, ML)', 'gpboost': 'GPBoost, tuned boosting'}


def main(res=os.path.join(HERE, 'results_gpboost')):
    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(res, '*.json')))]
    lines = ['# S4 comparator: GPBoost on the raw curves', '',
             'Same datasets as results/summary.md (run_sim.py points; 200 subjects x 10 days). '
             'cover = coverage of nominal 95% log-scale Wald intervals from GPBoost\'s standard '
             'errors; GPBoost gives no ICC interval. f MSE: in-sample error of the boosted mean '
             'against the true g.', '']
    for name, cfg in SCENARIOS.items():
        R = [r for r in recs if r['scenario'] == name]
        if not R:
            continue
        t = {'residual': cfg['s2e'], 'group0': cfg['s2b']}
        ticc = cfg['s2b'] / (cfg['s2b'] + cfg['s2e'])
        lines += ['## Scenario `%s` (truth s2e = %.2f, s2b = %.2f, ICC = %.3f; %d datasets)'
                  % (name, cfg['s2e'], cfg['s2b'], ticc, len(R)), '',
                  '|  | mean s2e | mean s2b | mean ICC | RMSE s2e | RMSE s2b | RMSE ICC | cover s2e | cover s2b | f MSE |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for m in ('linear', 'gpboost'):
            e = {k: np.array([r[m][k][0] for r in R]) for k in t}
            icc = e['group0'] / (e['group0'] + e['residual'])
            cov = {k: np.mean([r[m][k][2] <= t[k] <= r[m][k][3] for r in R]) for k in t}
            fm = '%.3f' % np.mean([r['gpboost_f_mse'] for r in R]) if m == 'gpboost' else ''
            lines.append('| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.2f | %.2f | %s |' % (
                LABEL[m], e['residual'].mean(), e['group0'].mean(), icc.mean(),
                np.sqrt(np.mean((e['residual'] - t['residual']) ** 2)),
                np.sqrt(np.mean((e['group0'] - t['group0']) ** 2)),
                np.sqrt(np.mean((icc - ticc) ** 2)), cov['residual'], cov['group0'], fm))
        lines.append('')
    lines.append('With s2b = 0 (null) a log-scale interval cannot cover the truth, so its s2b '
                 'coverage is 0 by construction.')
    out = os.path.join(res, 'summary.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:])
