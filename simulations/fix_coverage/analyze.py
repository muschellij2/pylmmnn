"""Coverage of Wald, cross-fitted Wald and retraining parametric-bootstrap intervals.

Bootstrap intervals are formed on the transformed scale (log for variances, logit for
the ICC) and mapped back, so they stay in range:
  basic   2*g(theta_hat) - quantiles of g(theta*)
  bcnorm  g(theta_hat) - bias -/+ z * sd(g(theta*))
  pct     quantiles of g(theta*)
Writes results/summary.md.
"""
import glob, json, os, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
Z = norm.ppf(0.975)


def g(x, icc):
    x = np.asarray(x, float)
    return np.log(x / (1 - x)) if icc else np.log(x)


def ginv(y, icc):
    return 1 / (1 + np.exp(-y)) if icc else np.exp(y)


def boot_intervals(r, j):
    icc = r['names'][j].startswith('icc')
    th = g(r['theta_hat'][j], icc)
    b = np.array([bb[j] for bb in r['boot'] if bb is not None and np.isfinite(bb[j]) and bb[j] > 0], float)
    if icc:
        b = b[b < 1]
    gb = g(b, icc)
    lo_q, hi_q = np.quantile(gb, [0.025, 0.975])
    bias, sd = gb.mean() - th, gb.std(ddof=1)
    out = {'basic': (2 * th - hi_q, 2 * th - lo_q),
           'bcnorm': (th - bias - Z * sd, th - bias + Z * sd),
           'pct': (lo_q, hi_q)}
    return {k: tuple(ginv(np.array(v), icc)) for k, v in out.items()}, ginv(th - bias, icc), len(b)


def main(res=os.path.join(HERE, 'results')):
    data = {}
    for f in sorted(glob.glob(os.path.join(res, '*', '*.json'))):
        r = json.load(open(f))
        data.setdefault(r['cell'], []).append(r)
    lines = ['# Remedies for Wald undercoverage with a learned f', '',
             'Nominal 95%%. Target = attainable value (true value for simulated cells). '
             'Coverage with Monte Carlo SE; mean interval width; "est" = mean point estimate '
             '(bootstrap bias-corrected for bcnorm).', '']
    for cell, recs in sorted(data.items()):
        names, tgt = recs[0]['names'], recs[0]['targets']
        nb = []
        lines += ['## %s (%d datasets, B=%d, K=%d)' % (cell, len(recs), recs[0]['B'], recs[0]['K']), '',
                  '| quantity | target | method | est | coverage (MCSE) | width |', '|---|---|---|---|---|---|']
        for j, nm in enumerate(names):
            t = tgt[j]
            rows = {m: [] for m in ('wald', 'crossfit', 'basic', 'bcnorm', 'pct')}
            for r in recs:
                for m in ('wald', 'crossfit'):
                    e, se, lo, hi = r[m][nm]
                    rows[m].append((e, lo, hi))
                iv, bc, n = boot_intervals(r, j)
                nb.append(n)
                for m in ('basic', 'bcnorm', 'pct'):
                    e = bc if m == 'bcnorm' else r['theta_hat'][j]
                    rows[m].append((e, iv[m][0], iv[m][1]))
            for m, v in rows.items():
                v = np.array(v, float)
                ok = np.isfinite(v[:, 1]) & np.isfinite(v[:, 2])
                c = np.mean((v[ok, 1] <= t) & (t <= v[ok, 2]))
                lines.append('| %s | %.3f | %s | %.3f | %.2f (%.2f) | %.3f |' % (
                    nm, t, m, np.nanmean(v[:, 0]), c, np.sqrt(c * (1 - c) / ok.sum()),
                    np.mean(v[ok, 2] - v[ok, 1])))
        lines += ['', 'usable bootstrap replicates per dataset: min %d, median %d' % (min(nb), np.median(nb)), '']
    open(os.path.join(res, 'summary.md'), 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:])
