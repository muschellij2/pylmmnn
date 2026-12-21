"""Coverage tables for S2 / S3 (run_lmmnn.py and run_gpboost.py results).

Interval methods: wald, oracle, split, crossfit (LMMNN, Wald on an offset refit);
gpboost, linear (GPBoost, Gaussian cells); and from the retraining bootstraps
(boot: parametric, cboot: cluster; pkgboot: the package's parametric bootstrap_variances,
from package_check.py) the basic, bias-corrected normal and percentile
intervals, formed on the log scale (variances, theta) or logit scale (ICCs) and mapped
back. Target: the attainable value where one is defined (actigraphy), else the
generating value.

Usage: analyze.py [results_dir] [gpboost_results_dir]   ->  <results_dir>/summary.md
"""
import glob, json, os, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
Z = norm.ppf(0.975)
WALD = ('oracle', 'wald', 'split', 'crossfit', 'gpboost', 'linear')
BOOT = ('boot', 'cboot', 'pkgboot', 'pkgboot_warm')  # pkg*: LMMNN.bootstrap_variances (package_check.py)


def g(x, icc):
    x = np.asarray(x, float)
    return np.log(x / (1 - x)) if icc else np.log(x)


def ginv(y, icc):
    return 1 / (1 + np.exp(-y)) if icc else np.exp(y)


def boot_iv(theta_hat, draws, icc):
    d = np.array([v for v in draws if v is not None and np.isfinite(v) and v > 0 and (not icc or v < 1)])
    if len(d) < 5 or not (theta_hat > 0):
        return None
    th, gb = g(theta_hat, icc), g(d, icc)
    lo, hi = np.quantile(gb, [0.025, 0.975])
    bias, sd = gb.mean() - th, gb.std(ddof=1)
    iv = {'basic': (2 * th - hi, 2 * th - lo), 'bcnorm': (th - bias - Z * sd, th - bias + Z * sd),
          'pct': (lo, hi)}
    out = {k: tuple(ginv(np.array(v), icc)) for k, v in iv.items()}
    return out, float(ginv(th - bias, icc))


def load(res):
    data = {}
    for f in sorted(glob.glob(os.path.join(res, '*', '*.json'))):
        r = json.load(open(f))
        data.setdefault(r['cell'], {})[r['rep']] = r
    return data


def intervals(r, gp):
    """{method: {quantity: (est, lo, hi)}} for one dataset."""
    out = {}
    for m in WALD:
        src = gp if m in ('gpboost', 'linear') else r
        if src and m in src:
            out[m] = {k: (v[0], v[2], v[3]) for k, v in src[m].items()}
    for bm in BOOT:
        if not r.get(bm):
            continue
        for j, k in enumerate(r['names']):
            res = boot_iv(r['theta_hat'][j], [b[j] if b else None for b in r[bm]], k.startswith('icc'))
            if res is None:
                continue
            iv, bc = res
            for t, (lo, hi) in iv.items():
                est = bc if t == 'bcnorm' else r['theta_hat'][j]
                out.setdefault('%s_%s' % (bm, t), {})[k] = (est, lo, hi)
    return out


def main(res=os.path.join(HERE, 'results'), gres=os.path.join(HERE, 'results_gpboost')):
    data, gdata = load(res), load(gres) if os.path.isdir(gres) else {}
    lines = ['# S2 / S3: interval coverage for variance components and ICCs, f learned', '',
             'Nominal 95%. cover = coverage of the target (Monte Carlo SE in parentheses); '
             'est = mean estimate (bootstrap bias-corrected for *_bcnorm); width = median width (a few near-zero variance estimates make mean widths explode). '
             'Bootstrap intervals on the log / logit scale.', '']
    key_rows = []
    for cell in sorted(data):
        reps = data[cell]
        r0 = next(iter(reps.values()))
        tgt = r0['targets'] or r0['truth']
        per = {rep: intervals(r, gdata.get(cell, {}).get(rep)) for rep, r in reps.items()}
        methods = sorted({m for v in per.values() for m in v},
                         key=lambda m: (list(WALD).index(m) if m in WALD else 10, m))
        lines += ['## %s (%d datasets, n = %d%s)' % (cell, len(reps), r0['n'],
                  ', B = %d' % r0['B'] if r0.get('boot') or r0.get('cboot') else ''), '',
                  '| quantity | target | method | n | est | cover | width |', '|---|---|---|---|---|---|---|']
        for k in r0['names']:
            t = tgt[k]
            for m in methods:
                v = np.array([per[rep][m][k] for rep in per if k in per[rep].get(m, {})], float)
                if not len(v):
                    continue
                ok = np.isfinite(v[:, 1]) & np.isfinite(v[:, 2])
                if not ok.any():
                    continue
                c = np.mean((v[ok, 1] <= t) & (t <= v[ok, 2]))
                mc = np.sqrt(c * (1 - c) / ok.sum())
                lines.append('| %s | %.3f | %s | %d | %.3f | %.2f (%.2f) | %.3f |' % (
                    k, t, m, ok.sum(), np.nanmean(v[:, 0]), c, mc, np.median(v[ok, 2] - v[ok, 1])))
                key_rows.append((cell, k, m, c, ok.sum()))
        secs = [r.get('seconds', np.nan) for r in reps.values()]
        lines += ['', 'seconds per dataset: median %.0f' % np.nanmedian(secs), '']
    # compact overview: coverage by cell x method for each quantity type
    lines += ['## Overview: coverage by cell and method', '']
    for qty in ('residual', 'group0', 'icc:group0', 'theta'):
        rows = [x for x in key_rows if x[1] == qty]
        if not rows:
            continue
        ms = sorted({x[2] for x in rows}, key=lambda m: (list(WALD).index(m) if m in WALD else 10, m))
        lines += ['### %s' % qty, '', '| cell | ' + ' | '.join(ms) + ' |', '|---' * (len(ms) + 1) + '|']
        for cell in sorted({x[0] for x in rows}):
            d = {x[2]: x[3] for x in rows if x[0] == cell}
            lines.append('| %s | ' % cell + ' | '.join('%.2f' % d[m] if m in d else '' for m in ms) + ' |')
        lines.append('')
    out = os.path.join(res, 'summary.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:])
