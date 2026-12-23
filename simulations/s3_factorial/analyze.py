"""Coverage tables for S2 / S3 (run_lmmnn.py and run_gpboost.py results).

Interval methods: wald, oracle, split, crossfit (LMMNN, Wald on an offset refit);
gpboost, linear (GPBoost, Gaussian cells); and from the retraining bootstraps
(boot: parametric, cboot: cluster; pkgboot: the package's parametric bootstrap_variances,
from package_check.py) the basic, bias-corrected normal and percentile
intervals, formed on the log scale (variances, theta) or logit scale (ICCs) and mapped
back. Also two boundary fallbacks for bcnorm, from the package's bootstrap_intervals:
bcnorm_fb (package ``normal_fb``: natural-scale percentile of all draws, zeros kept,
when the estimate is at the bound or > 2.5% of draws are; else normal) and bcnorm_fb0
(the same fallback only when the estimate itself is at the bound). Target: the
generating value, except that learned-f methods in the actigraphy cells are scored against
the attainable (pseudo-true) value, the KL projection given f*(x) = E[y | X = x]
(icc_bootstrap/pseudo_true.py). The oracle knows the true mean, so its target is
always the generating value.

Every dataset counts: an undefined interval (estimate at the bound, too few draws, a
failed fit) or one with an infinite or NaN limit is a miss, reported in ``undef``.
GPBoost and linear rows count the datasets with a GPBoost result.

Usage: analyze.py [results_dir] [gpboost_results_dir]   ->  <results_dir>/summary.md
"""
import glob, json, os, sys
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
Z = norm.ppf(0.975)
# Actigraphy pseudo-true targets from numerical integration (icc_bootstrap/pseudo_true.py,
# 10,000 subjects); the stored targets are 1.03 / 0.252 / 0.196. --exact-targets rescores
# against these instead (a sensitivity check; changes coverage by at most 0.02).
EXACT_ACTI = {'residual': 1.029, 'group0': 0.250, 'icc:group0': 0.195}
EXACT = '--exact-targets' in sys.argv
if EXACT:
    sys.argv.remove('--exact-targets')


def stored_targets(r0):
    if EXACT and r0.get('targets'):
        return dict(EXACT_ACTI)
    return r0.get('targets')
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


def fb_ivs(names, est, rows):
    """({name: (lo, hi) or None} for bcnorm_fb, same for bcnorm_fb0); see the docstring."""
    import pandas as pd
    from lmmnn.bootstrap import VAR_BOUND, bootstrap_intervals
    d = pd.DataFrame([[np.nan] * len(names) if v is None else v for v in rows], columns=names, dtype=float)
    e = pd.Series(est, index=names, dtype=float)
    out = bootstrap_intervals(e, d)
    fb, fb0 = {}, {}
    for k in names:
        if k.startswith('icc:'):
            at0 = e[k[4:]] <= VAR_BOUND if k[4:] in e else e[k] <= 0
        elif k == 'theta':
            at0 = False
        else:
            at0 = e[k] <= VAR_BOUND
        for dst, cols in ((fb, ('normal_fb_lower', 'normal_fb_upper')),
                          (fb0, ('normal_fb_lower', 'normal_fb_upper') if at0 else ('normal_lower', 'normal_upper'))):
            iv = (out.loc[k, cols[0]], out.loc[k, cols[1]])
            dst[k] = iv if np.all(np.isfinite(iv)) else None
    return fb, fb0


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
        fb, fb0 = fb_ivs(r['names'], r['theta_hat'], r[bm])
        for k in r['names']:
            for t, dct in (('bcnorm_fb', fb), ('bcnorm_fb0', fb0)):
                iv = dct[k]
                out.setdefault('%s_%s' % (bm, t), {})[k] = (
                    r['theta_hat'][r['names'].index(k)], iv[0] if iv else np.nan, iv[1] if iv else np.nan)
        for j, k in enumerate(r['names']):
            res = boot_iv(r['theta_hat'][j], [b[j] if b else None for b in r[bm]], k.startswith('icc'))
            if res is None:
                for t in ('basic', 'bcnorm', 'pct'):
                    out.setdefault('%s_%s' % (bm, t), {})[k] = (r['theta_hat'][j], np.nan, np.nan)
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
        tgt = stored_targets(r0) or r0['truth']
        per = {rep: intervals(r, gdata.get(cell, {}).get(rep)) for rep, r in reps.items()}
        methods = sorted({m for v in per.values() for m in v},
                         key=lambda m: (list(WALD).index(m) if m in WALD else 10, m))
        lines += ['## %s (%d datasets, n = %d%s)' % (cell, len(reps), r0['n'],
                  ', B = %d' % r0['B'] if r0.get('boot') or r0.get('cboot') else ''), '',
                  '| quantity | target | method | n | undef | est | cover | width |', '|---|---|---|---|---|---|---|---|']
        for k in r0['names']:
            for m in methods:
                t = r0['truth'][k] if m == 'oracle' else tgt[k]
                # denominator: every dataset that ran this method (GPBoost: has a GPBoost result)
                base = max((bm for bm in BOOT if m.startswith(bm + '_')), key=len, default=None)
                if m in ('gpboost', 'linear'):
                    pool = [rep for rep in per if gdata.get(cell, {}).get(rep)]
                elif base:
                    pool = [rep for rep in per if reps[rep].get(base)]
                else:
                    pool = [rep for rep in per if m in reps[rep]]
                if not pool:
                    continue
                v = np.array([per[rep].get(m, {}).get(k, (np.nan, np.nan, np.nan)) for rep in pool], float)
                ok = np.isfinite(v[:, 1]) & np.isfinite(v[:, 2])
                if not ok.any():
                    continue
                c = np.mean(ok & (v[:, 1] <= t) & (t <= v[:, 2]))
                mc = np.sqrt(c * (1 - c) / len(v))
                lines.append('| %s | %.3f | %s | %d | %d | %.3f | %.2f (%.2f) | %.3f |' % (
                    k, t, m, len(v), int((~ok).sum()), np.nanmean(v[:, 0]), c, mc, np.median(v[ok, 2] - v[ok, 1])))
                key_rows.append((cell, k, m, c, len(v)))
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
