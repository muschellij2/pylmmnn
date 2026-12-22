"""Coverage of the double-bootstrap (calibrated) intervals, from run.py's results.

All intervals are formed on the log scale (variances) or logit scale (ICCs) and mapped
back. With t = g(theta_hat), outer roots R*_b = g(theta*_b) - t and inner roots
R**_b = g(theta**_b) - g(theta*_b):

  boot_basic   [t - q*(0.975), t - q*(0.025)]                       (S2's basic)
  boot_bcnorm  t - mean(R*) -+ z sd(R*)                             (S2's default)
  fdb_basic    the basic interval at calibrated levels: the upper level u = F**(q*(0.975))
               and the lower level l = F**(q*(0.025)), with F** the distribution of the
               inner roots, so that in the bootstrap world the interval misses theta_hat
               2.5% of the time on each side; interval [t - q*(u), t - q*(l)]
  dbc_norm     double bias correction: centre t - 2 mean(R*) + mean(R**) (the bias of
               the bootstrap's own bias estimate removed), half-width z sd(R*)

Also reports, per quantity, the mean actual bias g(theta_hat) - g(target) and the
mean outer and inner bootstrap biases, mean(R*) and mean(R**): calibration can only
help where mean(R**) - mean(R*) tracks mean(R*) - actual bias.

Denominators: every dataset in the cell counts. A dataset whose interval for a method is
undefined (estimate on the boundary, fewer than 20 valid outer draws, or fewer than 20 valid
inner pairs for the calibrated methods) counts as a miss; the `undef` column reports how
many. Datasets with no result file are listed against the expected reps (EXPECTED_REPS).

Usage: analyze.py [results_dir] [s2_results_dir]   ->  <results_dir>/summary.md
With s2_results_dir (simulations/s3_factorial/results), also checks that the outer
draws reproduce S2's bootstrap draws.
"""
import glob, json, os, sys, warnings
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
Z = norm.ppf(0.975)
METHODS = ('boot_basic', 'boot_bcnorm', 'fdb_basic', 'dbc_norm')
EXPECTED_REPS = 100  # run.py --reps default used on JHPCE


def g(x, icc):
    x = np.asarray(x, float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log(x / (1 - x)) if icc else np.log(x)


def ginv(v, icc):
    return 1 / (1 + np.exp(-v)) if icc else np.exp(v)


def valid(x, icc):
    return np.isfinite(x) & (x > 0) & ((x < 1) if icc else True)


def intervals(th_hat, outer, inner, icc):
    """{method: (lo, hi)} on the original scale, plus the roots' means; None if too few."""
    o = np.array([np.nan if v is None else v for v in outer], float)
    i = np.array([np.nan if v is None else v for v in inner], float)
    if not (th_hat > 0 and (not icc or th_hat < 1)):
        return None
    t = g(th_hat, icc)
    vo = valid(o, icc)
    if vo.sum() < 20:
        return None
    r1 = g(o[vo], icc) - t
    pair = vo & valid(i, icc)
    r2 = g(i[pair], icc) - g(o[pair], icc)
    q = lambda p: np.quantile(r1, p)
    sd, b1 = r1.std(ddof=1), r1.mean()
    out = {'boot_basic': (t - q(0.975), t - q(0.025)),
           'boot_bcnorm': (t - b1 - Z * sd, t - b1 + Z * sd)}
    if len(r2) >= 20:
        lim = (0.5 / len(r1), 1 - 0.5 / len(r1))
        u = np.clip(np.mean(r2 <= q(0.975)), *lim)
        lo_lev = np.clip(np.mean(r2 <= q(0.025)), *lim)
        out['fdb_basic'] = (t - q(u), t - q(lo_lev))
        b2 = r2.mean()
        c = t - 2 * b1 + b2
        out['dbc_norm'] = (c - Z * sd, c + Z * sd)
    else:
        b2 = np.nan
    return {k: tuple(ginv(np.array(v), icc)) for k, v in out.items()}, b1, b2


def main(res=os.path.join(HERE, 'results'), s2=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # empty-slice means when all undefined
    data = {}
    for f in sorted(glob.glob(os.path.join(res, '*', '*.json'))):
        r = json.load(open(f))
        data.setdefault(r['cell'], {})[r['rep']] = r
    lines = ['# S10: fast double bootstrap on S2\'s cells', '',
             'Nominal 95%. cover = coverage of the target (Monte Carlo SE); width = median width. '
             'bias columns on the log / logit scale: actual = mean g(estimate) - g(target); '
             'outer = mean(R*); inner = mean(R**).', '']
    over = []
    for cell in sorted(data):
        reps = data[cell]
        r0 = next(iter(reps.values()))
        tgt = r0['targets'] or r0['truth']
        n_inner = np.mean([sum(v is not None for v in r['boot2']) for r in reps.values()])
        missing = sorted(set(range(EXPECTED_REPS)) - set(reps))
        lines += ['## %s (%d datasets, n = %d, B = %d; mean inner draws %.0f)' % (
            cell, len(reps), r0['n'], r0['B'], n_inner), '']
        if missing:
            lines += ['**missing result files (%d):** %s' % (len(missing), missing), '']
        lines += ['| quantity | target | actual bias | outer bias | inner bias | method | cover | undef | width |',
            '|---|---|---|---|---|---|---|---|---|']
        for j, k in enumerate(r0['names']):
            icc, t = k.startswith('icc'), tgt[k]
            res_k = {m: [] for m in METHODS}
            ab, b1s, b2s = [], [], []
            for r in reps.values():
                iv = intervals(r['theta_hat'][j], [v[j] if v else None for v in r['boot']],
                               [v[j] if v else None for v in r['boot2']], icc)
                if iv is None:
                    for m in METHODS:
                        res_k[m].append((False, np.nan))
                    continue
                ivs, b1, b2 = iv
                ab.append(g(r['theta_hat'][j], icc) - g(t, icc)); b1s.append(b1); b2s.append(b2)
                for m in METHODS:
                    lo, hi = ivs.get(m, (np.nan, np.nan))
                    ok = bool(np.isfinite(lo) and np.isfinite(hi))
                    res_k[m].append((ok and lo <= t <= hi, hi - lo if ok else np.nan))
            first = True
            for m in METHODS:
                v = res_k[m]
                if not v:
                    continue
                cov = np.mean([x[0] for x in v]); mc = np.sqrt(cov * (1 - cov) / len(v))
                und = int(np.sum([np.isnan(x[1]) for x in v]))
                bias = ('%+.3f | %+.3f | %+.3f' % (np.mean(ab), np.mean(b1s), np.nanmean(b2s))) if first else ' | | '
                lines.append('| %s | %.3f | %s | %s | %.2f (%.2f) | %d | %.3f |' % (
                    k if first else '', t, bias, m, cov, mc, und, np.nanmedian([x[1] for x in v])))
                first = False
                over.append((cell, k, m, cov))
        secs = [r['seconds'] for r in reps.values()]
        lines += ['', 'seconds per dataset: median %.0f' % np.median(secs), '']
        if s2:
            d = []
            for rep, r in reps.items():
                p = os.path.join(s2, cell, '%03d.json' % rep)
                if os.path.exists(p):
                    sb = json.load(open(p)).get('boot') or []
                    for a, b in zip(r['boot'], sb):
                        if a and b:
                            d.append(np.max(np.abs(np.log(a) - np.log(b))))
            if d:
                lines += ['outer draws vs S2 (%d pairs): max |log ratio| %.2g, median %.2g' % (
                    len(d), np.max(d), np.median(d)), '']
    lines += ['## Overview: coverage', '', '| cell | quantity | ' + ' | '.join(METHODS) + ' |',
              '|---' * (len(METHODS) + 2) + '|']
    for cell, k in dict.fromkeys((x[0], x[1]) for x in over):
        d = {x[2]: x[3] for x in over if x[0] == cell and x[1] == k}
        lines.append('| %s | %s | ' % (cell, k) + ' | '.join('%.2f' % d[m] if m in d else '' for m in METHODS) + ' |')
    out = os.path.join(res, 'summary.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:])
