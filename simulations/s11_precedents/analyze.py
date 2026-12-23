"""S11 tables. Usage: analyze.py [results_dir] [s2_results_dir]  ->  <results_dir>/summary.md

Intervals (nominal 95%):
  *_wald / oracle   Wald from variance_summary or an offset refit
  *_pct             bootstrap percentile; glmm_pct on the natural scale keeping draws at the
                    zero bound, as Austin & Leckie do
  *_basic, *_bcnorm basic and bias-corrected normal on the log (variances) / logit (ICC) scale
  *_student         bootstrap-t on the same scale, studentised by each refit's Wald SE
Coverage is of the generating value; for actigraphy also of the attainable target
(columns marked 'att'). MC SE in parentheses. width = median width. Datasets whose
interval is undefined (estimate at a bound, too few valid draws) count as misses, and
'undef' reports how many there were.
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
PI2_3 = np.pi ** 2 / 3


def g(x, icc):
    x = np.asarray(x, float)
    return np.log(x / (1 - x)) if icc else np.log(x)


def ginv(y, icc):
    return 1 / (1 + np.exp(-y)) if icc else np.exp(y)


def dg(x, icc):  # derivative of the scale, for SEs
    return 1 / (x * (1 - x)) if icc else 1 / x


def boot_ivs(est, se_hat, draws, ses=None, icc=False):
    """{'basic','bcnorm','pct','student'}: (lo, hi) or None."""
    out = dict.fromkeys(('basic', 'bcnorm', 'pct', 'student'))
    d = np.array([np.nan if v is None else v for v in draws], float)
    s = np.array([np.nan if v is None else v for v in ses], float) if ses is not None else None
    ok = np.isfinite(d) & (d > 0) & ((d < 1) if icc else True)
    if ok.sum() < 20 or not (est > 0) or (icc and est >= 1):
        return out
    t, tb = g(est, icc), g(d[ok], icc)
    lo, hi = np.quantile(tb, [0.025, 0.975])
    bias, sd = tb.mean() - t, tb.std(ddof=1)
    out['basic'] = tuple(ginv(np.array([2 * t - hi, 2 * t - lo]), icc))
    out['bcnorm'] = tuple(ginv(np.array([t - bias - Z * sd, t - bias + Z * sd]), icc))
    out['pct'] = tuple(ginv(np.array([lo, hi]), icc))
    if s is not None and np.isfinite(se_hat) and se_hat > 0:
        sg = s[ok] * dg(d[ok], icc)
        k = np.isfinite(sg) & (sg > 0)
        if k.sum() >= 20:
            tt = (tb[k] - t) / sg[k]
            q1, q2 = np.quantile(tt, [0.025, 0.975])
            s0 = se_hat * dg(est, icc)
            out['student'] = tuple(ginv(np.array([t - q2 * s0, t - q1 * s0]), icc))
    return out


def fb_ivs(names, est, rows):
    """Two boundary-fallback rules for bcnorm, from the package's bootstrap_intervals:
    ({name: iv}, {name: iv}), iv = (lo, hi) or None.

    fb  (package ``normal_fb``): natural-scale percentile of all draws, zeros kept,
        when the estimate is at the bound or more than 2.5% of draws are; else normal.
    fb0 (fixed before part a was examined): the same percentile only when the estimate
        itself is at the bound (an ICC: its variance); else the normal interval.
    rows: one list of estimates per draw (None: failed); all names together, so an
    ICC follows its variance's bound."""
    import pandas as pd
    from lmmnn.bootstrap import VAR_BOUND, bootstrap_intervals
    d = pd.DataFrame([[np.nan] * len(names) if v is None else v for v in rows], columns=names, dtype=float)
    e = pd.Series(est, index=names, dtype=float)
    out = bootstrap_intervals(e, d)
    fb, fb0 = {}, {}
    for k in names:
        if k.startswith('icc:'):
            at0 = e[k[4:]] <= VAR_BOUND if k[4:] in e else e[k] <= 0
        else:
            at0 = e[k] <= VAR_BOUND
        at0 = bool(at0)
        for dst, cols in ((fb, ('normal_fb_lower', 'normal_fb_upper')),
                          (fb0, ('normal_fb_lower', 'normal_fb_upper') if at0 else ('normal_lower', 'normal_upper'))):
            iv = (out.loc[k, cols[0]], out.loc[k, cols[1]])
            dst[k] = iv if np.all(np.isfinite(iv)) else None
    return fb, fb0


def load(res, part):
    data = {}
    for f in sorted(glob.glob(os.path.join(res, part, '*', '*.json'))):
        r = json.load(open(f))
        data.setdefault(r['cell'], {})[r['rep']] = r
    return data


def score(ivs, target):
    """ivs: list of (lo, hi) or None per dataset -> (coverage, mcse, median width, n, undefined)."""
    n = len(ivs)
    hit = [iv is not None and np.isfinite(iv[0]) and np.isfinite(iv[1]) and iv[0] <= target <= iv[1] for iv in ivs]
    w = [iv[1] - iv[0] for iv in ivs if iv is not None and np.all(np.isfinite(iv))]
    undef = sum(iv is None or not np.all(np.isfinite(iv)) for iv in ivs)
    c = float(np.mean(hit)) if n else np.nan
    return c, np.sqrt(c * (1 - c) / max(n, 1)), float(np.median(w)) if w else np.nan, n, undef


def table(lines, rows_by_method, names, targets, att=None):
    """rows_by_method: {method: {name: [iv per dataset]}}"""
    hdr = '| quantity | method | n | undef | cover | width |' + (' cover att |' if att else '')
    lines += [hdr, '|---' * (hdr.count('|') - 1) + '|']
    for k in names:
        for m, d in rows_by_method.items():
            if k not in d:
                continue
            c, mc, w, n, u = score(d[k], targets[k])
            row = '| %s | %s | %d | %d | %.2f (%.2f) | %.3f |' % (k, m, n, u, c, mc, w)
            if att:
                row += ' %.2f |' % score(d[k], att[k])[0]
            lines.append(row)
    lines.append('')


def _wald_iv(v):
    return (v[2], v[3]) if v and np.isfinite(v[2]) and np.isfinite(v[3]) else None


# ------------------------------------------------------------------ parts r and a
def part_ra(lines, res, part):
    data = load(res, part)
    if not data:
        return
    lines += ['## Part %s: %s' % (part, 'Austin & Leckie replication (GLMM arm)' if part == 'r'
                                   else 'logistic designs with a learned mean'), '']
    if part == 'r':
        lines += ['Ratio = mean bootstrap SD / empirical SD of the estimate (their Figure 1); '
                  'coverage of their percentile interval (their Figure 4).', '',
                  'bcnorm_fb: bcnorm with the package\'s boundary fallback (natural-scale percentile '
                  'of all draws, zeros kept, when the estimate is 0 or > 2.5% of draws are 0); '
                  'bcnorm_fb0: the same fallback only when the estimate is 0.', '',
                  '| cell | n | mean tau2 | ratio SD | pct cover tau2 | pct cover ICC | bcnorm cover tau2 '
                  '| bcnorm_fb cover tau2 | bcnorm_fb cover ICC | bcnorm_fb0 cover tau2 | bcnorm_fb0 cover ICC '
                  '| wald cover tau2 |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for cell in sorted(data):
        reps = data[cell]
        r0 = next(iter(reps.values()))
        tr = r0['truth']
        meth = {}
        est = []
        bsd = []
        for r in reps.values():
            tau2 = r['glmm_hat'][0]
            est.append(tau2)
            d = np.array([np.nan if v is None else v for v in r['glmm_boot']], float)
            bsd.append(np.nanstd(d, ddof=1))
            gfb, gfb0 = fb_ivs(['group0', 'icc:group0'], [tau2, r['glmm_hat'][1]],
                         [[v, v / (v + PI2_3)] for v in d])
            for k, icc in (('group0', False), ('icc:group0', True)):
                dd = d / (d + PI2_3) if icc else d
                e = r['glmm_hat'][1] if icc else tau2
                q = np.nanquantile(dd, [0.025, 0.975])
                meth.setdefault('glmm_pct', {}).setdefault(k, []).append(tuple(q))
                iv = boot_ivs(e, np.nan, dd, None, icc)
                for t in ('basic', 'bcnorm'):
                    meth.setdefault('glmm_' + t, {}).setdefault(k, []).append(iv[t])
                meth.setdefault('glmm_bcnorm_fb', {}).setdefault(k, []).append(gfb[k])
                meth.setdefault('glmm_bcnorm_fb0', {}).setdefault(k, []).append(gfb0[k])
                meth.setdefault('glmm_wald', {}).setdefault(k, []).append(_wald_iv(r['glmm_wald'].get(k)))
            if part == 'a':
                fbs = {bm: fb_ivs(r['names'], r['theta_hat'], r[bm]) for bm in ('fixedf', 'boot', 'cboot') if r.get(bm)}
                for k in r['names']:
                    j = r['names'].index(k)
                    icc = k.startswith('icc')
                    meth.setdefault('oracle', {}).setdefault(k, []).append(_wald_iv(r['oracle'].get(k)))
                    meth.setdefault('wald', {}).setdefault(k, []).append(_wald_iv(r['wald'].get(k)))
                    fx = boot_ivs(r['theta_hat'][j], np.nan, [b[j] if b else None for b in r['fixedf']], None, icc)
                    for t in ('pct', 'basic', 'bcnorm'):
                        meth.setdefault('fixedf_' + t, {}).setdefault(k, []).append(fx[t])
                    meth.setdefault('fixedf_bcnorm_fb', {}).setdefault(k, []).append(fbs['fixedf'][0][k])
                    meth.setdefault('fixedf_bcnorm_fb0', {}).setdefault(k, []).append(fbs['fixedf'][1][k])
                    for bm in ('boot', 'cboot'):
                        if not r.get(bm):
                            continue
                        iv = boot_ivs(r['theta_hat'][j], r['wald'][k][1], [b[j] if b else None for b in r[bm]],
                                      [s[j] if s else None for s in r[bm + '_se']], icc)
                        for t, v in iv.items():
                            meth.setdefault('%s_%s' % (bm, t), {}).setdefault(k, []).append(v)
                        meth.setdefault(bm + '_bcnorm_fb', {}).setdefault(k, []).append(fbs[bm][0][k])
                        meth.setdefault(bm + '_bcnorm_fb0', {}).setdefault(k, []).append(fbs[bm][1][k])
        if part == 'r':
            emp = np.std(est, ddof=1)
            cov = lambda m, k: score(meth[m][k], tr[k])[0]  # noqa: E731
            lines.append('| %s | %d | %.3f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |' % (
                cell, len(reps), np.mean(est), np.mean(bsd) / emp, cov('glmm_pct', 'group0'),
                cov('glmm_pct', 'icc:group0'), cov('glmm_bcnorm', 'group0'), cov('glmm_bcnorm_fb', 'group0'),
                cov('glmm_bcnorm_fb', 'icc:group0'), cov('glmm_bcnorm_fb0', 'group0'),
                cov('glmm_bcnorm_fb0', 'icc:group0'), cov('glmm_wald', 'group0')))
        else:
            secs = np.median([r['seconds'] for r in reps.values()])
            lines += ['### %s (%d datasets, n = %d, B = %d, median %.0f s per dataset)' % (
                cell, len(reps), r0['n'], r0['B'], secs), '']
            table(lines, meth, r0['names'], tr)
    lines.append('')


# ------------------------------------------------------------------ part b
def part_b(lines, res, s2):
    data = load(res, 'b')
    if not data:
        return
    lines += ['## Part b: residual variance, Mendez-Lohr correction of the cross-fit estimate', '',
              'insample: S2 refit (needs the S2 results dir); crossfit: 5-fold cross-fit refit; '
              'ml: crossfit minus K-hat (Wald SE of crossfit); ml_boot: the same centre, log-normal '
              'interval with the SD of the cross-fit bootstrap draws; cf_bcnorm: bootstrap bias-corrected '
              'crossfit; bracket: [S2 bcnorm lower, crossfit Wald upper]; '
              'proj: projection-fit combination (a*insample + crossfit)/(a+1), a = K/(K-1), from '
              'E[insample] = s2e(1 - df/n) and E[crossfit] = s2e(1 + a df/n); its interval is '
              'log-normal with the SD bounded by (a*sd_in + sd_cf)/(a+1) (perfect correlation), '
              'sd_in and sd_cf the SDs of S2\'s bootstrap draws and the cross-fit bootstrap draws. '
              'Undefined intervals count as misses.', '',
              '| cell | n | target | method | mean est | cover | cover att | width |', '|---|---|---|---|---|---|---|---|']
    for cell in sorted(data):
        reps = data[cell]
        r0 = next(iter(reps.values()))
        tr, att = r0['truth']['residual'], (stored_targets(r0) or {}).get('residual')
        rows, dfn = {}, []
        for rep, r in reps.items():
            cf = r['crossfit']['residual']
            kh = np.nanmean([v for v in r['K_b'] if v is not None])
            d = np.array([v[0] for v in r['crossfit_boot'] if v], float)
            ml = cf[0] - kh
            rows.setdefault('crossfit', []).append((cf[0], (cf[2], cf[3])))
            if ml > 0 and cf[0] > 0:
                h = Z * cf[1] / cf[0]
                rows.setdefault('ml', []).append((ml, (ml * np.exp(-h), ml * np.exp(h))))
            else:
                rows.setdefault('ml', []).append((ml, None))
            d = d[np.isfinite(d) & (d > 0)]
            if len(d) >= 5 and ml > 0:
                h = Z * d.std(ddof=1) / ml
                rows.setdefault('ml_boot', []).append((ml, (ml * np.exp(-h), ml * np.exp(h))))
            else:
                rows.setdefault('ml_boot', []).append((ml, None))
            if len(d) >= 5 and cf[0] > 0:
                t, tb = np.log(cf[0]), np.log(d)
                bias, sd = tb.mean() - t, tb.std(ddof=1)
                rows.setdefault('cf_bcnorm', []).append((np.exp(t - bias), (np.exp(t - bias - Z * sd),
                                                                            np.exp(t - bias + Z * sd))))
            else:
                rows.setdefault('cf_bcnorm', []).append((np.nan, None))
            s2r = _s2_rec(s2, cell, rep)
            if s2:
                j = s2r['names'].index('residual') if s2r else None
                ins = s2r['theta_hat'][j] if s2r else np.nan
                rows.setdefault('insample', []).append((ins, _wald_iv(s2r['wald']['residual']) if s2r else None))
                boot = [b[j] if b else None for b in s2r.get('boot') or []] if s2r else []
                iv = boot_ivs(ins, np.nan, boot) if boot else {}
                ok = bool(iv.get('bcnorm'))
                rows.setdefault('insample_bcnorm', []).append((ins, iv['bcnorm'] if ok else None))
                rows.setdefault('bracket', []).append((np.nan, (iv['bcnorm'][0], cf[3]) if ok else None))
                # projection-fit combination of the in-sample and cross-fit estimates
                a = r['K'] / (r['K'] - 1)
                bi = np.array([np.nan if v is None else v for v in boot], float)
                bi = bi[np.isfinite(bi) & (bi > 0)]
                if ins > 0 and cf[0] > 0:
                    pr = (a * ins + cf[0]) / (a + 1)
                    rr = cf[0] / ins
                    dfn.append((rr - 1) / (a + rr))
                    if len(bi) >= 20 and len(d) >= 5:
                        sdp = (a * bi.std(ddof=1) + d.std(ddof=1)) / (a + 1)
                        h = Z * sdp / pr
                        rows.setdefault('proj', []).append((pr, (pr * np.exp(-h), pr * np.exp(h))))
                    else:
                        rows.setdefault('proj', []).append((pr, None))
                else:
                    rows.setdefault('proj', []).append((np.nan, None))
        for m, v in rows.items():
            ivs = [x[1] for x in v]
            c, mc, w, n, u = score(ivs, tr)
            ca = score(ivs, att)[0] if att else np.nan
            lines.append('| %s | %d | %.3f | %s | %.3f | %.2f (%.2f) | %.2f | %.3f |' % (
                cell, n, tr, m, np.nanmean([x[0] for x in v]), c, mc, ca, w))
        if dfn:
            lines.append('| %s | | | median implied df/n | %.3f | | | |' % (cell, np.median(dfn)))
        lines.append('| %s | | | mean K-hat | %.3f | | | |' % (
            cell, np.mean([np.nanmean([x for x in r['K_b'] if x is not None]) for r in reps.values()])))
    lines.append('')


_S2 = {}


def _s2_rec(s2, cell, rep):
    if not s2:
        return None
    p = os.path.join(s2, cell, '%03d.json' % rep)
    if p not in _S2:
        _S2[p] = json.load(open(p)) if os.path.exists(p) else None
    return _S2[p]


# ------------------------------------------------------------------ part c
def part_c(lines, res):
    data = load(res, 'c')
    if not data:
        return
    lines += ['## Part c: actigraphy estimates by number of subjects (pseudo-true check)', '',
              '| subjects | n | LMMNN s2e | s2b | ICC | oracle s2e | s2b | ICC | MSE f |', '|---|---|---|---|---|---|---|---|---|']
    for cell in sorted(data, key=lambda c: int(c.split('_')[1])):
        reps = list(data[cell].values())
        th = np.array([r['theta_hat'] for r in reps])
        orc = np.array([[r['oracle'][k][0] for k in r['names']] for r in reps])
        fmt = lambda a: '%.3f (%.3f)' % (a.mean(), a.std(ddof=1) / np.sqrt(len(a)))  # noqa: E731
        lines.append('| %s | %d | %s | %s | %s | %s | %s | %s | %.4f |' % (
            cell.split('_')[1], len(reps), *[fmt(th[:, j]) for j in range(3)], *[fmt(orc[:, j]) for j in range(3)],
            np.mean([r['mse_f'] for r in reps])))
    lines += ['', 'Mean (SE over datasets).', '']


# ------------------------------------------------------------------ part d
def part_d(lines, res):
    data = load(res, 'd')
    if not data:
        return
    lines += ['## Part d: sensitivity to B (first B of 1000 draws)', '',
              'Coverage, and mean |log endpoint(B) - log endpoint(1000)| (endpoint MC error).', '',
              '| cell | quantity | method | B | cover | mean abs dlog lo | mean abs dlog hi |', '|---|---|---|---|---|---|---|']
    for cell in sorted(data):
        reps = list(data[cell].values())
        r0 = reps[0]
        for k in r0['names']:
            j = r0['names'].index(k)
            icc = k.startswith('icc')
            full = [boot_ivs(r['theta_hat'][j], r['wald'][k][1], [b[j] if b else None for b in r['boot']],
                             [s[j] if s else None for s in r['boot_se']], icc) for r in reps]
            for B in (50, 100, 200, 500, 1000):
                sub = [boot_ivs(r['theta_hat'][j], r['wald'][k][1], [b[j] if b else None for b in r['boot'][:B]],
                                [s[j] if s else None for s in r['boot_se'][:B]], icc) for r in reps]
                for t in ('basic', 'bcnorm', 'pct', 'student'):
                    ivs = [s[t] for s in sub]
                    dl = [abs(np.log(a[t][0]) - np.log(f[t][0])) for a, f in zip(sub, full) if a[t] and f[t]]
                    dh = [abs(np.log(a[t][1]) - np.log(f[t][1])) for a, f in zip(sub, full) if a[t] and f[t]]
                    lines.append('| %s | %s | %s | %d | %.2f | %.3f | %.3f |' % (
                        cell, k, t, B, score(ivs, r0['truth'][k])[0], np.mean(dl) if dl else np.nan,
                        np.mean(dh) if dh else np.nan))
    lines.append('')


# ------------------------------------------------------------------ part e
def part_e(lines, res):
    data = load(res, 'e')
    if not data:
        return
    lines += ['## Part e: training randomness (10 network seeds per dataset)', '',
              'seed SD = mean over datasets of the SD across seeds; data SD = SD across datasets of the '
              'first seed\'s estimate; flips = share of datasets whose Wald interval covers the target '
              'for some seeds but not others.', '',
              '| cell | quantity | datasets | seed SD | data SD | ratio | flips |', '|---|---|---|---|---|---|---|']
    for cell in sorted(data):
        reps = list(data[cell].values())
        r0 = reps[0]
        for j, k in enumerate(r0['names']):
            ests = np.array([[f[j] if f else np.nan for f in r['seed_fits']] for r in reps])
            ses = np.array([[s[j] if s else np.nan for s in r['seed_se']] for r in reps])
            t = r0['truth'][k]
            icc = k.startswith('icc')
            with np.errstate(all='ignore'):  # Wald on the log / logit scale
                h = Z * ses * dg(ests, icc)
                lo, hi = ginv(g(ests, icc) - h, icc), ginv(g(ests, icc) + h, icc)
            cov = (lo <= t) & (t <= hi)
            flips = np.mean([c.any() and not c.all() for c in cov])
            ssd, dsd = np.nanmean(np.nanstd(ests, axis=1, ddof=1)), np.nanstd(ests[:, 0], ddof=1)
            lines.append('| %s | %s | %d | %.4f | %.4f | %.2f | %.2f |' % (cell, k, len(reps), ssd, dsd, ssd / dsd, flips))
    lines.append('')


# ------------------------------------------------------------------ part g
def part_g(lines, res, part='g'):
    data = load(res, part)
    if not data:
        return
    lines += ['## Part %s: %s' % (part, 'extra retraining-bootstrap cells' if part == 'g'
                                   else 'negative binomial and probit (conditional on part g)'), '']
    for cell in sorted(data):
        reps = data[cell]
        r0 = next(iter(reps.values()))
        meth = {}
        for r in reps.values():
            fb, fb0 = fb_ivs(r['names'], r['theta_hat'], r['boot'])
            for k in r['names']:
                meth.setdefault('boot_bcnorm_fb', {}).setdefault(k, []).append(fb[k])
                meth.setdefault('boot_bcnorm_fb0', {}).setdefault(k, []).append(fb0[k])
            for j, k in enumerate(r['names']):
                icc = k.startswith('icc')
                meth.setdefault('oracle', {}).setdefault(k, []).append(_wald_iv(r['oracle'].get(k)))
                meth.setdefault('wald', {}).setdefault(k, []).append(_wald_iv(r['wald'].get(k)))
                iv = boot_ivs(r['theta_hat'][j], r['wald'][k][1], [b[j] if b else None for b in r['boot']],
                              [s[j] if s else None for s in r['boot_se']], icc)
                for t, v in iv.items():
                    meth.setdefault('boot_' + t, {}).setdefault(k, []).append(v)
        lines += ['### %s (%d datasets, n = %d, B = %d, median %.0f s per dataset)' % (
            cell, len(reps), r0['n'], r0['B'], np.median([r['seconds'] for r in reps.values()])), '']
        table(lines, meth, r0['names'], r0['truth'], stored_targets(r0))


def main(res=os.path.join(HERE, 'results'), s2=None):
    lines = ['# S11: precedents, B sensitivity, training randomness and extra bootstrap cells', '',
             (__doc__.split('\n', 2)[2]).strip(), '']
    part_ra(lines, res, 'r')
    part_ra(lines, res, 'a')
    part_b(lines, res, s2)
    part_c(lines, res)
    part_d(lines, res)
    part_e(lines, res)
    part_g(lines, res)
    part_g(lines, res, 'h')
    out = os.path.join(res, 'summary.md')
    with open(out, 'w') as fh:
        fh.write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main(*sys.argv[1:])
