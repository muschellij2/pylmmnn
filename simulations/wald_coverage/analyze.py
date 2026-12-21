"""Summarise Wald coverage with learned f vs the true-f oracle. Writes results/summary.md."""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(res):
    out = {}
    for f in glob.glob(os.path.join(res, '*', '*.json')):
        r = json.load(open(f))
        out.setdefault(r['cell'], []).append(r)
    return out


def summarise(recs, which, key, target):
    est = np.array([r[which][key][0] for r in recs])
    se = np.array([r[which][key][1] for r in recs])
    lo = np.array([r[which][key][2] for r in recs])
    hi = np.array([r[which][key][3] for r in recs])
    ok = np.isfinite(se)
    cov = np.mean((lo[ok] <= target) & (target <= hi[ok]))
    return dict(n=int(ok.sum()), bias=est.mean() - target, sd=est.std(ddof=1), mean_se=np.nanmean(se),
                cover=cov, mcse=np.sqrt(cov * (1 - cov) / max(ok.sum(), 1)), width=np.nanmean(hi - lo))


def main(res=os.path.join(HERE, 'results')):
    data = load(res)
    lines = ['# Wald intervals for variance components: f learned vs f known (oracle)', '',
             'Nominal 95%. bias = mean estimate - target; SD = empirical SD of estimates; '
             'SE = mean Wald SE (SE/SD < 1: intervals too narrow). MC SE of coverage in parentheses.', '']
    for cell in sorted(data):
        recs = data[cell]
        lines += ['## %s (%d datasets)' % (cell, len(recs)), '',
                  '| quantity | f | target | bias | SD | mean SE | SE/SD | coverage | width |',
                  '|---|---|---|---|---|---|---|---|---|']
        sets = [('truth', recs[0]['truth'])]
        if recs[0].get('targets'):
            sets.append(('attainable', recs[0]['targets']))
        for label, tgt in sets:
            for key, t in tgt.items():
                for which in ('learned', 'oracle'):
                    s = summarise(recs, which, key, t)
                    lines.append('| %s%s | %s | %.3f | %+.3f | %.3f | %.3f | %.2f | %.3f (%.3f) | %.3f |' % (
                        key, '' if label == 'truth' else ' (attainable)', which, t, s['bias'], s['sd'],
                        s['mean_se'], s['mean_se'] / s['sd'], s['cover'], s['mcse'], s['width']))
        ep = np.array([r['best_epoch'] for r in recs])
        lines += ['', 'best epoch: median %d (10th pct %d)' % (np.median(ep), np.percentile(ep, 10)), '']
    out = os.path.join(res, 'summary.md')
    open(out, 'w').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    import sys
    main(*sys.argv[1:])
