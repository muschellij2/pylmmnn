"""Build the NHANES 2011-14 person-day table for the data application.

Inputs (``--data``, the paper repo's ``data/`` folder):
  physionet_1.0.3/csv/nhanes_1440_{AC,PAXMTSM,PAXPREDM,PAXFLGSM}.csv.xz and
  physionet_1.0.3/subject-info.csv (PhysioNet minute-level-step-count-nhanes 1.0.3);
  nhanes/{DEMO,BMX}_{G,H}.csv (nhanesA).

Valid days replicate Koffman, Crainiceanu & Muschelli (MSSE 2025;
nhanes_steps_mortality/code/step_05b_create_inclusion_df.R):
  W, S, N, U  = minutes with wear prediction 1 (wake), 2 (sleep), 3 (non-wear), 4 (unknown);
  non_flag_wear = minutes with prediction 1, 2 or 4 whose quality flag is FALSE
                  (a TRUE or missing flag masks the minute);
  MIMS_0      = minutes with MIMS <= 0;
  valid day   = non_flag_wear >= 1368 and W >= 420 and (W + S + U + N - MIMS_0) >= 420.
Participants: >= 3 valid days and age >= 18 at screening, with no missing input.
Outcome: log(TAC), TAC = sum of AC over the day's minutes (missing minutes skipped).

Writes ``--out``/person_day.csv (one row per valid day of an included participant) and
``--out``/inclusion.md (flow table and the all-ages check against the paper's counts).
"""
import argparse
import os

import numpy as np
import pandas as pd

KEYS = ['SEQN', 'PAXDAYM', 'PAXDAYWM']
RACE = {1: 'mexican_american', 2: 'other_hispanic', 3: 'nh_white', 4: 'nh_black', 6: 'nh_asian',
        7: 'other_multi'}


def _chunks(path, chunksize=4000):
    return pd.read_csv(path, chunksize=chunksize, dtype={'SEQN': str}, na_values=['NA'],
                       keep_default_na=False)


def _mins(df):
    return df[[c for c in df.columns if c.startswith('min_')]]


def day_summaries(csv_dir):
    f = lambda v: os.path.join(csv_dir, 'nhanes_1440_%s.csv.xz' % v)  # noqa: E731
    parts = []
    readers = [_chunks(f(v)) for v in ('PAXPREDM', 'PAXFLGSM', 'PAXMTSM', 'AC')]
    for pred, flag, mims, ac in zip(*readers):
        for other in (flag, mims, ac):
            if not pred[KEYS].reset_index(drop=True).equals(other[KEYS].reset_index(drop=True)):
                raise ValueError('minute files are not row-aligned')
        p = _mins(pred).to_numpy(np.float32)
        # FALSE flag only: a TRUE or missing flag masks the minute
        ok = _mins(flag).astype(str).isin(['False', 'FALSE']).to_numpy()
        m = _mins(mims).to_numpy(np.float32)
        a = _mins(ac).to_numpy(np.float64)
        W, S, N, U = ((p == k).sum(1) for k in (1, 2, 3, 4))
        nfw = (ok & np.isin(p, (1, 2, 4))).sum(1)
        mims0 = (m <= 0).sum(1)  # NaN compares False, as na.rm = TRUE
        d = pred[KEYS].copy()
        d['W'], d['S'], d['N'], d['U'] = W, S, N, U
        d['non_flag_wear'], d['MIMS_0'] = nfw, mims0
        d['TAC'] = np.nansum(a, 1)
        d['n_ac'] = np.isfinite(a).sum(1)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d['valid'] = ((d.non_flag_wear >= 1368) & (d.W >= 420)
                  & ((d.W + d.S + d.U + d.N - d.MIMS_0) >= 420))
    return d


def covariates(data):
    subj = pd.read_csv(os.path.join(data, 'physionet_1.0.3', 'subject-info.csv'), dtype={'SEQN': str})
    nh = os.path.join(data, 'nhanes')
    demo = pd.concat([pd.read_csv(os.path.join(nh, 'DEMO_%s.csv' % w), usecols=['SEQN', 'RIDRETH3'])
                      for w in 'GH'])
    bmx = pd.concat([pd.read_csv(os.path.join(nh, 'BMX_%s.csv' % w), usecols=['SEQN', 'BMXBMI'])
                     for w in 'GH'])
    for t in (demo, bmx):
        t['SEQN'] = t['SEQN'].astype(int).astype(str)
    cov = subj.merge(demo, on='SEQN', how='left').merge(bmx, on='SEQN', how='left')
    cov = cov.rename(columns={'age_in_years_at_screening': 'age', 'data_release_cycle': 'cycle',
                              'RIDRETH3': 'race', 'BMXBMI': 'bmi'})
    cov['female'] = (cov['gender'] == 'Female').astype(float)
    cov['race'] = cov['race'].map(RACE)
    return cov[['SEQN', 'cycle', 'age', 'female', 'race', 'bmi']]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    days = day_summaries(os.path.join(a.data, 'physionet_1.0.3', 'csv'))
    cov = covariates(a.data)
    nvalid = days.groupby('SEQN')['valid'].sum()
    flow = [('participants with minute data', days.SEQN.nunique()),
            ('... with >= 3 valid days (all ages)', int((nvalid >= 3).sum()))]
    keep = nvalid.index[nvalid >= 3]
    c = cov[cov.SEQN.isin(keep)]
    flow.append(('... and age >= 18', int((c.age >= 18).sum())))
    c = c[c.age >= 18]
    miss = c[['race', 'bmi']].isna().any(axis=1)
    flow.append(('... and race and BMI recorded', int((~miss).sum())))
    c = c[~miss]
    pd_ = days[days.valid & days.SEQN.isin(c.SEQN)].merge(c, on='SEQN')
    if (pd_.TAC <= 0).any():
        raise ValueError('a valid day has TAC <= 0')
    pd_['log_tac'] = np.log(pd_.TAC)
    flow.append(('valid days of included participants', len(pd_)))
    cols = ['SEQN', 'PAXDAYM', 'PAXDAYWM', 'log_tac', 'TAC', 'non_flag_wear', 'W', 'cycle', 'age',
            'female', 'race', 'bmi']
    pd_[cols].to_csv(os.path.join(a.out, 'person_day.csv'), index=False)
    days.to_csv(os.path.join(a.out, 'day_inclusion.csv.gz'), index=False)
    per = pd_.groupby('SEQN').size()
    lines = ['# NHANES 2011-14 application: inclusion', '', '| step | n |', '|---|---|']
    lines += ['| %s | %d |' % r for r in flow]
    lines += ['', 'Valid days per included participant: %s.' % per.value_counts().sort_index().to_dict(),
              'log TAC: mean %.3f, SD %.3f.' % (pd_.log_tac.mean(), pd_.log_tac.std())]
    open(os.path.join(a.out, 'inclusion.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
