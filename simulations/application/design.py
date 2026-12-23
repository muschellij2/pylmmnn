"""Inputs for the NHANES application (see prep.py and the paper's notes/application_prespec.md)."""
import numpy as np
import pandas as pd

NUMERIC = ['age', 'bmi', 'PAXDAYM']
RACE_LEVELS = ['mexican_american', 'other_hispanic', 'nh_white', 'nh_black', 'nh_asian', 'other_multi']


def load(path):
    return pd.read_csv(path, dtype={'SEQN': str})


def inputs(d, wear=False):
    """Network inputs: standardised age, BMI and day of wear (and, for the sensitivity
    analysis, that day's inclusion-rule wear minutes); female; wave 2013-14; race/ethnicity
    and day of week one-hot (full sets, no reference level)."""
    num = NUMERIC + (['non_flag_wear'] if wear else [])
    z = (d[num] - d[num].mean()) / d[num].std()
    X = pd.concat([
        z,
        d[['female']].astype(float),
        (d['cycle'] == d['cycle'].max()).astype(float).rename('wave_h'),
        pd.get_dummies(pd.Categorical(d['race'], categories=RACE_LEVELS), prefix='race', dtype=float),
        pd.get_dummies(pd.Categorical(d['PAXDAYWM'], categories=range(1, 8)), prefix='dow', dtype=float),
    ], axis=1)
    X.index = d.index
    return X.to_numpy(np.float32), list(X.columns)


def outcome(d):
    """log TAC centred at its sample mean: the network starts near 0, and an uncentred
    level of about 14.7 is first absorbed by the random intercepts (a fit then stops after
    two epochs with s2b near 1.9). Centring does not change the variance components."""
    y = d['log_tac'].to_numpy(np.float64)
    return y - y.mean()


def subsample(d, n_people, seed):
    """All valid days of n_people participants drawn without replacement."""
    ids = np.sort(d['SEQN'].unique())
    keep = np.random.default_rng(seed).choice(ids, n_people, replace=False)
    return d[d['SEQN'].isin(keep)].reset_index(drop=True)
