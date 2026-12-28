"""Autocorrelation of the decoder's noise, for the read-out noise of sbi_model.py: the confidences of the label-shuffled
decoders (all units), standardised over the shuffles of the same trial and time point, over the whole trial, for each
session. Needs the recordings (nmdaint/paths.py), about 1 min on 4 cores. Writes results/recordings/shuffle_acf.csv.

usage: python sbi_noise.py"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nmdaint import paths, recordings as REC


def acf(path):
    S = REC.Session(path)
    C = S.confidence(S.sets['all', S.n_units, 0])[1:]
    E = (C - C.mean(0)) / C.std(0, ddof=1)
    E, n = E - E.mean(), E.shape[-1]
    return pd.DataFrame(dict(session=S.name, lag_ms=10 * np.arange(n), acf=[(E[..., :n - k] * E[..., k:]).mean() / (E * E).mean() for k in range(n)]))


if __name__ == '__main__':
    d = pd.concat(Parallel(4)(delayed(acf)(f) for f in REC.files()))
    d.sort_values(['session', 'lag_ms']).to_csv(paths.results('recordings', 'shuffle_acf.csv'), index=False)
