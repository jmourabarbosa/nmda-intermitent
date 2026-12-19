"""Leave-one-out accuracy of the all-units decoder (decoder.ridge_logistic_loo, true labels) at each L2 penalty of
decoder.LAMS, at the delay time points every 50 ms, for each session and cue pair (about 2 min on 4 cores).

results/recordings/lambda_cv.csv   accuracy per session, cue pair and penalty (Fig. S5a)

usage: python scripts/lambda_cv.py [--jobs 4]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nmdaint import decoder, paths, recordings as REC


def run_session(path):
    S = REC.Session(path)
    tsel = np.flatnonzero(S.delay)[::5]
    rows = []
    for c in S.pairs:
        idx, y, _ = S.labels[c]
        X = S.Z[idx][:, tsel].transpose(1, 0, 2)
        for lam in decoder.LAMS:
            eta = decoder.ridge_logistic_loo(X, y[None], lam)[0][0]
            rows.append(dict(session=S.name, pair=c, lam=lam, accuracy=np.mean((eta > 0) == (y == 1))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(paths.DATA, '*.mat')))
    rows = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_session)(f) for f in files)
    pd.DataFrame([r for s in rows for r in s]).to_csv(paths.results('recordings', 'lambda_cv.csv'), index=False)


if __name__ == '__main__':
    main()
