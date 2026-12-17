"""Choice of the decoder's L2 penalty: leave-one-out accuracy of the all-units decoder (decoder.ridge_logistic_loo,
true labels) for 25 penalties from 0.001 to 100,000, at the delay time points every 50 ms, for each session and cue
pair. About 25 min on 1 core. Writes results/recordings/lambda_cv.csv.

usage: python scripts/lambda_cv.py
"""
import glob
import os

import numpy as np
import pandas as pd

from nmdaint import decoder, paths, recordings as REC

LAMS = np.geomspace(1e-3, 1e5, 25)


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(paths.DATA, '*.mat'))):
        S = REC.Session(f)
        tsel = np.flatnonzero(S.delay)[::5]
        for c in S.pairs:
            idx, y, _ = S.labels[c]
            X = S.Z[idx][:, tsel].transpose(1, 0, 2)
            for lam in LAMS:
                eta = decoder.ridge_logistic_loo(X, y[None].astype(float), lam)[0][0]
                rows.append(dict(session=S.name, pair=c, lam=lam, accuracy=np.mean((eta > 0) == (y == 1))))
        print(S.name, flush=True)
    pd.DataFrame(rows).to_csv(paths.results('recordings', 'lambda_cv.csv'), index=False)


if __name__ == '__main__':
    main()
