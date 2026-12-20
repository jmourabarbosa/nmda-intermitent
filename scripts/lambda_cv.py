"""Leave-one-out accuracy of the all-units decoder (decoder.confidence, true labels) at each L2 penalty of
decoder.LAMS, at the delay time points every 50 ms, for each session and cue pair (about 1 min on 4 cores).

results/recordings/lambda_cv.csv   accuracy per session, cue pair and penalty (Fig. S2f)

usage: python scripts/lambda_cv.py
"""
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
        rows += [dict(session=S.name, pair=c, lam=lam, accuracy=np.mean(decoder.confidence(S.Z[idx][:, tsel], y[None], lam) > 0.5))
                 for lam in decoder.LAMS]
    return rows


def main():
    rows = Parallel(n_jobs=4, verbose=5)(delayed(run_session)(f) for f in sorted(REC.files()))
    pd.DataFrame([r for s in rows for r in s]).to_csv(paths.results('recordings', 'lambda_cv.csv'), index=False)


if __name__ == '__main__':
    main()
