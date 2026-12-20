"""Are Off states shared between two halves of the units? In each session, the cue is decoded separately from the
two random halves of the units (population.unit_halves, the split of Fig. 4), and the delay time points at which
one half is Off are compared with those of the other half, in the same trial and in another trial with the same cue
(population.off_synchrony). About 1 min on 4 cores; sessions are cached in cache/ (joblib.Memory).
Writes results/recordings/off_synchrony.csv.

usage: python scripts/off_synchrony.py
"""
import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed

from nmdaint import paths, population, recordings as REC


@Memory(paths.CACHE, verbose=0).cache
def run_session(path):
    S = REC.Session(path)
    dsw = S.delay[S.sw]
    st = [S.states(S.confidence((H, H)))[1][:, dsw] for H in population.unit_halves(S.n_units)]
    same, other = population.off_synchrony(st[0], st[1], S.cue, np.random.default_rng(0))
    return dict(session=S.name, same_trial=same, other_trial=other, frac_off_half1=float((st[0] == -1).mean()),
                frac_off_half2=float((st[1] == -1).mean()))


def main():
    rows = Parallel(n_jobs=4, verbose=5)(delayed(run_session)(f) for f in REC.files())
    pd.DataFrame(rows).sort_values('session').to_csv(paths.results('recordings', 'off_synchrony.csv'), index=False)


if __name__ == '__main__':
    main()
