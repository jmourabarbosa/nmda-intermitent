"""Fit of the rate model to the all-units read-out by BADS (nmdaint/fit.py), 3 starting points per model, about
1 h per run (about 2 h on 4 cores for both models). The fit with the lowest loss gives the published parameters (ratemodel.FIT): NMDA seed 0, loss
9.78 +- 0.44; STP seed 2, 9.75 +- 0.20 (mean +- s.e.m. of 10 evaluations).

usage: python scripts/fit.py [nmda|stp]       (writes cache/fits/<model>_seed<s>/best.json)
"""
import sys

from joblib import Parallel, delayed

from nmdaint import fit, paths, readout

if __name__ == '__main__':
    models = sys.argv[1:] or ['nmda', 'stp']
    ses, hist = readout.load_data()
    Parallel(n_jobs=4)(delayed(fit.fit)(m, ses, hist, paths.cache('fits', f'{m}_seed{s}'), seed=s)
                       for m in models for s in (0, 1, 2))
