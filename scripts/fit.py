"""Fit of the rate model to the all-units read-out by BADS (nmdaint/fit.py), 3 starting points per model, about
1 h per run (about 1 h on 4 cores for both models). The published parameters (ratemodel.FIT): STP, the fit with the
lowest loss (seed 2, 4.63 +- 0.17, mean +- s.e.m. of 10 evaluations); NMDA, the parameters of the earlier fit (made
with a pooled On threshold), which no new start improved on: on the same 10 seeds, loss 3.71 +- 0.21 against
4.07 +- 0.14 for the best new fit.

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
