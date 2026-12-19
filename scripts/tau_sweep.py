"""Memory held against time Off for each NMDA time constant (Fig. 3c, d): 15 tau_N x 30,000 trials of the fitted
model with its own dips, read out like the data (memory.tau_sweep); about 8 min on 4 cores. Needs
results/recordings/. Writes results/ratemodel/tau_sweep.csv (trials and memory held per bin of the fraction of the
delay Off) and tau_sweep_longest.csv (the same per bin of the longest Off period; Fig. S6).

usage: python scripts/tau_sweep.py
"""
import pandas as pd
from joblib import Parallel, delayed

from nmdaint import behaviour, memory, paths, ratemodel, readout


def main():
    ses, _ = readout.load_data()
    p = ratemodel.params('nmda')
    gain = readout.reference(p, ses)['sets']['all']['gain']
    sweep = Parallel(n_jobs=4)(delayed(memory.tau_sweep)(p, tau, gain) for tau in memory.TAUS)
    for k, name in enumerate(('tau_sweep.csv', 'tau_sweep_longest.csv')):       # binned by the total, by the longest Off
        rows = []
        for tau, s in zip(memory.TAUS, sweep):
            b, held = behaviour.bins(s[k]), s[2]
            rows += [dict(tau_ms=tau, bin=j, n=int((b == j).sum()), held=int(held[b == j].sum())) for j in range(behaviour.NB)]
        pd.DataFrame(rows).to_csv(paths.results('ratemodel', name), index=False)


if __name__ == '__main__':
    main()
