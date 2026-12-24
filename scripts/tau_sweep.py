"""Memory held against time Off for each NMDA time constant (Figs. 3b, c, S6d, e): 15 tau_N x 120,000 trials of the fitted
model with its own dips, read out like the data (memory.tau_tables); about 30 min on 4 cores. Needs
results/recordings/. Writes results/ratemodel/tau_sweep.csv (trials and memory held per bin of the fraction of the
delay Off; Fig. S6) and tau_sweep_longest.csv (the same per bin of the longest Off period; Fig. 3).

usage: python scripts/tau_sweep.py
"""
from nmdaint import memory, paths, ratemodel, readout

FILES = {'frac_off': 'tau_sweep.csv', 'longest_off': 'tau_sweep_longest.csv'}


def main():
    p = ratemodel.params('nmda')
    gain = readout.reference(p, readout.load_data()[0])['sets']['all']['gain']
    for off, table in memory.tau_tables(p, gain).items():
        table.to_csv(paths.results('ratemodel', FILES[off]), index=False)


if __name__ == '__main__':
    main()
