"""Memory held against the longest Off period for each NMDA time constant (Fig. 3b, c): 15 tau_N x 120,000 trials of the
fitted model with its own dips, read out like the data (memory.tau_table); about 30 min on 4 cores. Needs
results/recordings/. Writes results/ratemodel/tau_sweep.csv (trials and memory held per bin of the longest Off period).

usage: python scripts/tau_sweep.py
"""
from nmdaint import memory, paths, ratemodel, readout


def main():
    p = ratemodel.params('nmda')
    gain = readout.reference(p, readout.load_data()[0])['sets']['all']['gain']
    memory.tau_table(p, gain).to_csv(paths.results('ratemodel', 'tau_sweep.csv'), index=False)


if __name__ == '__main__':
    main()
