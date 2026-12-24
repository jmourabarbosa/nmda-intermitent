"""Memory against the length of silences and Off periods in the rate model.

single_dip: every trial has one dip of the common input (fitted depth, no other dips) of a fixed length (Fig. S6a:
0-1,000 ms in 25 ms steps, starting 500 ms after cue onset); memory held at the end of the delay (no read-out).

tau_sweep: the fitted NMDA model with its own random dips and only tau_N changed, read out like the data with the
all-units gain of the fitted model (readout.reference; fixed, not recalibrated): per trial, the longest
Off period and whether the memory was held. tau_table bins the trials of every tau_N by the longest Off period: the input of behaviour.held_curves and fit_tau.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import behaviour, onoff, ratemodel, readout

TAUS = (20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400, 500, 750)   # ms; slower traces are not loaded by the 50 ms cue
N_SWEEP, BATCH = 120000, 1000


def single_dip(p, lengths, n, onset):
    """Number of trials holding the memory, for each dip length (ms; n trials each, the dip from `onset` ms)."""
    return np.array([ratemodel.memory_correct(ratemodel.simulate(p, n, seed=50000 + i, m=ratemodel.single_dip(p, n, onset, L))).sum()
                     for i, L in enumerate(lengths)])


def tau_sweep(p, tau, gain, n_trials=N_SWEEP):
    """Longest Off period (fraction of the delay) and memory held of n_trials trials with tau_N = tau."""
    rng = np.random.default_rng(int(tau))
    p = {**p, 'tau_N': float(tau)}
    rho = readout.noise_share()['all']
    longest, held = [], []
    for b in range(n_trials // BATCH):
        sim = ratemodel.simulate(p, BATCH, seed=90000 + b)
        dw, tz = readout.rate_diff(sim)
        valid, delay = onoff.windows(tz)
        state = onoff.read(readout.traces(gain * dw, readout.shuffles(dw.shape, rho, rng)), valid)[1]
        longest.append(onoff.trial_stats(state, delay)['longest_off'])
        held.append(ratemodel.memory_correct(sim))
    return np.concatenate(longest), np.concatenate(held)


def tau_table(p, gain, n_trials=N_SWEEP, n_jobs=4):
    """tau_sweep for each tau_N of TAUS: trials (n) and memory held per tau_N and bin of the longest Off period
    (behaviour.bins)."""
    rows = []
    for tau, (longest, held) in zip(TAUS, Parallel(n_jobs)(delayed(tau_sweep)(p, tau, gain, n_trials) for tau in TAUS)):
        b = behaviour.bins(longest)
        rows += [dict(tau_ms=tau, bin=j, n=int((b == j).sum()), held=int(held[b == j].sum())) for j in range(behaviour.NB)]
    return pd.DataFrame(rows)
