"""MCMC of scripts/sbi_gpu.py: the data as one vector, its likelihood, the moves of emcee and the test of convergence.

The data: the six On/Off statistics (gpumodel.STATS) and the square roots of the fractions of On and Off states in each of the 29 bins
of their length, N_TERMS numbers. The loss is that of scripts/sbi_run.py (misfit to the On/Off statistics, and penalties if the memory is
held in fewer than 98% of the trials or starts without a cue), and the log-likelihood -N_TERMS / 2 x log(loss + floor). floor = 0 for the
recordings. For data of the model itself, which can be fitted perfectly, the loss goes down to the noise of the simulations and its
logarithm would be dominated by it: there floor = FLOOR.
"""
import emcee
import numpy as np

from . import fastmodel, readout, sbi_model

STATS = ('n_on', 'n_off', 'on_mean', 'off_mean', 'frac_on', 'frac_off')
SCALE = np.array([readout.LOSS_SCALE[k] for k in STATS])
TERMS = [*STATS, *(f'{s}_{j}' for s in ('on', 'off') for j in range(29))]
N_TERMS = len(TERMS)
WEIGHT = np.r_[np.sqrt(len(STATS)) * SCALE, np.full(N_TERMS - len(STATS), 1 / np.sqrt(50))]     # of a difference of 1 in the loss
FLOOR = 0.3
MIN_LENGTH, MAX_RHAT = 50, 1.01


def recordings():
    """The data vector of the recordings"""
    t = fastmodel.target()
    return np.r_[[t['mean'][k] for k in STATS], np.sqrt(np.r_[t['lengths']['on'], t['lengths']['off']])]


def vectors(stats, hist):
    """Data vectors (sets x N_TERMS) from statistics and counts of state lengths (gpumodel.Evaluator)"""
    q = hist[:, :, 2:]
    return np.c_[stats, np.sqrt(q / np.maximum(q.sum(2, keepdims=True), 1)).reshape(len(q), -1)]


def misfit(x, data):
    """Misfit to the On/Off statistics, as fastmodel.evaluate"""
    return (((x - data) / WEIGHT) ** 2).sum(-1)


def penalty(model, held, spont):
    """As scripts/refit_tau.py: memory held in fewer than 98% of the trials; spontaneous activity (STP models)"""
    return 2e4 * np.maximum(0, 0.98 - held) ** 2 + (2e4 * np.maximum(0, spont - 0.02) ** 2 if model != 'nmda' else 0)


def log_likelihood(loss, floor=0.0):
    L = -N_TERMS / 2 * np.log(loss + floor)
    return np.where(np.isfinite(L), L, -np.inf)


def moves(model):
    """The moves of scripts/sbi_run.py, with the jumps of DEMove also at 1/2, 1/4 and 1/8 of their usual size
    (2.38 / sqrt(2 x parameters)), of which more are accepted"""
    g = 2.38 / np.sqrt(2 * len(sbi_model.PRIOR[model]))
    return [(emcee.moves.DEMove(gamma0=g / k), w) for k, w in ((1, 0.15), (2, 0.3), (4, 0.3), (8, 0.15))] + [(emcee.moves.DESnookerMove(), 0.1)]


def convergence(chain, log_prob):
    """Of all parameters and the log-likelihood, the worst of two measures, on the second half of the steps: length, the number of steps over
    the autocorrelation time (emcee's rule: at least 50), and rhat, the agreement of its four quarters (1: no drift).
    chain: steps x walkers x parameters"""
    n = len(chain)
    x = np.concatenate([chain[n // 2:], log_prob[n // 2:, :, None]], 2)
    length = np.min(n / emcee.autocorr.integrated_time(x, tol=0))                         # tol=0: no warnings
    q = np.stack([v.reshape(-1, x.shape[2]) for v in np.split(x[len(x) % 4:], 4)])
    rhat = np.max(np.sqrt(1 + q.mean(1).var(0, ddof=1) / q.var(1).mean(0)))
    return dict(steps=n, length=float(length), rhat=float(rhat), converged=bool(length >= MIN_LENGTH and rhat <= MAX_RHAT))
