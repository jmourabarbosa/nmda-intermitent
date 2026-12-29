"""The rate models as simulators for simulation-based inference with the package sbi (scripts/sbi_run.py).

Three models (PRIOR): nmda and stp, the two rate models of the fits, and stpd, the stp model with synaptic depression
(tau_d and U free; fastmodel.py). The simulator is that of the fits (fastmodel.simulate with fit.N_TRIALS trials, read
out at the data's decoding strength). The package sees the terms of the fit loss (terms), so the squared distance
between a simulation and the data (observed) is the On/Off misfit of readout.loss. Two additions:

- constraint: a last entry says whether the memory is held in at least MIN_HELD of the trials, with activity before
  the cue in at most MAX_SPONT of them (1) or not (0): the limits beyond which the fits are penalised (fit.py). For
  the data it is 1, so the posterior is conditioned on the constraint.
- model error: the best fits do not reach the data (their misfit is not 0), so the simulator adds Gaussian noise to
  every term, of a size inferred with the parameters (error: the misfit this noise gives by itself). Without it, the
  smallest differences between parameter sets would decide, however far all of them are from the data.

Parameters (PRIOR): those of the fits (fit.BOUNDS), the slow time constant (tau_N, or tau_f of the facilitation), the
background input I_0 and the model error; for stpd also the time constant of the depression (tau_d) and U. The prior
is uniform between the limits, for the LOG parameters in their logarithm; the limits are wider than fit.BOUNDS, which
hold for one I_0.
"""
import numpy as np

from . import fastmodel, fit, ratemodel, readout

# prior limits; error in units of the misfit
SHARED = dict(dip_rate=(0.5, 12.0), dip_mean=(20.0, 500.0), dip_shape=(0.7, 10.0), dip_depth=(0.0, 1.0),
              sigma=(0.005, 0.04), I_0=(0.5, 1.8), error=(0.1, 30.0))
PRIOR = dict(nmda=dict(tau_N=(20.0, 1500.0), w_s=(0.5, 4.0), **SHARED),
             stp=dict(tau_f=(100.0, 3000.0), w_s=(0.3, 6.0), **SHARED),
             stpd=dict(tau_f=(100.0, 3000.0), w_s=(0.3, 20.0), tau_d=(2.0, 1000.0), U=(0.02, 0.8), **SHARED))
RATE_MODEL = dict(nmda='nmda', stp='stp', stpd='stp')        # the model of ratemodel.params
LOG = ('tau_N', 'tau_f', 'tau_d', 'U', 'w_s', 'dip_mean', 'sigma', 'error')
MIN_HELD, MAX_SPONT = 0.98, 0.02


def limits(model):
    """Lower and upper limits of the prior (2 x parameters), LOG parameters as logarithms: the space sbi works in."""
    return np.array([np.log(v) if k in LOG else v for k, v in PRIOR[model].items()]).T


def values(model, theta):
    """Samples within `limits` (one, or one per row) as parameter values {name: value or column}."""
    return {k: np.exp(v) if k in LOG else v for k, v in zip(PRIOR[model], np.asarray(theta, float).T)}


def params(model, p):
    """Model parameters (ratemodel.params, as in scripts/refit_tau.py) of one set of `values`."""
    m = RATE_MODEL[model]
    return ratemodel.params(m, dt=0.2, **fit.FIXED[m], **{k: float(p[k]) for k in PRIOR[model] if k != 'error'})


def terms(stats, lengths):
    """The terms of the fit loss (readout.loss) as a vector: the six statistics and the square roots of the On and Off
    length distributions, scaled so that the squared distance between two such vectors is the misfit."""
    s = np.array([stats[k] / scale for k, scale in readout.LOSS_SCALE.items()])
    return np.r_[s / np.sqrt(len(s)), np.sqrt(readout.W_HIST * np.concatenate(lengths))]


def observed():
    """The terms of the data the models are fitted to (fastmodel.target), with the constraint met."""
    t = fastmodel.target()
    return np.r_[terms(t['mean'], [t['lengths'][s] for s in ('on', 'off')]), 1.0]


def simulate(model, theta, seed):
    """One sample within `limits`: the terms of fit.N_TRIALS simulated trials plus the model error, then whether the
    constraint is met."""
    p = values(model, theta)
    r = fastmodel.simulate(params(model, p), fit.N_TRIALS, seed)
    x = terms(r['stats'], [h[2:] / max(h[2:].sum(), 1) for h in r['hist']])      # states of 40 ms or more, as the loss
    x = x + np.sqrt(p['error'] / len(x)) * np.random.default_rng(seed).standard_normal(len(x))
    return np.r_[x, r['held'].mean() >= MIN_HELD and r['spont'] <= MAX_SPONT]
