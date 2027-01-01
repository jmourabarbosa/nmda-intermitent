"""Parameters and priors of the rate models for simulation-based inference (scripts/sbi_run.py).

Three models: nmda and stp, the two rate models of the fits, and stpd, the stp model with synaptic depression (tau_d and
U free; fastmodel.py). Parameters: those of the fits (fit.BOUNDS), the slow time constant (tau_N, or tau_f of the
facilitation) and the background input I_0. The prior is uniform between the limits, for the LOG parameters in their
logarithm; the limits are wider than fit.BOUNDS, which hold for one I_0.
"""
import numpy as np

from . import fit, ratemodel

SHARED = dict(dip_rate=(0.5, 12.0), dip_mean=(20.0, 500.0), dip_shape=(0.7, 10.0), dip_depth=(0.0, 1.0),
              sigma=(0.005, 0.04), I_0=(0.5, 1.8))
PRIOR = dict(nmda=dict(tau_N=(20.0, 1500.0), w_s=(0.5, 4.0), **SHARED),
             stp=dict(tau_f=(100.0, 3000.0), w_s=(0.3, 6.0), **SHARED),
             stpd=dict(tau_f=(100.0, 3000.0), w_s=(0.3, 20.0), tau_d=(2.0, 1000.0), U=(0.02, 0.8), **SHARED))
RATE_MODEL = dict(nmda='nmda', stp='stp', stpd='stp')        # the model of ratemodel.params
LOG = ('tau_N', 'tau_f', 'tau_d', 'U', 'w_s', 'dip_mean', 'sigma')


def limits(model):
    """Lower and upper limits of the prior (2 x parameters), LOG parameters as logarithms: the space of the inference."""
    return np.array([np.log(v) if k in LOG else v for k, v in PRIOR[model].items()]).T


def values(model, x):
    """Points within `limits` (one, or one per row) as parameter values {name: value or column}."""
    return {k: np.exp(v) if k in LOG else v for k, v in zip(PRIOR[model], x.T)}


def points(model, p):
    """The inverse of `values`: one row per point, LOG parameters as logarithms (p: columns or a table)."""
    return np.array([np.log(p[k]) if k in LOG else p[k] for k in PRIOR[model]]).T


def params(model, p):
    """Model parameters (ratemodel.params, as in scripts/refit_tau.py) of one set of `values`."""
    m = RATE_MODEL[model]
    return ratemodel.params(m, dt=0.2, **fit.FIXED[m], **{k: float(p[k]) for k in PRIOR[model]})
