"""Fit of the rate model's dynamics (ratemodel.FIT) to the On/Off statistics of the all-units read-out.

Loss (readout.loss on 792 simulated trials) + 2e4 x max(0, 0.98 - memory correct)^2, minimised by Bayesian adaptive
direct search (BADS; Acerbi & Ma 2017; PyBADS, Singh & Acerbi 2024). Every evaluation simulates with a new seed and
BADS treats the loss as noisy. Six parameters within BOUNDS: the recurrent strength w_s, the noise sigma, and the
rate, mean length, gamma shape and depth of the dips. The slow time constant is fixed (ratemodel.FIXED: NMDA
tau_N = 150 ms, facilitation tau_f = 1.5 s). The STP model is fitted with 1 s before the cue and a penalty
2e4 x max(0, P(spontaneous activity before the cue) - 0.02)^2, which excludes parameters where facilitation at
rest ignites the pools without a cue.
"""
import json
import os

import numpy as np
from pybads import BADS

from . import ratemodel, readout

BOUNDS = dict(nmda=dict(w_s=(1.30, 1.70), dip_rate=(0.5, 12.0), dip_mean=(20.0, 300.0),
                        dip_shape=(0.7, 10.0), dip_depth=(0.3, 1.0), sigma=(0.005, 0.04)),
              stp=dict(w_s=(0.5, 1.7), dip_rate=(0.5, 12.0), dip_mean=(20.0, 300.0), dip_shape=(0.7, 10.0),
                       dip_depth=(0.0, 1.0), sigma=(0.005, 0.04)))
FIXED = dict(nmda={}, stp=dict(t_pre=1000.0))
N_TRIALS = 792


def objective(model, theta, ses, hist, seed):
    out = readout.evaluate(ratemodel.params(model, **FIXED[model], **theta), ses, n_trials=N_TRIALS, seed=seed,
                           sets=('all',))
    L = readout.loss(out['sets']['all'], ses['all'], {s: hist['all', s] for s in ('on', 'off')})
    L += 2e4 * max(0.0, 0.98 - out['mem']) ** 2
    if model == 'stp':
        sim = out['sim']
        pre = (sim['t'] >= 100 - FIXED['stp']['t_pre']) & (sim['t'] < 0)     # from 100 ms after the start to the cue
        spont = ((sim['rc'][:, pre] > 10) | (sim['ru'][:, pre] > 10)).any(1).mean()
        L += 2e4 * max(0.0, spont - 0.02) ** 2
    return L


def fit(model, ses, hist, out_dir, seed=0, maxfev=1000):
    """Runs BADS from a random start (seed) and writes the result to out_dir/best.json: the parameters, and the mean
    (loss) and its standard error (loss_se) of 10 evaluations of the loss at these parameters."""
    os.makedirs(out_dir, exist_ok=True)
    names = list(BOUNDS[model])
    lo, hi = np.array(list(BOUNDS[model].values())).T
    n = [0]

    def f(x):
        n[0] += 1
        return objective(model, dict(zip(names, map(float, x))), ses, hist, 10000 * (seed + 1) + n[0])

    x0 = lo + (hi - lo) * np.random.default_rng(seed).uniform(0.25, 0.75, len(lo))
    r = BADS(f, x0, lo, hi, lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo),
             options=dict(max_fun_evals=maxfev, random_seed=seed + 1, uncertainty_handling=True, show_tips=False)).optimize()
    out = dict(theta=dict(zip(names, map(float, r['x']))), loss=float(r['fval']), loss_se=float(r['fsd']),
               evaluations=int(r['func_count']))
    json.dump(out, open(os.path.join(out_dir, 'best.json'), 'w'), indent=1)
    return out
