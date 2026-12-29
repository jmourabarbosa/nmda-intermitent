"""Posterior of the parameters of the rate models (NMDA, STP, STP with depression) given the On/Off statistics, by
simulation-based inference with the package sbi (Tejero-Cantero et al. 2020), about 12 h on 4 cores. Needs
results/recordings/.

The repository simulates (nmdaint/sbi_model.py: prior, simulator, data) and the package infers. For each model:
1. infer: sequential neural likelihood estimation (Papamakarios et al. 2019) with the mixed estimator MNLE (Boelts et
   al. 2022), which learns the probability that a parameter set meets the constraint and the distribution of the
   terms of the fit loss. ROUNDS rounds of N_SIM simulations, the first from the prior and the next from the last
   posterior; after each round the network is trained on all simulations so far, and the posterior at the data is
   sampled by MCMC. The simulations are kept in cache/sbi/, so the script can be stopped and restarted.
2. check: the learned likelihood against simulations kept out of the training (one in HELD_OUT of the last round,
   whose parameters come from the posterior of the round before). For each, N_CHECK samples of the likelihood at its
   parameters: the fraction below each of its terms and the fraction less probable than it (joint), both uniform
   between 0 and 1 if the likelihood is calibrated, and the fraction that meets the constraint (p_met).
3. predict: the posterior samples of the last round simulated again with refit_tau.N_TEST trials: On/Off misfit,
   memory held and, never used for the inference, the monkeys' errors: their log-likelihood gain
   (refit_tau.ll_gain) and the predicted P(correct) in each bin of the longest Off period.

Writes results/sbi/rounds_MODEL.csv (N_SAMPLES posterior samples after each round), check_MODEL.csv and
posterior_MODEL.csv (samples of the last round with their predictions).

usage: python scripts/sbi_run.py [ROUNDS N_SIM]        (a test of about 1 h: python scripts/sbi_run.py 2 200)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sbi.inference import MNLE
from sbi.utils import BoxUniform

from nmdaint import behaviour, fastmodel, paths, sbi_model
from refit_tau import N_JOBS, N_TEST, error_counts, ll_gain

ROUNDS, N_SIM = 8, 2500
HELD_OUT = 5                                     # one in HELD_OUT simulations of the last round is kept out of the training
N_SAMPLES, N_CHECK = 500, 200                    # posterior samples per round; likelihood samples per simulation in the check
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)


def check(likelihood, theta, x):
    """Step 2 for some simulations kept out of the training (theta: their parameters, x: their terms and constraint)."""
    learned = likelihood.sample((N_CHECK,), condition=theta)                  # samples x simulations x entries of x
    logp = lambda v: likelihood.log_prob(v, condition=theta)
    return pd.DataFrame((learned < x)[..., :-1].float().mean(0)).assign(
        joint=(logp(learned) < logp(x[None])).float().mean(0), met=x[:, -1], p_met=learned[..., -1].mean(0))


def infer(model, rounds, n):
    """Step 1, then step 2: the posterior samples after each round, and the table of the check."""
    torch.manual_seed(0)
    prior = BoxUniform(*T(sbi_model.limits(model)))
    inference, proposal, samples = MNLE(prior, show_progress_bars=False), prior, []
    for r in range(rounds):
        path = paths.cache('sbi', f'{model}_{n}_{r}.npz')
        if not os.path.exists(path):
            theta = proposal.sample((n,)).numpy()
            x = Parallel(N_JOBS)(delayed(sbi_model.simulate)(model, t, 10**6 * r + i) for i, t in enumerate(theta))
            np.savez(path, theta=theta, x=x)
        theta, x = (T(np.load(path)[k]) for k in ('theta', 'x'))
        out = (torch.arange(n) % HELD_OUT == 0) & (r == rounds - 1)
        likelihood = inference.append_simulations(theta[~out], x[~out]).train()
        proposal = inference.build_posterior().set_default_x(T(sbi_model.observed()))
        samples.append(proposal.sample((N_SAMPLES,)))
        print(f'{model} round {r + 1}: {int(x[:, -1].sum())} of {n} simulations met the constraint', flush=True)
    return samples, pd.concat([check(likelihood, *a) for a in zip(theta[out].split(50), x[out].split(50))])    # in parts: memory


def predict(model, p, seed, counts):
    """Step 3 for one posterior sample (p: its parameter values)."""
    r = fastmodel.evaluate(sbi_model.params(model, p), N_TEST, seed)
    b = behaviour.bins(r['longest_off'])
    H = (np.bincount(b, weights=r['held'], minlength=behaviour.NB) + 0.5) / (np.bincount(b, minlength=behaviour.NB) + 1)   # as ll_gain
    correct = behaviour.p_correct(H, behaviour.P0[behaviour.best_tau(counts[1], counts[0], H[None])[1]])
    return dict(misfit=r['misfit'], held=r['held'].mean(), spont=r['spont'], ll_gain=ll_gain([r], counts),
                **{f'correct_{j}': c for j, c in enumerate(correct)})


if __name__ == '__main__':
    rounds, n = map(int, sys.argv[1:]) if sys.argv[1:] else (ROUNDS, N_SIM)
    counts = error_counts()
    save = lambda table, name: table.to_csv(paths.results('sbi', name), index=False, float_format='%.5g')
    for model in sbi_model.PRIOR:
        samples, checked = infer(model, rounds, n)
        save(pd.concat([pd.DataFrame(sbi_model.values(model, s)).assign(round=r + 1) for r, s in enumerate(samples)]), f'rounds_{model}.csv')
        save(checked, f'check_{model}.csv')
        last = pd.DataFrame(sbi_model.values(model, samples[-1]))
        pred = Parallel(N_JOBS)(delayed(predict)(model, p, 10**9 + i, counts) for i, p in enumerate(last.to_dict('records')))
        save(pd.concat([last, pd.DataFrame(pred)], axis=1), f'posterior_{model}.csv')
