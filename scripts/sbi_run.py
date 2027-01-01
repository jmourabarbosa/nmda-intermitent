"""Posterior of the parameters of the rate models (NMDA, STP, STP with depression) given the On/Off statistics, by
simulation-based inference: MCMC with the package emcee (Foreman-Mackey et al. 2013), every parameter set simulated.
Needs results/recordings/.

1. infer: the likelihood follows from the loss of the fits to the On/Off statistics alone (refit_tau.py: misfit, and
   penalties if the memory is not held or starts without a cue), a sum of N_TERMS squared differences between
   simulation and data. For Gaussian differences of one unknown variance it is loss ^ (-N_TERMS / 2), the variance
   integrated out. The prior is uniform (sbi_model.PRIOR). emcee moves N_WALKERS parameter sets for N_STEPS steps; the
   first half of the steps is discarded.
2. check: N_RUNS independent runs should give the same posterior (figSBI.ipynb).
3. predict: N_SAMPLES posterior samples simulated again: On/Off misfit, memory held and, never used for the inference,
   the monkeys' errors (their log-likelihood gain, refit_tau.ll_gain, and P(correct) per bin of the longest Off period).

Writes results/sbi/chain_MODEL.csv (every 20th step of all runs) and posterior_MODEL.csv (samples and predictions). The
chains are kept in cache/sbi/ after every step, so the script can be stopped and restarted.

usage: python scripts/sbi_run.py [MODEL ...]        (default: all three; uses all cores)
"""
import sys

import emcee
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nmdaint import behaviour, fastmodel, paths, readout, sbi_model
from refit_tau import N_TEST, error_counts, ll_gain, penalty, spontaneous

N_RUNS, N_WALKERS, N_STEPS, N_START, N_SAMPLES = 2, 24, 1000, 500, 500
N_TERMS = len(readout.LOSS_SCALE) + sum(map(len, fastmodel.target()['lengths'].values()))      # 6 statistics, 2 x 29 bins
MOVES = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]                      # the mixture of emcee's tutorial on moves


def log_likelihood(model, x, seed):
    """Log-likelihood of the On/Off statistics from one simulation of N_TEST trials."""
    r = fastmodel.evaluate(sbi_model.params(model, sbi_model.values(model, x)), N_TEST, seed)
    loss = r['misfit'] + penalty('onoff', r['held'].mean(), 0) + spontaneous(sbi_model.RATE_MODEL[model], r)
    return -N_TERMS / 2 * np.log(loss)


def infer(model, run):
    """Step 1: the chains of one run (steps x walkers x parameters)."""
    lo, hi = sbi_model.limits(model)
    backend = emcee.backends.HDFBackend(paths.cache('sbi', f'{model}_{run}.h5'))
    done = backend.iteration if backend.initialized else 0
    rng = np.random.default_rng((run, done))

    def log_posterior(x):                                      # one row per walker
        inside, L = ((x > lo) & (x < hi)).all(1), np.full(len(x), -np.inf)
        L[inside] = Parallel(-1)(delayed(log_likelihood)(model, q, rng.integers(2**31)) for q in x[inside])
        return L

    np.random.seed(run)                                        # of emcee's own random numbers
    sampler = emcee.EnsembleSampler(N_WALKERS, len(lo), log_posterior, vectorize=True, moves=MOVES, backend=backend)
    x = None                                                   # goes on from the last step
    if not done:                                               # start: the best of N_START samples of the prior
        x = rng.uniform(lo, hi, (N_START, len(lo)))
        x = x[np.argsort(-log_posterior(x))[:N_WALKERS]]
    sampler.run_mcmc(x, N_STEPS - done)
    return sampler.get_chain()


def predict(model, p, seed, counts, n=N_TEST):
    """Step 3 for one posterior sample (p: its parameter values), n trials."""
    r = fastmodel.evaluate(sbi_model.params(model, p), n, seed)
    b = behaviour.bins(r['longest_off'])
    H = (np.bincount(b, weights=r['held'], minlength=behaviour.NB) + 0.5) / (np.bincount(b, minlength=behaviour.NB) + 1)   # as ll_gain
    correct = behaviour.p_correct(H, behaviour.P0[behaviour.best_tau(counts[1], counts[0], H[None])[1]])
    return dict(misfit=r['misfit'], held=r['held'].mean(), spont=r['spont'], ll_gain=ll_gain([r], counts),
                **{f'correct_{j}': c for j, c in enumerate(correct)})


if __name__ == '__main__':
    counts = error_counts()
    for model in sys.argv[1:] or sbi_model.PRIOR:
        x = np.stack([infer(model, run) for run in range(N_RUNS)])                            # run x step x walker x parameter
        run, step, _ = np.indices(x.shape[:3])
        chain = pd.DataFrame(dict(run=run.ravel(), step=step.ravel(), **sbi_model.values(model, x.reshape(-1, x.shape[-1]))))
        posterior = chain[chain.step >= N_STEPS // 2].sample(N_SAMPLES, random_state=0).reset_index(drop=True)
        pred = Parallel(-1)(delayed(predict)(model, p, 10**9 + i, counts) for i, p in enumerate(posterior.to_dict('records')))
        for name, table in dict(chain=chain[chain.step % 20 == 0], posterior=posterior.join(pd.DataFrame(pred))).items():
            table.to_csv(paths.results('sbi', f'{name}_{model}.csv'), index=False, float_format='%.5g')
