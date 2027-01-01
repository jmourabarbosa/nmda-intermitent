"""The MCMC of scripts/sbi_run.py on a GPU, with 10,000 trials per simulation, until it converges: the fits to the recordings, and the recovery
of known time constants. Needs results/recordings/ and an NVIDIA GPU (pip install -e .[sbi-gpu]).

Same prior, loss and likelihood as sbi_run.py (nmdaint/mcmc.py). Each chain goes on, BLOCK steps at a time, until it passes mcmc.convergence or has
MAX_STEPS steps. SET, the data that are fitted:
  data    the recordings, 2 independent runs per model
  clean   the model's own statistics for known parameters, nothing added (an easy recovery), 10 parameter sets per model
  full    the same with differences added, as large as those that the best fits leave to the recordings
  run2    the data of full again, independent runs
  more    as full, 10 other parameter sets (true time constants halfway between those of full)

Known parameters (truth): for each time constant of GRID, one of the N_BEST samples of the prior with this time constant that hold the memory and are closest to
the recordings; its statistics in N_DATA trials, about as many as recorded. Kept in results/sbi/recovery_truth.csv; made again only if missing
(other random numbers).

The chains are kept in cache/sbi/SET/MODEL_NUMBER.h5 after every step, so the script can be stopped and restarted. scripts/sbi_tables.py makes
results/sbi/ from them. All chains of one call advance together, their simulations in one batch. About 30 parameter sets/s on a Tesla A100:
a chain takes 10 min per 1,000 steps alone, less in a batch; most need 10,000-40,000 steps, some STP fits more than 200,000.

usage: python scripts/sbi_gpu.py SET [MODEL_NUMBER ...]        (e.g. data nmda_0 nmda_1; default: all of the set)
"""
import os
import queue
import sys
import threading
import time

import emcee
import numpy as np
import pandas as pd

from nmdaint import fastmodel, mcmc, paths, sbi_model

SETS = dict(data=2, clean=10, full=10, run2=10, more=10)                            # runs, or data sets, per model
MODELS = list(sbi_model.PRIOR)
TRIALS, BATCH = 10000, int(os.environ.get('SBI_BATCH', 128))                        # per simulation; parameter sets simulated together (memory)
N_WALKERS, N_START, STEPS, BLOCK, MAX_STEPS = 24, 500, 3000, 500, 200000
GRID = dict(tau_N=(40.0, 800.0), tau_f=(200.0, 2500.0), tau_d=(5.0, 500.0))         # true time constants (ms)
N_DATA, N_CAND, N_BEST = 15000, 1500, 20
RESIDUAL = 2.9 / (mcmc.N_TERMS - len(sbi_model.PRIOR['nmda']))                      # variance of a term: best misfit to the recordings (2.9) over the terms less the parameters


def truth(more):
    """The known parameters and their data for all models (one row each; x_: terms without, data_: with the differences)"""
    from nmdaint import gpumodel
    t, real, out = fastmodel.target(), mcmc.recordings(), []
    small, big = gpumodel.Evaluator(1000, t['rho'], 1000, BATCH), gpumodel.Evaluator(N_DATA, t['rho'], 2000, 1)
    grid = {k: np.geomspace(*v, SETS['full']) * (v[1] / v[0]) ** (more * 0.5 / (SETS['full'] - 1)) for k, v in GRID.items()}
    grid['tau_d'] = np.random.default_rng(0).permutation(grid['tau_d'])             # not in the order of tau_f
    for i in range(SETS['full']):
        for model in MODELS:
            rng, names = np.random.default_rng([i, MODELS.index(model)] + [1] * more), list(sbi_model.PRIOR[model])
            x = rng.uniform(*sbi_model.limits(model), (N_CAND, len(names)))
            for k in set(GRID) & set(names):
                x[:, names.index(k)] = np.log(grid[k][i])
            stats, hist, held, spont, _ = small(model, gpumodel.rows(model, x), t['mu_on'])
            L = np.where(mcmc.penalty(model, held, spont) == 0, mcmc.misfit(mcmc.vectors(stats, hist), real), np.inf)
            x = x[[rng.choice([j for j in np.argsort(L)[:N_BEST] if np.isfinite(L[j])])]]
            stats, hist, held, *_ = big(model, gpumodel.rows(model, x), t['mu_on'])
            v = mcmc.vectors(stats, hist)
            d = v + rng.normal(0, np.sqrt(RESIDUAL), v.shape) * mcmc.WEIGHT
            out.append(dict(more=more, model=model, number=i, held=held[0], misfit_recordings=mcmc.misfit(v, real)[0], **{k: q[0] for k, q in sbi_model.values(model, x).items()},
                            **dict(zip([f'x_{k}' for k in mcmc.TERMS], v[0])), **dict(zip([f'data_{k}' for k in mcmc.TERMS], d[0]))))
    return pd.DataFrame(out)


def data(fits, model, number):
    """The data vector that MODEL_NUMBER of this set is fitted to"""
    if fits == 'data':
        return mcmc.recordings()
    path = paths.results('sbi', 'recovery_truth.csv')
    d = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(dict(more=[]))
    if not (d.more == (fits == 'more')).any():
        d = pd.concat([d, truth(int(fits == 'more'))])
        d.to_csv(path, index=False, float_format='%.8g')
    row = d[(d.more == (fits == 'more')) & (d.model == model) & (d.number == number)].iloc[0]
    return row[[('x_' if fits == 'clean' else 'data_') + k for k in mcmc.TERMS]].values.astype(float)


def chain(fits, model, number, requests):
    """One chain, in its own thread; its simulations go through requests"""
    try:
        lo, hi = sbi_model.limits(model)
        backend = emcee.backends.HDFBackend(paths.cache('sbi', fits, f'{model}_{number}.h5'))
        seed, answer = [list(SETS).index(fits), MODELS.index(model), number], queue.Queue()

        def log_posterior(x):                                      # one row per walker
            inside, L = ((x > lo) & (x < hi)).all(1), np.full(len(x), -np.inf)
            requests.put((model, number, x[inside], answer))
            L[inside] = answer.get()
            return L

        sampler = emcee.EnsembleSampler(N_WALKERS, len(lo), log_posterior, vectorize=True, moves=mcmc.moves(model), backend=backend)
        if not (backend.initialized and backend.iteration):        # start: the best of N_START samples of the prior
            x = np.random.default_rng(seed).uniform(lo, hi, (N_START, len(lo)))
            x = x[np.argsort(-log_posterior(x))[:N_WALKERS]]
            sampler.run_mcmc(emcee.State(x, random_state=np.random.RandomState(seed).get_state()), STEPS)
        while (n := backend.iteration) < MAX_STEPS and (n < STEPS or not mcmc.convergence(backend.get_chain(), backend.get_log_prob())['converged']):
            sampler.run_mcmc(None, min(max(BLOCK, STEPS - n), MAX_STEPS - n))
        requests.put((model, number, None, None))
    except BaseException as e:                                     # raised by main
        requests.put((model, number, e, None))


def main(fits, *names):
    from nmdaint import gpumodel                                   # here, as only this part needs the GPU
    t, requests = fastmodel.target(), queue.Queue()
    names = [n.split('_') for n in names] or [(m, i) for m in MODELS for i in range(SETS[fits])]
    vector = {(m, int(i)): data(fits, m, int(i)) for m, i in names}
    evaluator = gpumodel.Evaluator(TRIALS, t['rho'], int(time.time()) % 10**9, BATCH)       # new random numbers after a restart
    for m, i in vector:
        threading.Thread(target=chain, args=(fits, m, i, requests), daemon=True).start()
    active, said = set(vector), time.time()
    while active:
        waiting = []
        while len(waiting) < len(active):                          # until every chain waits for its simulations
            model, number, x, answer = requests.get()
            if answer is None:
                if x is not None:
                    raise RuntimeError(f'chain {model}_{number}') from x
                active.discard((model, number))
                print(f'{model}_{number} finished', flush=True)
            else:
                waiting.append((model, number, x, answer))
        for model in {w[0] for w in waiting}:
            w = [v for v in waiting if v[0] == model]
            sizes, x = [len(v[2]) for v in w], np.concatenate([v[2] for v in w])
            L = np.empty(0)
            if len(x):
                stats, hist, held, spont, _ = evaluator(model, gpumodel.rows(model, x), t['mu_on'])
                d = np.repeat([vector[v[:2]] for v in w], sizes, axis=0)
                loss = mcmc.misfit(mcmc.vectors(stats, hist), d) + mcmc.penalty(model, held, spont)
                L = mcmc.log_likelihood(loss, mcmc.FLOOR if fits == 'clean' else 0)
            for v, l in zip(w, np.split(L, np.cumsum(sizes)[:-1])):
                v[3].put(l)
        if time.time() - said > 600:
            said = time.time()
            print(time.strftime('%H:%M'), len(active), 'chains running', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
