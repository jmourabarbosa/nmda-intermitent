"""The chains of scripts/sbi_gpu.py (cache/sbi/, about 30 GB) as the small tables of results/sbi/. About 10 min on 32 cores, 1.5 h on 4.

  chain_MODEL.csv      every THIN-th step of both runs of the fits to the recordings, with the log-likelihood
  posterior_MODEL.csv  N_SAMPLES samples of the second halves of the runs, simulated again with their predictions (sbi_run.predict)
  convergence.csv      mcmc.convergence of every chain (fits: SET of sbi_gpu.py), for the recordings also after fewer steps
  recovery.csv         for each fitted parameter of every recovery fit, its true value and the percentiles Q of the posterior
                       (second half of the steps); fits = full+run2: both runs on the same data together
  recovery_posterior.csv   N_RECOVERY samples of the posterior of every recovery fit

usage: python scripts/sbi_tables.py [chains] [predictions] [recovery]        (default: all)
"""
import sys

import emcee
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from nmdaint import mcmc, paths, sbi_model
from sbi_gpu import SETS, TRIALS
from sbi_run import N_SAMPLES, error_counts, predict

THIN, N_POINTS, N_RECOVERY = 100, 12, 200
Q = (2.5, 16, 50, 84, 97.5)
MODELS = list(sbi_model.PRIOR)


def load(fits, model, number):
    b = emcee.backends.HDFBackend(paths.cache('sbi', fits, f'{model}_{number}.h5'), read_only=True)
    return b.get_chain(), b.get_log_prob()


def table(model, x, **columns):
    """Points of the inference as parameter values, after the given columns"""
    return pd.DataFrame(dict(**columns, **sbi_model.values(model, x)))


def write(t, name):
    t.to_csv(paths.results('sbi', f'{name}.csv'), index=False, float_format='%.5g')


def chains(model):
    """chain_MODEL.csv, and the convergence of both runs after N_POINTS numbers of steps"""
    out, conv = [], []
    for run in range(SETS['data']):
        x, L = load('data', model, run)
        step = np.arange(0, len(x), THIN)
        out.append(table(model, x[step].reshape(-1, x.shape[2]), run=run, step=np.repeat(step, x.shape[1])).assign(log_prob=L[step].ravel()))
        conv += [dict(fits='data', model=model, number=run, **mcmc.convergence(x[:n], L[:n])) for n in np.linspace(0, len(x), N_POINTS + 1).astype(int)[1:]]
    write(pd.concat(out), f'chain_{model}')
    return conv


def predictions(model):
    """posterior_MODEL.csv"""
    rng, out = np.random.default_rng(0), []
    for run in range(SETS['data']):
        x, _ = load('data', model, run)
        i, w = rng.integers(len(x) // 2, len(x), N_SAMPLES // SETS['data']), rng.integers(x.shape[1], size=N_SAMPLES // SETS['data'])
        out.append(table(model, x[i, w], run=run, step=i))
    out, counts = pd.concat(out, ignore_index=True), error_counts()
    pred = Parallel(-1)(delayed(predict)(model, p, 10**9 + i, counts, TRIALS) for i, p in enumerate(out.to_dict('records')))
    write(out.join(pd.DataFrame(pred)), f'posterior_{model}')


def recovery(model, number):
    """Convergence, percentiles and samples of the fits to one data set per SET"""
    truth = pd.read_csv(paths.results('sbi', 'recovery_truth.csv')).set_index(['more', 'model', 'number'])
    rng, conv, quantiles, samples, half = np.random.default_rng(number), [], [], [], {}
    for fits in ('clean', 'full', 'run2', 'more', 'full+run2'):
        if fits in SETS:
            x, L = load(fits, model, number)
            conv.append(dict(fits=fits, model=model, number=number, **mcmc.convergence(x, L)))
            half[fits] = x = x[len(x) // 2:]
            samples.append(table(model, x[rng.integers(len(x), size=N_RECOVERY), rng.integers(x.shape[1], size=N_RECOVERY)], fits=fits, number=number))
        else:                                                                # as many steps of each run
            n = min(len(half[f]) for f in fits.split('+'))
            x = np.concatenate([half[f][-n:] for f in fits.split('+')])
        v = sbi_model.values(model, x.reshape(-1, x.shape[2]))
        quantiles += [dict(fits=fits, model=model, number=number, parameter=k, true=truth.loc[(int(fits == 'more'), model, number), k],
                           **dict(zip([f'q{q:g}' for q in Q], np.percentile(v[k], Q)))) for k in v]
    return conv, quantiles, samples


if __name__ == '__main__':
    steps = sys.argv[1:] or ('chains', 'predictions', 'recovery')
    conv = []
    if 'chains' in steps:
        conv += sum(map(chains, MODELS), [])
    if 'predictions' in steps:
        for m in MODELS:
            predictions(m)
    if 'recovery' in steps:
        out = Parallel(6)(delayed(recovery)(m, i) for m in MODELS for i in range(SETS['full']))           # 6: memory
        conv += sum((o[0] for o in out), [])
        write(pd.DataFrame(sum((o[1] for o in out), [])), 'recovery')
        write(pd.concat(sum((o[2] for o in out), [])).assign(model=np.repeat([o[0][0]['model'] for o in out], 4 * N_RECOVERY)), 'recovery_posterior')
    if conv:
        path, conv = paths.results('sbi', 'convergence.csv'), pd.DataFrame(conv)
        try:                                                                 # the other chains, if only some were read
            old = pd.read_csv(path)
            conv = pd.concat([old[~old.fits.isin(conv.fits)], conv])
        except FileNotFoundError:
            pass
        write(conv, 'convergence')
