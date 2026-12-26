"""Both rate models refitted at each time constant of the trace (Fig. 3d, Supplementary Fig. 6c), about 12 h on 4 cores.
Finished steps are kept in cache/refits/, so the script can be stopped and restarted. Needs results/recordings/.

For each model and time constant (TAUS), with the compiled model (nmdaint/fastmodel.py):
1. search: 3 BADS runs from random starting points (1,000 evaluations of 792 trials) on the On/Off misfit
   (readout.loss), with the memory held in about 98% of trials;
2. rescore: the 12 best distinct parameter sets of these runs on new seeds;
3. refine: 'joint', fitted to the On/Off statistics and the monkeys' errors, then 'onoff', fitted to the On/Off
   statistics alone. Both start from the 2 best sets at every time constant of the same model and its published fit,
   compared at this time constant; the best 3 are refined with 150 evaluations of 4,000 trials each. The starting sets
   of 'onoff' include those of 'joint'.
4. misfit: On/Off misfit of every fit on new seeds, divided by that of the NMDA model with tau_N = 150 ms, with its
   s.e.m. and 95% interval: bootstrap over sessions within each monkey (fits fixed, the same resamples and seeds for
   all fits) and simulation noise.

Writes results/ratemodel/refits_tau.csv (the parameters) and misfit_tau.csv (the misfits).

usage: python scripts/refit_tau.py            (all steps)
       python scripts/refit_tau.py misfit     (only step 4, from refits_tau.csv; about 2 min)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pybads import BADS

from nmdaint import behaviour, fastmodel, fit, paths, ratemodel, readout

TAUS = dict(nmda=(75, 100, 150, 225, 350, 500, 800, 1500), stp=(100, 150, 200, 400, 800, 1500, 3000))
CONDITIONS = [(m, t) for m in TAUS for t in TAUS[m]]
MIN_GAIN = 20                 # joint fits: log-likelihood gain of the errors above which there is no penalty
N_STARTS, N_SEARCH, N_REFINE = 3, 1000, 150      # searches per condition; evaluations per search and per refinement
N_TEST = 2112
N_BOOT, N_SEEDS = 5000, 12    # step 4
N_JOBS = 4


def params(model, tau, theta):
    return ratemodel.params(model, dt=0.2, **{'tau_N' if model == 'nmda' else 'tau_f': float(tau)}, **fit.FIXED[model], **theta)


def bounds(model):
    return list(fit.BOUNDS[model]), *np.array(list(fit.BOUNDS[model].values())).T


def cached(name, f, *args):
    """f(*args), kept in cache/refits/<name>.json."""
    path = paths.cache('refits', name + '.json')
    if not os.path.exists(path):
        out = f(*args)
        json.dump(out, open(path + '.tmp', 'w'))
        os.replace(path + '.tmp', path)
    return json.load(open(path))


# ---- fit to the monkeys' errors

def error_counts():
    """Trials and correct trials per bin of the longest Off period."""
    trials = behaviour.select(pd.read_csv(paths.results('recordings', 'per_trial.csv')))
    b = behaviour.bins(trials.longest_off.values)
    return np.bincount(b, minlength=behaviour.NB), np.bincount(b, weights=trials.correct.values, minlength=behaviour.NB)


def ll_gain(sims, counts):
    """Log-likelihood of the monkeys' correct and error trials given P(held | bin of the longest Off period) of the
    simulations, with the best
    p0, minus that of an error rate independent of the longest Off period."""
    b = behaviour.bins(np.concatenate([r['longest_off'] for r in sims]))
    held = np.concatenate([r['held'] for r in sims])
    H = (np.bincount(b, weights=held, minlength=behaviour.NB) + 0.5) / (np.bincount(b, minlength=behaviour.NB) + 1)
    n, k = counts
    p = np.clip(np.linspace(0.5, 1, 501)[:, None] * (H + (1 - H) / 8), 1e-9, 1 - 1e-9)
    q = k.sum() / n.sum()
    return float((k * np.log(p) + (n - k) * np.log(1 - p)).sum(1).max() - k.sum() * np.log(q) - (n - k).sum() * np.log(1 - q))


# ---- steps 1-3

def spontaneous(model, r):
    return 2e4 * max(0, r['spont'] - 0.02) ** 2 if model == 'stp' else 0


def penalty(kind, held, gain):
    """Added to the On/Off misfit: memory held in fewer than 98% of trials (onoff), errors fitted badly (joint)."""
    return 2e4 * max(0, 0.98 - held) ** 2 if kind == 'onoff' else 0.1 * max(0, MIN_GAIN - gain)


def run_bads(f, x0, lo, hi, plo, phi, evals, seed):
    return BADS(f, x0, lo, hi, plo, phi, options=dict(max_fun_evals=evals, random_seed=seed, uncertainty_handling=True,
                                                      show_tips=False, display='off')).optimize()


def search(model, tau, start):
    names, lo, hi = bounds(model)
    log = []

    def f(x):
        r = fastmodel.evaluate(params(model, tau, dict(zip(names, map(float, x)))), 792,
                               10**6 * (start + 1) + len(log) + tau * 10**4)
        L = r['misfit'] + 2e4 * max(0, abs(r['held'].mean() - 0.983) - 0.005) ** 2 + spontaneous(model, r)
        log.append([*map(float, x), float(L)])
        return float(L)

    x0 = lo + (hi - lo) * np.random.default_rng(start).uniform(0.25, 0.75, len(lo))
    run_bads(f, x0, lo, hi, lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), N_SEARCH, start + 1)
    return log


def test(model, tau, x, seed0):
    """One parameter set on 12 new seeds."""
    names = list(fit.BOUNDS[model])
    theta = dict(zip(names, map(float, x)))
    sims = [fastmodel.evaluate(params(model, tau, theta), N_TEST, seed0 + s) for s in range(12)]
    counts = error_counts()
    return dict(theta=theta, misfit=float(np.mean([r['misfit'] for r in sims])),
                held=float(np.mean([r['held'].mean() for r in sims])),
                ll_gain=ll_gain(sims, counts))


def rescore(model, tau):
    log = np.array(sum((json.load(open(paths.cache('refits', f'search_{model}_{tau}_{s}.json'))) for s in range(N_STARTS)), []))
    sets = []
    for x in log[np.argsort(log[:, -1]), :-1]:
        if all(np.abs((x - c) / c).max() > 0.03 for c in sets):       # differ by more than 3% in one parameter
            sets.append(x)
        if len(sets) == 12:
            break
    return [test(model, tau, x, 5 * 10**8) for x in sets]


def refine(kind, model, tau):
    names, lo, hi = bounds(model)
    counts, calls = error_counts(), [0]

    def objective(x, seed):
        r = fastmodel.evaluate(params(model, tau, dict(zip(names, map(float, x)))), 4000, seed)
        return float(r['misfit'] + penalty(kind, r['held'].mean(), ll_gain([r], counts)) + spontaneous(model, r))

    def f(x):
        calls[0] += 1
        return objective(x, 7 * 10**8 + calls[0])

    score = lambda r: r['misfit'] + penalty(kind, r['held'], r['ll_gain'])
    pool = [[ratemodel.FIT[model][k] for k in names]]
    for t in TAUS[model]:
        sets = json.load(open(paths.cache('refits', f'rescore_{model}_{t}.json')))
        if kind == 'onoff':
            sets += json.load(open(paths.cache('refits', f'joint_{model}_{t}.json')))
        pool += [list(r['theta'].values()) for r in sorted(sets, key=score)[:2]]
    first = np.argsort([np.mean([objective(x, 3 * 10**8 + s) for s in range(2)]) for x in pool])[:3]
    ends, w = [], 0.12 * (hi - lo)
    for i, q in enumerate(first):
        x0 = np.clip(pool[q], lo + 1e-6, hi - 1e-6)

        def run():
            r = run_bads(f, x0, lo, hi, np.maximum(lo, x0 - w), np.minimum(hi, x0 + w), N_REFINE, i + 1)
            return dict(x=np.ravel(r['x']).tolist(), calls=calls[0])

        done = cached(f'refine_{kind}_{model}_{tau}_{i}', run)                 # kept, so that a stopped run can go on
        calls[0] = done['calls']
        ends += [np.array(done['x']), x0]
    return sorted([test(model, tau, x, 9 * 10**8) for x in ends], key=score)          # the best first


def fit_all():
    run = Parallel(N_JOBS)
    run(delayed(cached)(f'search_{m}_{t}_{s}', search, m, t, s) for m, t in CONDITIONS for s in range(N_STARTS))
    run(delayed(cached)(f'rescore_{m}_{t}', rescore, m, t) for m, t in CONDITIONS)
    rows = []
    for kind in ('joint', 'onoff'):
        best = run(delayed(cached)(f'{kind}_{m}_{t}', refine, kind, m, t) for m, t in CONDITIONS)
        rows += [dict(fit=kind, model=m, tau_ms=t, **b[0]['theta'], held=b[0]['held'], ll_gain=b[0]['ll_gain']) for (m, t), b in zip(CONDITIONS, best)]
    pd.DataFrame(rows).to_csv(paths.results('ratemodel', 'refits_tau.csv'), index=False)


# ---- step 4

def resampled_data():
    """The data's six statistics and square-root length distributions: first all sessions, then N_BOOT resamples."""
    h = pd.read_csv(paths.results('recordings', 'state_lengths_per_session.csv'), dtype={'session': str})
    names = np.sort(h.session.unique())
    monkey = pd.read_csv(paths.results('recordings', 'per_trial.csv'), dtype={'session': str}).groupby('session').monkey.first()[names].values
    rng, W = np.random.default_rng(0), np.zeros((N_BOOT, len(names)))
    for m in np.unique(monkey):
        i = np.flatnonzero(monkey == m)
        np.add.at(W, (np.arange(N_BOOT)[:, None], rng.choice(i, (N_BOOT, len(i)))), 1)
    W = np.r_[np.ones((1, len(names))), W]
    ses = readout.load_data()[0]['all']
    means = W @ np.stack([ses[k] for k in readout.LOSS_SCALE], 1) / len(names)
    lengths = [root(W @ h[h.state == s].pivot(index='session', columns='bin_lo_ms', values='count').loc[names].values) for s in ('on', 'off')]
    return means, lengths


def root(counts):
    q = counts[..., 2:]                                    # states of 40 ms or more
    return np.sqrt(q / q.sum(-1, keepdims=True))


def misfits(model, tau, theta, seed, data):
    """On/Off misfit of one fit to the data and to each resample of the sessions."""
    means, lengths = data
    r = fastmodel.simulate(params(model, tau, theta), N_TEST, seed)
    x, scale = (np.array([d[k] for k in readout.LOSS_SCALE]) for d in (r['stats'], readout.LOSS_SCALE))
    return (((x - means) / scale) ** 2).mean(1) + 50 * sum(((root(h) - q) ** 2).sum(1) for h, q in zip(r['hist'], lengths))


def misfit_table():
    fits, data, rows = pd.read_csv(paths.results('ratemodel', 'refits_tau.csv')), resampled_data(), []
    for kind in ('onoff', 'joint'):
        F = fits[fits.fit == kind]
        L = Parallel(N_JOBS)(delayed(misfits)(r.model, r.tau_ms, {k: r[k] for k in fit.BOUNDS[r.model]}, 15 * 10**8 + s, data)
                             for _, r in F.iterrows() for s in range(N_SEEDS))
        L = np.array(L).reshape(len(F), N_SEEDS, -1)
        ref = L[np.flatnonzero((F.model == 'nmda') & (F.tau_ms == 150))[0]]
        for (_, r), x in zip(F.iterrows(), L):
            ratio = x.mean(0) / ref.mean(0)                                        # all sessions, then the resamples
            noise = (x - ref)[:, 0].std(ddof=1) / N_SEEDS ** 0.5 / ref[:, 0].mean()                 # simulation seeds
            boot = ratio[1:] + noise * np.random.default_rng(1).standard_normal(N_BOOT)
            lo, hi = np.percentile(boot, (2.5, 97.5))
            rows.append(dict(fit=kind, model=r.model, tau_ms=r.tau_ms, misfit=x[:, 0].mean(), ratio=ratio[0],
                             sem=np.hypot(ratio[1:].std(), noise), ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(paths.results('ratemodel', 'misfit_tau.csv'), index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    if sys.argv[1:] != ['misfit']:
        fit_all()
    misfit_table()
