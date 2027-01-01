"""Which measurements would recover the time constants? Simulations of many plausible parameter sets: how well can log tau be read from their statistics?
Needs an NVIDIA GPU; about 30 min. Exploratory: regression, not the MCMC of the recovery.

1. bank: N_SETS samples of the recovery posteriors (results/sbi/recovery_posterior.csv, run2 and more), uniform in log tau_N or tau_f. For each, N_TRIALS
   trials give the On/Off statistics that are fitted now, more statistics of the decoded trace, and the errors by longest Off period;
   and a silencing experiment gives the fraction of trials with the memory held after one silence of each of the lengths SILENCES.
2. read-out: log tau predicted from MEASUREMENTS by the average of a forest (extra trees) and a small neural network (scikit-learn), cross-validated over
   parameter sets. All statistics have the noise of the recovery (sbi_gpu.RESIDUAL: what the best fits leave to the recordings), unless
   stated; silencing has N_SILENCED trials per length and a systematic error of 5% of the trials.

Writes results/sbi/protocol.csv. The bank is kept in cache/sbi/protocol_MODEL.npz.

usage: python scripts/sbi_protocol.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nmdaint import fastmodel, mcmc, onoff, paths, sbi_model
from sbi_gpu import RESIDUAL

N_SETS, N_TRIALS, N_SILENCED, BATCH = 1600, 6000, 100, 8
SILENCES, BEFORE, AFTER = (50, 100, 200, 400, 800, 1500, 3000, 6000), 400, 400       # ms; BEFORE: from the cue to the silence, AFTER: to the test
MAX_MISFIT, N_COPIES = 12, 6                                                          # sets kept; noisy copies of each training set
TRACE = ('course', 'correlation', 'after_off', 'gain')
MEASUREMENTS = {'On/Off statistics (now)': (('now',), 1, False), 'now, if the model fitted perfectly': (('now',), 0, False),
                'now, other parameters known': (('now',), 1, True), 'now + decoded trace': (('now', *TRACE), 1, False),
                'now + decoded trace + errors': (('now', *TRACE, 'errors'), 1, False), 'now + silencing': (('now', 'silencing'), 1, False)}    # statistics, noise, others known


def trace_statistics(z, held):
    """Statistics of decoded traces z (windows x trials; window i starts 10 i - 100 ms after cue onset)"""
    low, t, d = onoff.OFF_Z, slice(10, 171, 10), z[10:151]
    y = d[50:] - d[50:].mean()
    course = np.r_[z[t].mean(1), z[t].std(1), (z[t] < low).mean(1)]
    correlation = np.r_[[(y[l:] * y[:-l]).mean() / y.var() for l in (5, 10, 15, 20, 30, 40, 50, 60, 80)], y.var()]
    steps, total, count = (3, 8, 13, 20, 30), np.zeros((4, 5)), np.zeros((4, 5))      # strength after the end of an Off period, by its length
    run, longest = np.zeros(d.shape[1], int), np.zeros(d.shape[1], int)
    for i, off in enumerate(d < low):
        end = ~off & (run >= 5)
        b = np.digitize(run[end], (10, 20, 35))
        for j, s in enumerate(steps):
            if i + s < len(d):
                np.add.at(total[:, j], b, d[i + s, end])
                np.add.at(count[:, j], b, 1)
        run = np.where(off, run + 1, 0)
        longest = np.maximum(longest, run)
    b = np.digitize(longest, (10, 20, 30, 45, 60, 90))
    errors = (np.bincount(b, 1 - held, 7) + 0.5) / (np.bincount(b, minlength=7) + 1)
    return dict(course=course, correlation=correlation, after_off=(total / np.maximum(count, 1)).ravel(), errors=errors)


def bank(model):
    """Step 1: dict of arrays (sets x values); x: the parameters"""
    path = paths.cache('sbi', f'protocol_{model}.npz')
    if not os.path.exists(path):
        from nmdaint import gpumodel
        d = pd.read_csv(paths.results('sbi', 'recovery_posterior.csv'))
        x = sbi_model.points(model, d[(d.model == model) & d.fits.isin(('run2', 'more'))])
        b = np.digitize(x[:, 0], np.linspace(*sbi_model.limits(model)[:, 0], 21)) - 1
        x = pd.DataFrame(x).groupby(b, group_keys=False).apply(lambda g: g.sample(min(len(g), N_SETS // 20), random_state=0)).values
        t, out = fastmodel.target(), []
        evaluator = gpumodel.Evaluator(N_TRIALS, t['rho'], 77, BATCH)
        for i in range(0, len(x), BATCH):
            P = gpumodel.rows(model, x[i:i + BATCH])
            stats, hist, _, _, gain = evaluator(model, P, t['mu_on'])
            n = len(P) * N_TRIALS
            dw, e0, t1, t2 = (v[:, :n].copy_to_host().reshape(-1, len(P), N_TRIALS) for v in evaluator.traces)
            z = (gain[:, None] * dw + e0 - t1 / 30) / np.sqrt((t2 - t1 ** 2 / 30) / 29)      # as gpumodel.zscore
            held = evaluator.held[:n].copy_to_host().reshape(len(P), -1)
            out += [dict(now=v, gain=[np.log10(g)], **trace_statistics(z[:, j], held[j])) for j, (v, g) in enumerate(zip(mcmc.vectors(stats, hist), gain))]
        P = gpumodel.rows(model, x)
        silencing = [(gpumodel.rates(model, P, 200, 50 + i, BEFORE + s + AFTER, silence=(BEFORE, BEFORE + s)) > 5).mean(1) for i, s in enumerate(SILENCES)]
        np.savez(path, x=x, silencing=np.transpose(silencing), **{k: np.array([o[k] for o in out]) for k in out[0]})
    d = dict(np.load(path))
    ok = np.isfinite(d['now']).all(1) & (mcmc.misfit(d['now'], mcmc.recordings()) < MAX_MISFIT)
    return {k: v[ok] for k, v in d.items()}


def recover(d, j, statistics, noise, others):
    """Step 2: R2 of log tau (column j of the parameters)"""
    rng, tau, p = np.random.default_rng(0), d['x'][:, j], np.zeros(len(d['x']))
    sd_now = np.sqrt(RESIDUAL) * mcmc.WEIGHT
    relative = np.median(sd_now[:6] / d['now'][:, :6].std(0))                         # of the other statistics: as the On/Off statistics, relative to their spread

    def measure(i):
        out = []
        for k in statistics:
            if k == 'silencing':
                q = np.clip(d[k][i] + rng.normal(0, 0.05, d[k][i].shape), 0, 1)
                out.append(rng.binomial(N_SILENCED, q) / N_SILENCED)
            else:
                out.append(d[k][i] + noise * rng.normal(size=d[k][i].shape) * (sd_now if k == 'now' else relative * d[k].std(0)))
        return np.concatenate(out + [np.delete(d['x'][i], j, 1)] * others, 1)

    for a, b in KFold(5, shuffle=True, random_state=0).split(tau):
        a = np.tile(a, N_COPIES)
        train, test = measure(a), measure(b)
        for m in (ExtraTreesRegressor(200, min_samples_leaf=15, max_features=0.4, n_jobs=-1, random_state=0),
                  make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=3.0, early_stopping=True, random_state=0))):
            p[b] += m.fit(train, tau[a]).predict(test) / 2
    return 1 - ((tau - p) ** 2).mean() / tau.var()


if __name__ == '__main__':
    out = []
    for model, names in sbi_model.PRIOR.items():
        d = bank(model)
        for j, k in enumerate(names):
            if k.startswith('tau'):
                out += [dict(model=model, parameter=k, measurements=m, sets=len(d['x']), r2=recover(d, j, *v)) for m, v in MEASUREMENTS.items()]
    pd.DataFrame(out).to_csv(paths.results('sbi', 'protocol.csv'), index=False, float_format='%.3f')
