"""python sbi_group.py fit|final|more|errors nmda|stp|stpd [wide]: inference on the mean On/Off statistics of the sessions, with a synthetic (Gaussian) likelihood.
fit: rounds of simulations. Networks learn the statistics, and whether the memory is held, from the parameters; every round
adds simulations at posterior samples and at the best parameters of every time constant. The first round starts from usable
sets of sbi_run.py and the direct fits (refits_tau.csv).
final: posterior samples simulated anew and reweighted by their real likelihood; best fit per time constant; calibration; samples for
`sbi_run.py errors MODEL --tag group`.
more: two large batches of posterior samples, simulated and reweighted by their real likelihood (the networks learn from the first
batch before the second), then calibration. errors: error rate per longest Off period predicted by the reweighted samples.
stpd: STP with synaptic depression (sbi_depression.py) and U free; `fit stpd wide` starts around the samples of `more stp wide`.
wide: background input I_0 from 0.5 instead of 1.1; goes on from the simulations of the narrower range (outputs: groupwide).
Likelihood: data = model + sampling error of the sessions' mean (bootstrap within monkeys) + model error, with the relative
sizes of readout.loss and an unknown scale s, inferred with the parameters."""
import os
import sys

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sbi.inference.posteriors import MCMCPosterior
from sbi.utils import BoxUniform, mcmc_transform
from sklearn.neural_network import MLPClassifier, MLPRegressor

import sbi_model as S
from nmdaint import fit, paths, ratemodel, readout

N_FIRST, N_ROUND, ROUNDS, N = 2400, 1200, 8, 1000                      # simulations (first round, others), rounds, trials
TAG = ''.join(sys.argv[3:])                                             # '' or 'wide'
if TAG == 'wide':
    for q in S.PRIOR.values():
        q['I_0'] = (0.5, q['I_0'][1])
    ROUNDS = 10 if 'stpd' in sys.argv else 5
BATCHES = (1, 2, 3) if 'stpd' in sys.argv else (1, 2)
N_MORE, CHUNK, N_CAL, N_DRAWS, N_ERR = 5000, 500, 60, 400, 10000      # more: samples per batch, per save, calibration; errors: samples, trials
JOBS = int(os.environ.get('SBI_JOBS', os.cpu_count()))                  # cores; the results do not depend on it
CHUNK, HELD = max(CHUNK, 20 * JOBS), max(40, 4 * JOBS)                 # simulations between two saves
LOG_S = np.log((0.05, 3.0))                                            # model error, in units of the misfit (readout.loss)^(1/2)
W = np.r_[6 * np.array(list(readout.LOSS_SCALE.values())) ** 2, np.full(22, 1 / 50)]       # misfit = sum((x - data)^2 / W)
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
xo, _, monkey = S.observed()
MU = xo[:, 28].mean()
obs = xo[:, :28].mean(0)


def session_cov(n=5000):
    rng = np.random.default_rng(0)
    b = [xo[np.concatenate([rng.choice(np.flatnonzero(monkey == g), (monkey == g).sum()) for g in np.unique(monkey)]), :28].mean(0) for _ in range(n)]
    return np.cov(np.array(b).T)


COV = session_cov()
EIG = np.linalg.eigh(COV / np.sqrt(W) / np.sqrt(W)[:, None])
misfit = lambda x, o=obs: ((x - o) ** 2 / W).sum(-1)


def loglik(x, logs, o=obs):
    """log N(o; x, COV + s^2 W) for each row; all covariances diagonal in the same basis."""
    v = np.maximum(EIG[0], 0) + np.exp(2 * np.asarray(logs))[:, None]
    return -0.5 * ((((x - o) / np.sqrt(W)) @ EIG[1]) ** 2 / v + np.log(v)).sum(1)


def simulate(model, thetas, seed, n=N):
    return np.array(Parallel(JOBS)(delayed(lambda t, s: S.simulate(model, t, MU, n, s)[0])(t, seed + 10 * i) for i, t in enumerate(thetas)))[:, :28]


def direct_fits(model):
    r = pd.read_csv(paths.results('ratemodel', 'refits_tau.csv'))
    r = r[r.model == model]
    out = []
    for q in r.to_dict('records'):
        p = {**ratemodel.params(model), **{k: q[k] for k in fit.BOUNDS[model]}, 'tau_N' if model == 'nmda' else 'tau_f': q['tau_ms']}
        out.append([np.log(p[k]) if k in S.LOG else p[k] for k in S.PRIOR[model]])
    return np.array(out)


class Emulator:
    def __init__(self, model, theta, x):
        self.lo, self.hi = S.limits(model)
        ok = np.isfinite(x).all(1)
        z = self.z(theta)
        self.m, self.sd = x[ok].mean(0), x[ok].std(0)
        y = (x[ok] - self.m) / np.sqrt(W)
        run = lambda f, *a: f.fit(*a)
        nets = Parallel(JOBS)([delayed(run)(MLPRegressor(hidden_layer_sizes=(128, 128), activation='tanh', alpha=1e-3, early_stopping=True, n_iter_no_change=30, max_iter=1500, random_state=k),
                                         z[ok], y) for k in range(6)]
                           + [delayed(run)(MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-2, early_stopping=True, max_iter=1000, random_state=k), z, ok) for k in range(2)])
        self.nets, self.valid = ([[np.array(q) for q in zip(*(getattr(n, a) for n in g))] for a in ('coefs_', 'intercepts_')] for g in (nets[:6], nets[6:]))

    z = lambda self, th: 2 * (np.asarray(th) - self.lo) / (self.hi - self.lo) - 1

    def forward(self, nets, th, f):                                    # all networks of an ensemble at once
        h = self.z(th)[None]
        for i, (c, b) in enumerate(zip(*nets)):
            h = (f(h) if i else h) @ c + b[:, None]
        return h

    def x(self, th):
        return self.forward(self.nets, th, np.tanh).mean(0) * np.sqrt(W) + self.m

    def logvalid(self, th):
        return np.log((1 / (1 + np.exp(-self.forward(self.valid, th, lambda h: np.maximum(h, 0))[..., 0]))).mean(0) + 1e-6)

    def score(self, th):                                               # low: good
        return misfit(self.x(th)) - self.logvalid(th)


def posterior(model, em, o=obs, n=2000, chains=40, seed=0):
    """samples of the parameters and log s (sbi's slice sampler; uniform prior, memory held)"""
    torch.manual_seed(seed), torch.set_num_threads(1)
    prior = BoxUniform(T(np.r_[em.lo, LOG_S[0]]), T(np.r_[em.hi, LOG_S[1]]))

    def potential(th, x_o=None):
        q = th.detach().numpy().astype(float).reshape(-1, len(em.lo) + 1)
        inside = ((q[:, :-1] >= em.lo) & (q[:, :-1] <= em.hi)).all(1) & (q[:, -1] >= LOG_S[0]) & (q[:, -1] <= LOG_S[1])
        return T(np.where(inside, loglik(em.x(q[:, :-1]), q[:, -1], o) + em.logvalid(q[:, :-1]), -1e10))

    post = MCMCPosterior(potential, prior, theta_transform=mcmc_transform(prior), method='slice_np_vectorized', num_chains=chains,
                         warmup_steps=100, thin=3, init_strategy='resample')
    return post.sample((n,), x=T(o)[None], show_progress_bars=False).numpy().astype(float)


def profile(model, em, theta, x, rng, k=1, axis=0):
    """the k best parameter sets of the emulator at each time constant (random search around the best sets so far)"""
    ok = np.isfinite(x).all(1)
    base = theta[ok][np.argsort(misfit(x[ok]))[:400]]
    taus = np.linspace(em.lo[axis], em.hi[axis], 15)
    out = []
    for t in taus:
        q = np.r_[base, theta[ok][np.argsort(misfit(x[ok]) + 40 * (theta[ok][:, axis] - t) ** 2)[:400]]]
        for width in (0.1, 0.05, 0.02, 0.01):
            c = np.clip(np.repeat(q, 10, 0) + width * (em.hi - em.lo) * rng.standard_normal((10 * len(q), len(em.lo))), em.lo, em.hi)
            c = np.r_[c, q]
            c[:, axis] = t
            q = c[np.argsort(em.score(c))[:200]]
        out.append(q[rng.choice(40, k, replace=False)] if k > 1 else q[:1])
    return np.exp(taus), np.array(out)


def main_fit(model):
    f, rng = paths.cache('sbi', f'group{TAG}_{model}.npz'), np.random.default_rng(0)
    lo, hi = S.limits(model)
    if os.path.exists(f):
        d = np.load(f)
        theta, x, r0 = d['theta'], d['x'], int(d['round'])
    elif model == 'stpd':                                              # samples of the model without depression, jittered, over all tau_d and U
        q, _, w = combined('stp')
        q, k = q[rng.choice(len(q), 6000, p=w), :-1], np.arange(6000) < 1500
        theta = np.c_[q[:, :2], np.zeros((6000, 2)), q[:, 2:]] + 0.1 * (hi - lo) * rng.standard_normal((6000, len(lo)))
        theta[:, 1:4] = rng.uniform(np.r_[np.log(0.5), lo[2:4]], hi[1:4], (6000, 3))
        theta[k, 1:4] = np.c_[q[k, 1], rng.uniform(lo[2], np.log(10), k.sum()), np.log(0.3) + 0.3 * rng.standard_normal(k.sum())]
        theta = np.clip(theta, lo, hi)
        x, r0 = simulate(model, theta, 10**6), 0
        np.savez(f, theta=theta, x=x, round=0)
    elif TAG:                                                          # the good sets again with I_0 anywhere in the new range, others jittered
        d = np.load(paths.cache('sbi', f'group_{model}.npz'))
        good = d['theta'][np.argsort(np.nan_to_num(misfit(d['x']), nan=np.inf))[:1000]]
        new = np.clip(good[rng.integers(len(good), size=N_FIRST)] + 0.1 * (hi - lo) * rng.standard_normal((N_FIRST, len(lo))), lo, hi)
        new[:, -1] = rng.uniform(lo[-1], 1.2, N_FIRST)
        theta, x, r0 = np.r_[d['theta'], new], np.r_[d['x'], simulate(model, new, 9 * 10**6)], 0
        np.savez(f, theta=theta, x=x, round=0)
    else:
        d = np.load(paths.cache('sbi', f'sims_{model}.npz'))
        ok = np.isfinite(d['x']).all(1)
        q = d['theta'][ok]
        near = np.argsort(misfit(d['x'][ok][:, :28]))[:len(q) // 3]
        F = direct_fits(model)
        theta = np.r_[q[rng.choice(near, N_FIRST // 3, replace=False)], q[rng.choice(len(q), N_FIRST // 6, replace=False)], F,
                      np.clip(F[rng.integers(len(F), size=N_FIRST // 2)] + rng.choice((0.03, 0.1), (N_FIRST // 2, 1)) * (hi - lo) * rng.standard_normal((N_FIRST // 2, len(lo))), lo, hi)]
        x, r0 = simulate(model, theta, 10**6), 0
        np.savez(f, theta=theta, x=x, round=0)
    for r in range(r0, ROUNDS + 1):
        em = Emulator(model, theta, x)
        s = posterior(model, em)
        q = np.exp(np.percentile(s[:, 0], (2.5, 50, 97.5))).round()
        print(f'round {r}: {len(x)} sets, usable {np.isfinite(x).all(1).mean():.2f} | time constant {q} | {'tau_d ' + str(np.exp(np.percentile(s[:, 2], (2.5, 50, 97.5))).round()) + ' | ' if model == 'stpd' else ''}model error {np.exp(np.median(s[:, -1])):.2f} | best misfit {np.nanmin(misfit(x)):.2f}', flush=True)
        if r == ROUNDS:
            break
        taus, p = profile(model, em, theta, x, rng, 40, 2 * (r % 2) if model == 'stpd' else 0)
        new = np.r_[s[rng.choice(len(s), N_ROUND - 600, replace=False), :-1], p.reshape(-1, len(lo))]
        y = simulate(model, new, 10**6 * (r + 2))
        ok = np.isfinite(y).all(1)
        print(f'   new sets usable {ok.mean():.2f} | misfit simulated {np.median(misfit(y[ok])):.2f}, emulator {np.median(misfit(em.x(new[ok]))):.2f}, error of the emulator {np.median(misfit(em.x(new[ok]), y[ok])):.2f}', flush=True)
        theta, x = np.r_[theta, new], np.r_[x, y]
        np.savez(f, theta=theta, x=x, round=r + 1)


def main_final(model):
    d = np.load(paths.cache('sbi', f'group{TAG}_{model}.npz'))
    theta, x, rng = d['theta'], d['x'], np.random.default_rng(1)
    em = Emulator(model, theta, x)
    s = posterior(model, em)
    q = s[rng.choice(len(s), 600, replace=False)]
    y = simulate(model, q[:, :-1], 5 * 10**7, 2000)                    # the samples themselves, simulated
    ok = np.isfinite(y).all(1)
    lw = np.where(ok, loglik(np.nan_to_num(y), q[:, -1]) - loglik(em.x(q[:, :-1]), q[:, -1]) - em.logvalid(q[:, :-1]), -np.inf)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    k = rng.choice(len(q), 2000, p=w)
    ci = lambda v: np.exp(np.percentile(v, (50, 2.5, 97.5))).round()
    print(f'time constant: median, 95% {ci(s[:, 0])} | reweighted by the simulations {ci(q[k, 0])}, effective samples {1 / (w ** 2).sum():.0f} of {len(q)}')
    print(f'samples that break the constraint {1 - ok.mean():.2f} | misfit of the samples: median {np.median(misfit(y[ok])):.2f}, 95% {np.percentile(misfit(y[ok]), (2.5, 97.5)).round(2)}', flush=True)
    F = direct_fits(model)
    yf = simulate(model, F, 6 * 10**7, 4000)
    print('direct fits, misfit', dict(zip(np.exp(F[:, 0]).round().astype(int).tolist(), misfit(yf).round(2).tolist())), flush=True)
    taus, p = profile(model, em, theta, x, rng, 6)
    g = simulate(model, p.reshape(-1, p.shape[-1]), 7 * 10**7, 2000).reshape(*p.shape[:2], 28)
    L = np.where(np.isfinite(g).all(2), misfit(g), np.inf)
    best = p[np.arange(15), L.argmin(1)]
    g2 = np.array([simulate(model, best, 8 * 10**7 + 10**6 * j, 4000) for j in range(2)])        # new seeds: no selection bias
    prof = misfit(g2)
    for t, v in zip(taus, prof.T):
        print(f'best fit at {t:6.0f} ms: misfit {v.mean():.2f} +- {v.std(ddof=1) / 2 ** .5:.2f}')
    np.savez(paths.cache('sbi', f'groupfinal{TAG}_{model}.npz'), samples=s, checked=q, x=y, weights=w, taus=taus, profile=prof, best=best, bestx=g2, direct=F, directx=yf)
    np.savez(paths.cache('sbi', f'samples_{model}_group{TAG}.npz'), theta=np.tile(q[k, :-1], (len(xo), 1, 1)))         # for sbi_run.py errors --tag group
    ranks = []                                                         # calibration around the data: truth = posterior samples
    for j in rng.choice(np.flatnonzero(ok), 40, replace=False):
        o = y[j] + rng.multivariate_normal(np.zeros(28), COV + np.diag(np.exp(2 * q[j, -1]) * W))
        ranks.append((o, q[j, 0]))
    P = Parallel(JOBS)(delayed(posterior)(model, em, o, 300, 20, i) for i, (o, _) in enumerate(ranks))
    u = np.array([(a[:, 0] < t).mean() for a, (_, t) in zip(P, ranks)])
    print(f'calibration: truth inside the 95% interval {((u > .025) & (u < .975)).mean():.2f}, inside 50% {((u > .25) & (u < .75)).mean():.2f}, correlation {np.corrcoef([np.median(a[:, 0]) for a in P], [t for _, t in ranks])[0, 1]:.2f}')


def main_more(model):
    d = np.load(paths.cache('sbi', f'group{TAG}_{model}.npz'))
    theta, x, rng = d['theta'], d['x'], np.random.default_rng(2)
    for b in BATCHES:
        f = paths.cache('sbi', f'groupmore{b}{TAG}_{model}.npz')
        em = Emulator(model, theta, x)
        if os.path.exists(f):
            q, lq, y = (np.load(f)[k] for k in ('q', 'lq', 'y'))
        else:
            q, y = posterior(model, em, n=N_MORE, chains=100, seed=b), np.zeros((0, 28))
            lq = loglik(em.x(q[:, :-1]), q[:, -1]) + em.logvalid(q[:, :-1])
        while len(y) < len(q):
            y = np.r_[y, simulate(model, q[len(y):len(y) + CHUNK, :-1], 10**8 * (b + 1) + 10 * len(y), 2000)]
            np.savez(f, q=q, lq=lq, y=y)
            w = weights(q[:len(y)], lq[:len(y)], y)
            print(f'batch {b}: {len(y)} simulated, usable {np.isfinite(y).all(1).mean():.2f}, effective samples {1 / (w ** 2).sum():.0f}', flush=True)
        theta, x = np.r_[theta, q[:, :-1]], np.r_[x, y]
    q, y, w = combined(model)
    k, ok = rng.choice(len(q), 20000, p=w), np.isfinite(y).all(1)
    for i, v in enumerate(S.PRIOR[model]):
        print(f'{v}: median, 95%', (np.exp if v in S.LOG else np.array)(np.percentile(q[k, i], (50, 2.5, 97.5))).round(3))
    print(f'effective samples {1 / (w ** 2).sum():.0f}, largest weight {w.max():.3f}')
    print(f'misfit: median, 95% {np.percentile(misfit(y[k]), (50, 2.5, 97.5)).round(2)}', flush=True)
    j = rng.choice(np.flatnonzero(ok), N_CAL, replace=False)            # calibration around the data: truth = posterior samples
    o = [y[i] + rng.multivariate_normal(np.zeros(28), COV + np.diag(np.exp(2 * q[i, -1]) * W)) for i in j]
    P = Parallel(JOBS)(delayed(posterior)(model, em, v, 300, 20, i) for i, v in enumerate(o))
    u = np.array([(a[:, 0] < t).mean() for a, t in zip(P, q[j, 0])])
    print(f'calibration: truth inside the 95% interval {((u > .025) & (u < .975)).mean():.2f}, inside 50% {((u > .25) & (u < .75)).mean():.2f}, mean rank {u.mean():.2f}')


def weights(q, lq, y):
    lw = np.where(np.isfinite(y).all(1), loglik(np.nan_to_num(y), q[:, -1]) - lq, -np.inf)
    w = np.exp(lw - lw.max())
    return w / w.sum()


def combined(model):
    """all batches, each weighted by its number of effective samples"""
    B = [np.load(paths.cache('sbi', f'groupmore{b}{TAG}_{model}.npz')) for b in (BATCHES if model == 'stpd' else (1, 2))]
    w = [weights(d['q'], d['lq'], d['y']) for d in B]
    ess = np.array([1 / (v ** 2).sum() for v in w])
    return np.concatenate([d['q'] for d in B]), np.concatenate([d['y'] for d in B]), np.concatenate([v * e for v, e in zip(w, ess)]) / ess.sum()


def held_by_bin(model, theta, seed):
    """fraction of trials holding the memory per bin of the longest Off period, one row per session (one simulation, read out for each)"""
    dw, held, _ = S.run(model, S.params(model, theta), N_ERR, seed)
    E0, M, SD, AL = S.noise(N_ERR, dw.shape[1], seed + 1)
    mus = np.maximum.accumulate([S.fm.mu_on(((c * dw + E0 - M) / SD)[:, 60:151].copy()) for c in readout.GAIN_GRID])
    H = np.full((len(xo), S.B.NB), np.nan)
    for i, mu in enumerate(xo[:, 28]):
        if mus[0] <= mu <= mus[-1]:
            x0 = readout.gain_for(mu, mus) * dw + E0
            bins, h = S.B.bins(S.fm.stats((x0 - M) / SD, S.fm.threshold(x0, AL))[4]), 1.0
            for k in range(S.B.NB):                                    # a bin with few simulated trials leans on the one before
                h = H[i, k] = (held[bins == k].sum() + 5 * h) / ((bins == k).sum() + 5)
    return H


def main_errors(model):
    q, _, w = combined(model)
    k, c = np.unique(np.searchsorted(np.cumsum(w), (np.arange(N_DRAWS) + 0.5) / N_DRAWS), return_counts=True)       # systematic resampling
    f = paths.cache('sbi', f'groupheld{TAG}_{model}.npz')
    H = np.load(f)['H'] if os.path.exists(f) and np.array_equal(np.load(f)['theta'], q[k]) else np.zeros((0, len(xo), S.B.NB))
    while len(H) < len(k):
        H = np.r_[H, Parallel(JOBS)(delayed(held_by_bin)(model, q[i, :-1], 7 * 10**8 + 10 * int(i)) for i in k[len(H):len(H) + HELD])]
        np.savez(f, H=H, theta=q[k], count=c)
        print(len(H), 'of', len(k), flush=True)


if __name__ == '__main__':
    {'fit': main_fit, 'final': main_final, 'more': main_more, 'errors': main_errors}[sys.argv[1]](sys.argv[2])
