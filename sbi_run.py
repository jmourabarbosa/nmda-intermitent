"""python sbi_run.py simulate|train|check|infer|control|poolcheck|ppc|errors MODEL [N] [--tag T] [--half] [--min_held H] [--seeds K] [--drop i,j]
MODEL: nmda or stp; N: parameter sets to simulate, or posterior samples per session (ppc, errors). train variants, saved
under --tag: half of the simulations, a stricter memory constraint, an ensemble of K networks, summary features left out."""
import argparse

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sbi.diagnostics import check_sbc
from sbi.inference import NPE, EnsemblePosterior
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

import sbi_model as S
from nmdaint import paths

a = argparse.ArgumentParser()
a.add_argument('task'), a.add_argument('model', choices=('nmda', 'stp')), a.add_argument('n', type=int, nargs='?')
a.add_argument('--tag', default=''), a.add_argument('--without', default=''), a.add_argument('--half', action='store_true'), a.add_argument('--seeds', type=int, default=1)
a.add_argument('--min_held', type=float, default=S.MIN_HELD), a.add_argument('--drop', default=''), a.add_argument('--net', default='maf')
a = a.parse_args()
torch.set_num_threads(1)                                               # small networks: more threads only compete
task, model = a.task, a.model
SIM = ('part', 'partlow', 'sims')                                                 # shared by all variants of the training
FILE = lambda name: paths.cache('sbi', f'{name}_{model}' + (f'_{a.tag}' if a.tag and name not in SIM else ''))
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
N_TEST = 300                                                           # valid simulations kept out of the training


def simulations(min_held=a.min_held):
    d = np.load(FILE('sims') + '.npz')
    ok = np.isfinite(d['x']).all(1) & (d['x'][:, -1] >= min_held)
    return d['theta'][ok], d['x'][ok, :-1]


def load():
    d = torch.load(FILE('posterior') + '.pt', weights_only=False)
    global KEEP
    KEEP = d['keep']
    return d['posterior']


KEEP = np.setdiff1d(np.arange(30), [int(i) for i in a.drop.split(',') if i])         # the summary features the network sees
GRID = np.linspace(*(l[0] for l in S.limits(model)), 41)                             # time constant (log)
TAU = np.exp((GRID[1:] + GRID[:-1]) / 2)


def sample(post, x, n):
    """Posterior samples of each row of x: (rows, n, parameters)."""
    return np.array([post.sample((n,), x=T(q[KEEP]), show_progress_bars=False).numpy() for q in x])


def log_prior(theta, x, mu):
    """Log prior of the time constant per bin of GRID given decoding strength mu. Uniform before the constraint (memory
    held), not after it: estimated from the usable simulations with a similar mu (cubic fit to the log counts)."""
    c = np.histogram(theta[np.abs(x[:, -2] - mu) < 0.5, 0], GRID)[0] + 0.5
    f = np.polyval(np.polyfit(np.linspace(-1, 1, 40), np.log(c), 3, w=np.sqrt(c)), np.linspace(-1, 1, 40))
    return f - np.log(np.exp(f).sum())


def pool(s, xo, theta, x):
    """One time constant shared by sessions (samples s, summaries xo): product of the posteriors, each divided by the
    prior, times the prior once. Returns the pooled posterior, corrected and uncorrected (prior counted per session)."""
    dens = np.array([np.histogram(q[:, 0], GRID)[0] + 1 for q in s], float)          # +1: no session vetoes a bin alone
    logp = np.log(dens / dens.sum(1, keepdims=True))
    prior = np.array([log_prior(theta, x, q[-2]) for q in xo])
    norm = lambda l: np.exp(l - l.max()) / np.exp(l - l.max()).sum()
    return norm((logp - prior).sum(0) + prior.mean(0)), norm(logp.sum(0))


def interval(p):
    c = np.cumsum(p)
    return np.r_[TAU[p.argmax()], TAU[np.minimum(np.searchsorted(c, (.025, .975)), 39)]].round()


if task == 'simulate':                                                 # saved in parts, so a stopped run can go on
    n, part = a.n, 1000                                                # n: sets above the first lower limit of the time constant
    lo, hi = S.limits(model)
    first = lo.copy()
    first[0] = np.log(S.FIRST_LIMIT[model])
    theta = [np.random.default_rng(0).uniform(first, hi, (n, len(lo)))]
    if first[0] > lo[0]:                                               # the widened part, at the same density: uniform over the whole range
        top = hi.copy()
        top[0] = first[0]
        theta.append(np.random.default_rng(1).uniform(lo, top, (int(round(n * (first[0] - lo[0]) / (hi[0] - first[0]))), len(lo))))
    x = []
    for name, th, seed0 in zip(('part', 'partlow'), theta, (0, 10**8)):
        for i in range(0, len(th), part):
            f = FILE(name) + f'_{i}.npy'
            try:
                x.append(np.load(f))
            except FileNotFoundError:
                x.append(np.array(Parallel(-1)(delayed(S.draw)(model, th[j], seed0 + j) for j in range(i, min(i + part, len(th))))))
                np.save(f, x[-1])
            print(name, i + len(x[-1]), 'valid', np.isfinite(x[-1]).all(1).mean(), flush=True)
    theta, x = np.concatenate(theta), np.concatenate(x)
    mix = np.random.default_rng(2).permutation(len(x))                 # the sets kept for the checks come from the whole range
    np.savez(FILE('sims') + '.npz', theta=theta[mix], x=x[mix])

if task == 'train':
    theta, x = simulations()
    end = N_TEST + (len(theta) - N_TEST) // (2 if a.half else 1)
    lo, hi = S.limits(model)

    def train(seed):
        torch.manual_seed(seed), torch.set_num_threads(1)
        prior = BoxUniform(T(lo), T(hi))                               # parameters mapped to an unbounded space: no posterior mass outside the prior
        net = posterior_nn(a.net, z_score_theta='transform_to_unconstrained', x_dist=prior)
        inference = NPE(prior, density_estimator=net, show_progress_bars=False)
        inference.append_simulations(T(theta[N_TEST:end]), T(x[N_TEST:end][:, KEEP])).train()
        return inference.build_posterior(), inference.summary['best_validation_loss'][-1]

    posts, val = zip(*Parallel(min(4, a.seeds))(delayed(train)(i) for i in range(a.seeds)))
    torch.save(dict(posterior=posts[0] if a.seeds == 1 else EnsemblePosterior(list(posts)), keep=KEEP), FILE('posterior') + '.pt')
    print('trained on', end - N_TEST, '| validation loss of each network', np.round(val, 3))

if task == 'check':
    theta, x = simulations()
    post, xo = load(), S.observed()[0]
    names = list(S.PRIOR[model])
    s = sample(post, x[:N_TEST], 1000)
    ranks = T((s < theta[:N_TEST, None]).sum(1))                       # as run_sbc, which cannot take an ensemble's samples per row
    r = check_sbc(ranks, T(theta[:N_TEST]), T(s[:, 0]), num_posterior_samples=1000)
    print('calibration, p per parameter (small: badly calibrated)', dict(zip(names, r['ks_pvals'].numpy().round(3))))
    lo, hi = np.percentile(s, (2.5, 97.5), axis=1)
    print('true value inside the 95% interval', dict(zip(names, ((theta[:N_TEST] > lo) & (theta[:N_TEST] < hi)).mean(0).round(2))))
    print('recovery, correlation true-estimated', dict(zip(names, [round(float(np.corrcoef(p, q)[0, 1]), 2) for p, q in zip(np.median(s, 1).T, theta[:N_TEST].T)])))
    # each session against simulations with a similar decoding strength (the sessions together are no draw from the prior)
    from sklearn.covariance import LedoitWolf
    p, zs = [], []
    for q in xo:
        near = x[np.argsort(np.abs(x[:, -2] - q[-2]))[:1000]][:, KEEP[KEEP < 28]]
        d, f = q[KEEP[KEEP < 28]], LedoitWolf().fit(near)
        p.append((f.mahalanobis(near) >= f.mahalanobis(d[None])).mean())
        zs.append((d - near.mean(0)) / near.std(0))
    print('each session unlike the simulations, p', np.round(p, 3), '| sessions with p < 0.05:', int((np.array(p) < 0.05).sum()), 'of', len(p))
    print('mean z of the data per feature', dict(zip(KEEP[KEEP < 28].tolist(), np.mean(zs, 0).round(1).tolist())))

if task == 'infer':
    xo, names, monkey = S.observed()
    post = load()
    theta, x = simulations()
    torch.manual_seed(1)
    s = sample(post, xo, 2000)                                         # sessions x samples x parameters
    np.savez(FILE('samples') + '.npz', theta=s, session=np.array(names, 'U'), monkey=np.array(monkey, 'U'))
    q = np.exp(np.percentile(s[:, :, 0], (50, 2.5, 97.5), axis=1)).round()
    print(pd.DataFrame(dict(session=names, monkey=monkey, tau_median=q[0], lo=q[1], hi=q[2])).to_string(index=False))
    for g in ('A', 'H', 'J', 'all'):
        m = np.ones(len(names), bool) if g == 'all' else monkey == g
        new, old = pool(s[m], xo[m], theta, x)
        print(g, 'shared time constant: best, 95%', interval(new), '| with the prior counted once per session', interval(old))
        np.save(FILE(f'pooled_{g}') + '.npy', new)
    lo, hi = S.limits(model)
    edge = ((s < lo + 0.05 * (hi - lo)) | (s > hi - 0.05 * (hi - lo))).mean((0, 1))
    print('samples in the outer 10% of the prior range', dict(zip(S.PRIOR[model], edge.round(2))))

if task == 'control':                                                  # for errors --tag prior: usable parameter sets not fitted to the data
    theta, xo = simulations()[0], S.observed()[0]
    np.savez(FILE('samples') + '.npz', theta=theta[np.random.default_rng(3).integers(len(theta), size=(len(xo), 2000))])

if task == 'poolcheck':                                                # 25 simulated sessions that share a time constant: is it recovered?
    post, xo = load(), S.observed()[0]
    theta, x = simulations()
    lo, hi = S.limits(model)
    rng = np.random.default_rng(5)
    for f in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85):
        got = []
        while len(got) < 25:                                           # the other parameters differ between sessions
            th = rng.uniform(lo, hi, (200, len(lo)))
            th[:, 0] = lo[0] + f * (hi[0] - lo[0])
            r = np.array(Parallel(-1)(delayed(S.draw)(model, t, int(k)) for t, k in zip(th, rng.integers(10**8, 2 * 10**8, 200))))
            got += list(r[np.isfinite(r).all(1) & (r[:, -1] >= a.min_held), :-1])
        q = np.array(got[:25])
        new, old = pool(sample(post, q, 1000), q, theta, x)
        print('true', np.exp(th[0, 0]).round(), '| pooled: best, 95%', interval(new), '| prior counted per session', interval(old), flush=True)

if task == 'ppc':                                                      # On/Off statistics of the posterior samples against the data
    n = a.n or 40
    draws, (xo, names, _) = np.load(FILE('samples') + '.npz')['theta'], S.observed()
    r = np.array([q[0] for q in Parallel(-1)(delayed(S.simulate)(model, draws[i, j], xo[i, -2], int(round(np.exp(xo[i, -1]))), 10**6 * i + j + 7)
                                             for i in range(len(names)) for j in range(n))]).reshape(len(names), n, -1)
    np.savez(FILE('ppc') + '.npz', sim=r, data=xo)
    print('posterior samples that break the constraint', np.isnan(r[:, :, 0]).mean().round(3))
    lo, hi = np.nanpercentile(r, (2.5, 97.5), axis=1)
    lab = list(S.readout.LOSS_SCALE) + [f'{s} {20 * e} ms' for s in ('On', 'Off') for e in S.EDGES]
    print(pd.DataFrame(dict(feature=lab, data=xo[:, :28].mean(0), model=np.nanmean(r, (0, 1))[:28],
                            sessions_inside_95=((xo >= lo) & (xo <= hi)).mean(0)[:28])).round(3).to_string(index=False))

if task == 'errors':                                                   # errors predicted from the fits to the On/Off states
    n_draws, n_sim = a.n or 40, 2112          # posterior samples per session, trials
    draws, (xo, names, _) = np.load(FILE('samples') + '.npz')['theta'], S.observed()
    t = S.B.select(pd.read_csv(paths.results('recordings', 'per_trial.csv'), dtype={'session': str}))
    b = S.B.bins(t.longest_off.values)
    N = np.array([np.bincount(b[t.session == s], minlength=S.B.NB) for s in names])
    K = np.array([np.bincount(b[t.session == s], weights=t.correct[t.session == s], minlength=S.B.NB) for s in names])
    P0 = np.linspace(0.6, 1, 401)[:, None]

    def predict(i, j):
        """P(correct) per bin in session i for posterior sample j; the session's baseline p0 is the only thing set by its errors."""
        for q in range(j, 2000, n_draws):                              # the next sample if this one does not hold the memory
            _, longest, held = S.simulate(model, draws[i, q], xo[i, -2], n_sim, 10**6 * i + q)
            if held is not None:
                break
        else:
            return np.full(S.B.NB, np.nan)
        bins, h, prev = S.B.bins(longest), np.empty(S.B.NB), 1.0
        for k in range(S.B.NB):                                          # a bin with few simulated trials leans on the one before
            prev = h[k] = (held[bins == k].sum() + 5 * prev) / ((bins == k).sum() + 5)
        p = np.clip(P0 * (h + (1 - h) / 8), 1e-9, 1 - 1e-9)
        return p[(K[i] * np.log(p) + (N[i] - K[i]) * np.log(1 - p)).sum(1).argmax()]

    P = []
    for i in range(len(names)):                                        # saved per session, so a stopped run can go on
        f = FILE(f'errorpart_{n_draws}_{i}') + '.npz'
        if not (paths.os.path.exists(f) and np.array_equal(np.load(f)['draws'], draws[i])):
            np.savez(f, p=np.array(Parallel(-1)(delayed(predict)(i, j) for j in range(n_draws))), draws=draws[i])
        P.append(np.load(f)['p'])
        print('session', i + 1, flush=True)
    P = np.array(P)
    use = ~np.isnan(P).all((1, 2))                                     # a decoding strength the read-out cannot reach gives no prediction
    use[[int(i) for i in a.without.split(',') if i]] = False
    print('sessions left out', *names[~use])
    P, K, N = P[use], K[use], N[use]
    k, n = K.sum(0), N.sum(0)
    ll = lambda p: (k * np.log(p) + (n - k) * np.log(1 - p)).sum()
    pooled = lambda p: (p * N).sum(0) / n                                # predicted P(correct) per bin, all sessions
    sat, flat = ll(k / n), ll(pooled((K.sum(1) / N.sum(1))[:, None]))
    r2 = [1 - (sat - ll(pooled(P[:, j]))) / (sat - flat) for j in range(n_draws)]
    print('error R2: posterior mean', round(1 - (sat - ll(pooled(np.nanmean(P, 1)))) / (sat - flat), 2), '| single draws: median, 95%', np.nanpercentile(r2, (50, 2.5, 97.5)).round(2))
    pd.DataFrame(dict(bin=range(S.B.NB), trials=n, error=1 - k / n, predicted=1 - pooled(np.nanmean(P, 1)), flat=1 - pooled((K.sum(1) / N.sum(1))[:, None]),
                      **dict(zip(('lo', 'hi'), np.nanpercentile([1 - pooled(P[:, j]) for j in range(n_draws)], (2.5, 97.5), axis=0))))).to_csv(FILE('errors') + '.csv', index=False)
