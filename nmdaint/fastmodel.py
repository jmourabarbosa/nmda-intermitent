"""Compiled (numba) version of the rate model, its read-out and the fit loss, for the many refits of
scripts/refit_tau.py. Same definitions as ratemodel.py (equations, dips), readout.py (noise, gain, loss) and onoff.py
(thresholds, labelling, statistics); its random numbers differ. evaluate(p, n, seed) takes parameters of
ratemodel.params with dt = 0.2 ms.

Not in ratemodel.py: with tau_d > 0 among the parameters, the synapses of the STP model also depress (Tsodyks-Markram;
Mi, Katkov & Tsodyks 2017): the resources x_X of each pool follow dx_X/dt = (1 - x_X) / tau_d - u_X x_X r_X, and
g = beta r_X u_X x_X / U. Used by sbi_model.py.
"""

import functools
import math

import numba as nb
import numpy as np

from . import readout

J = dict(fastmath=True, cache=True)
ORDER = (
    'w_s',
    'w_a',
    'w_I',
    'w_EI',
    'w_ff',
    'I_0',
    'r_max',
    'kappa',
    'beta',
    'tau_r',
    'tau_I',
    'tau_ff',
    'tau_xi',
    'tau_N',
    'U',
    'tau_f',
    'sigma',
    'cue_amp',
    't_pre',
    'cue_dur',
    't_delay',
    'dt',
    'dip_rate',
    'dip_mean',
    'dip_shape',
    'dip_depth',
)


@nb.njit(**J)
def sim(p, stp, n, seed):
    """n trials: returns the rate difference (cued - uncued) in 100 ms windows every 10 ms from -100 ms, held, spontaneous flag"""
    ws, wa, wI, wEI, wff, I0, rm, kap, beta, tr, tI, tff, tx, tN, U, tf, sg, camp, t0, cd, td, dt, dr_, dm, dk, dd, tD = p
    np.random.seed(seed)
    T = int(round((t0 + cd + td) / dt))
    ev = int(round(1 / dt))
    nT = T // ev
    r = int(round(10 / dt))
    a = math.exp(-dt / tx)
    b = math.sqrt(1 - a * a)
    t1 = t0 + cd
    i0 = int(t0) - 150
    nw = (nT - 100 - i0) // 10 + 1
    dw = np.zeros((n, nw))
    held = np.zeros(n)
    pre = np.zeros(n)
    m = np.empty(T)
    d = np.empty(nT)
    cs = np.empty(T + 2 * r + 1)
    for k in range(n):
        m[:] = 1.0
        t = t0 - np.random.random() * 500 + np.random.exponential(1000 / dr_)
        tot = t0 + cd + td
        while t < tot:
            L = np.random.gamma(dk, dm / dk)
            if t + L > t0:
                aa = max(t, t0)
                m[int(aa / dt) : int(min(tot, t + L) / dt)] = 1 - dd
            t += L + np.random.exponential(1000 / dr_)
        cs[0] = 0
        for i in range(T + 2 * r):
            cs[i + 1] = cs[i] + (m[i - r] if r <= i < T + r else 1.0)
        h = r // 2
        for i in range(T):
            m[i] = (cs[i + r - h + r] - cs[i + r - h]) / r
        rc = ru = rI = 1.0
        q = m[0]
        nc = np.random.randn()
        nu = np.random.randn()
        sc = su = 0.0
        uc = uu = U * (1 + tf * 0.001) / (1 + U * tf * 0.001)
        xc_ = xu_ = 1 / (1 + uc * tD * 0.001)       # resources at rest (1 Hz); 1 without depression (tD = 0)
        tail = 0.0
        for i in range(T):
            if stp:
                g = beta * rc * uc / U
                sc = g / (1 + g)
                g = beta * ru * uu / U
                su = g / (1 + g)
            if stp and tD > 0:                      # depression: g x in the place of g = s / (1 - s)
                sc = sc * xc_ / (1 - sc + sc * xc_)
                su = su * xu_ / (1 - su + su * xu_)
            t = i * dt
            if i % ev == 0:
                j = i // ev
                d[j] = rc - ru
                if j >= nT - 100:
                    tail += (uc - uu if stp else sc - su) / 100
                if t >= 100 and t < t0 and (rc > 10 or ru > 10):
                    pre[k] = 1
            c = I0 * m[i] - wff * q - wI * rI
            xc = ws * sc + wa * rc + c + sg * nc + (camp if t0 <= t < t1 else 0.0)
            xu = ws * su + wa * ru + c + sg * nu
            fc = rm / (1 + math.exp(-(xc - 1) / kap))
            fu = rm / (1 + math.exp(-(xu - 1) / kap))
            dI = (wEI * (rc + ru) - rI) / tI
            q += dt * (m[i] - q) / tff
            if stp and tD > 0:
                xc_ += dt * ((1 - xc_) / tD - uc * xc_ * rc * 0.001)
                xu_ += dt * ((1 - xu_) / tD - uu * xu_ * ru * 0.001)
            if stp:
                uc += dt * ((U - uc) / tf + U * (1 - uc) * rc * 0.001)
                uu += dt * ((U - uu) / tf + U * (1 - uu) * ru * 0.001)
            else:
                sc += dt * (-sc + beta * rc * (1 - sc)) / tN
                su += dt * (-su + beta * ru * (1 - su)) / tN
            rc += dt * (fc - rc) / tr
            ru += dt * (fu - ru) / tr
            rI += dt * dI
            nc = nc * a + b * np.random.randn()
            nu = nu * a + b * np.random.randn()
        for w in range(nw):
            dw[k, w] = d[i0 + 10 * w : i0 + 10 * w + 100].mean()
        held[k] = tail > 0.05
    return (dw, held, pre)


@nb.njit(**J)
def noise(n, nw, rho, seed, S=31):
    """eta0, and mean, sd of the 30 shuffles, and the shuffles"""
    np.random.seed(seed)
    e = np.empty((S, nw))
    E0 = np.empty((n, nw))
    M = np.empty((n, nw))
    SD = np.empty((n, nw))
    AL = np.empty((n, S - 1, nw), np.float32)
    w = np.empty(nw + 9)
    q = S - 1
    for k in range(n):
        for s in range(S):
            for i in range(nw + 9):
                w[i] = np.random.randn()
            o = math.sqrt(rho) * np.random.randn()
            c = 0.0
            for i in range(9):
                c += w[i]
            for i in range(nw):
                c += w[i + 9]
                e[s, i] = math.sqrt((1 - rho) / 10) * c + o
                c -= w[i]
        t1 = np.zeros(nw)
        t2 = np.zeros(nw)
        for s in range(1, S):
            t1 += e[s]
            t2 += e[s] ** 2
        E0[k] = e[0]
        M[k] = t1 / q
        SD[k] = np.sqrt((t2 - t1**2 / q) / (q - 1))
        for s in range(1, S):
            AL[k, s - 1] = e[s]
    return (E0, M, SD, AL)


@nb.njit(**J)
def threshold(x0, AL):
    """On threshold per trial; x0: the true trace (signal + noise), which enters each shuffle's reference, as in onoff.null_threshold"""
    n, q, nw = AL.shape
    thr = np.empty(n)
    for k in range(n):
        A = x0[k].copy()
        B = x0[k] ** 2
        big = np.zeros(q)
        for s in range(q):
            for i in range(nw):
                v = float(AL[k, s, i])
                A[i] += v
                B[i] += v * v
        for s in range(q):
            mass = 0.0
            for i in range(10, 151):
                e = float(AL[k, s, i])
                mm = (A[i] - e) / q
                v = (B[i] - e * e - q * mm * mm) / (q - 1)
                z = (e - mm) / math.sqrt(v)
                mass = mass + z if z > 1.96 else 0.0
                if mass > big[s]:
                    big[s] = mass
        thr[k] = np.percentile(big, 95)
    return thr


@nb.njit(**J)
def mu_on(z):
    nb_ = 1200
    lo = z.min()
    hi = z.max()
    h = (hi - lo) / nb_
    c = np.zeros(nb_)
    for v in z.ravel():
        c[min(nb_ - 1, int((v - lo) / h))] += 1
    x = lo + h * (np.arange(nb_) + 0.5)
    N = c.sum()
    cx = np.cumsum(c)
    cxx = np.cumsum(c * x)
    s = cxx[-1] / N
    for _ in range(300):
        i = max(0, min(nb_ - 2, int((s - lo) / h)))
        a = cxx[i] / max(cx[i], 1)
        b = (cxx[-1] - cxx[i]) / max(N - cx[i], 1)
        s2 = (a + b) / 2
        if abs(s2 - s) < 1e-09:
            break
        s = s2
    r = np.where(x < s, 1.0, 0.0)
    prev = -1000000000.0
    mu = np.zeros(2)
    last = False
    for it in range(101):
        w0 = (c * r).sum()
        w1 = N - w0
        m0 = (c * r * x).sum() / w0
        m1 = (c * (1 - r) * x).sum() / w1
        v0 = (c * r * (x - m0) ** 2).sum() / w0 + 1e-06
        v1 = (c * (1 - r) * (x - m1) ** 2).sum() / w1 + 1e-06
        mu[0] = m0
        mu[1] = m1
        if it == 100 or last:
            break
        f0 = w0 / N * np.exp(-0.5 * (x - m0) ** 2 / v0) / np.sqrt(2 * np.pi * v0)
        f1 = w1 / N * np.exp(-0.5 * (x - m1) ** 2 / v1) / np.sqrt(2 * np.pi * v1)
        ll = (c * np.log(f0 + f1 + 1e-300)).sum() / N
        if abs(ll - prev) < 0.001:
            last = True
        prev = ll
        r = f0 / (f0 + f1 + 1e-300)
    return mu.max()


@nb.njit(**J)
def stats(z, thr):
    """labelled 0-1400 ms = columns 10:151, delay = columns 60:151; pooled statistics and per-trial Off measures"""
    n = len(z)
    hist = np.zeros((2, 31))
    cnt = np.zeros(2)
    tot = np.zeros(2)
    fr = np.zeros(2)
    lg = np.zeros(n)
    for k in range(n):
        for s in range(2):
            i = 10
            while i < 151:
                if z[k, i] > 1.96 if s == 0 else z[k, i] < 0.8416:
                    j = i
                    ms = 0.0
                    while j < 151 and (z[k, j] > 1.96 if s == 0 else z[k, j] < 0.8416):
                        ms += z[k, j]
                        j += 1
                    if ms > thr[k] if s == 0 else j - i >= 5:
                        L = (j - i) * 10
                        cnt[s] += 1
                        tot[s] += L
                        hist[s, 30 if L > 600 else min(L // 20, 29)] += 1
                        dl = max(0, j - max(i, 60))
                        fr[s] += dl
                        if s == 1 and dl / 91 > lg[k]:
                            lg[k] = dl / 91
                    i = j
                else:
                    i += 1
    return (cnt / n, tot / np.maximum(cnt, 1), fr / (n * 91), hist, lg)


@functools.lru_cache(None)
def target():
    """The all-units data the model is fitted to: mean decoding strength, pre-cue noise share, statistics, lengths."""
    ses, hist = readout.load_data()
    q = {s: hist['all', s][2:] / hist['all', s][2:].sum() for s in ('on', 'off')}
    return dict(
        mu_on=ses['all']['mu_on'].mean(),
        rho=readout.noise_share()['all'],
        mean={k: ses['all'][k].mean() for k in readout.LOSS_SCALE},
        lengths=q,
    )


def simulate(p, n, seed):
    """n trials read out with the gain that gives the data's decoding strength: the six statistics (stats), counts of
    state lengths (hist: On, Off), per trial the longest Off period and memory held,
    and the fraction of trials with spontaneous activity before the cue (spont)."""
    t = target()
    v = np.array([float(p[k]) for k in ORDER] + [float(p.get('tau_d', 0))])       # tau_d: depression (0: none)
    dw, held, pre = sim(v, p['model'] == 'stp', n, seed % 2**31)
    E0, M, SD, AL = noise(n, dw.shape[1], t['rho'], (seed * 7 + 13) % 2**31)
    mu = [mu_on(((c * dw + E0 - M) / SD)[:, 60:151].copy()) for c in readout.GAIN_GRID]
    gain = readout.gain_for(t['mu_on'], np.maximum.accumulate(mu))
    c, length, frac, hist, longest = stats((gain * dw + E0 - M) / SD, threshold(gain * dw + E0, AL))
    return dict(
        stats=dict(n_on=c[0], n_off=c[1], on_mean=length[0], off_mean=length[1], frac_on=frac[0], frac_off=frac[1]),
        hist=hist,
        longest_off=longest,
        held=held > 0,
        spont=float(pre.mean()),
    )


def evaluate(p, n, seed):
    """simulate, with the misfit to the On/Off statistics (as readout.loss)."""
    t, r = target(), simulate(p, n, seed)
    L = np.mean([((r['stats'][k] - t['mean'][k]) / s) ** 2 for k, s in readout.LOSS_SCALE.items()])
    for h, s in zip(r['hist'], ('on', 'off')):
        q = h[2:]
        L += 50 * ((np.sqrt(q / max(q.sum(), 1)) - np.sqrt(t['lengths'][s])) ** 2).sum()
    return dict(misfit=float(L), **r)
