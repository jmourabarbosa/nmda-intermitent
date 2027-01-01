"""fastmodel.evaluate for many parameter sets at once on the GPU (numba-cuda), for scripts/sbi_gpu.py: the trials, the noise of
the decoder, the gain, the On/Off states and their statistics, as in fastmodel.py (sim, noise, mu_on, threshold, stats). Same
definitions; other random numbers, single precision. One thread per trial; in the arrays the trial comes last.

rates: the trials without dips, with the input noise from a given time on, or with one silence (scripts/sbi_noise.py, sbi_protocol.py).
"""
import math

import numpy as np

if not hasattr(np, 'row_stack'):
    np.row_stack = np.vstack                               # removed from numpy, still used by numba-cuda 0.30
from numba import cuda
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_normal_float32 as randn, xoroshiro128p_uniform_float32 as rand

from . import readout, sbi_model
from .fastmodel import ORDER

MAX_DIPS = 128
INHIBITION = np.float32(3)                                 # of the cued population during the silence of `rates`
MODELS = tuple(sbi_model.PRIOR)                            # nmda, stp, stpd
NW, NB, S = 171, 1200, 31                                  # windows of 100 ms every 10 ms from -100 ms; bins of mu_on; noise trace and 30 shuffles
GAINS = readout.GAIN_GRID



def rows(model, x):
    """Points of the inference (rows of x, within sbi_model.limits) as the rows of parameters of the simulator: ORDER and tau_d"""
    P = (sbi_model.params(model, {k: v[i] for k, v in sbi_model.values(model, np.asarray(x)).items()}) for i in range(len(x)))
    return np.array([[float(p[k]) for k in ORDER] + [float(p.get('tau_d', 1))] for p in P], np.float32)


@cuda.jit(device=True)
def expo(st, k, mean):
    return -mean * math.log(1.0 - rand(st, k))


@cuda.jit(device=True)
def gamma(st, k, shape):
    """Marsaglia & Tsang (2000)"""
    a = shape if shape >= 1 else shape + 1
    d = a - 1.0 / 3
    c = 1 / math.sqrt(9 * d)
    while True:
        x = randn(st, k)
        v = (1 + c * x) ** 3
        if v > 0 and math.log(1.0 - rand(st, k)) < 0.5 * x * x + d - d * v + d * math.log(v):
            break
    return d * v if shape >= 1 else d * v * (1.0 - rand(st, k)) ** (1 / shape)


@cuda.jit(fastmath=True)
def sim(model, P, n, T, ev, r, nbin, c0, c1, noisy, s0, s1, st, bins, held, pre):
    """trial k of parameter set k // n; bins: mean of the rate difference in 10 ms bins from t_pre - 150 ms;
    c0, c1: steps of cue onset and offset (integers: t = i dt is not exact in single precision); noisy: step from which the input
    noise acts; s0, s1: steps of a silence, without input and with inhibition of the cued population (none if s0 = s1)"""
    k = cuda.grid(1)
    if k >= held.size:
        return
    f = np.float32
    ws, wa, wI, wEI, wff, I0, rm, kap, beta, tr, tI, tff, tx, tN, U, tf, sg, camp, t0, cd, td, dt, dr_, dm, dk, dd, tD = P[k // n]
    on = cuda.local.array(MAX_DIPS, np.int32)
    off = cuda.local.array(MAX_DIPS, np.int32)
    nd = 0
    tot = t0 + cd + td
    t = t0 - rand(st, k) * f(500) + expo(st, k, f(1000) / dr_)
    while t < tot:
        L = gamma(st, k, dk) * dm / dk
        if t + L > t0 and nd < MAX_DIPS:
            on[nd] = max(c0, int(t / dt))
            off[nd] = int(min(tot, t + L) / dt)
            nd += 1
        t += L + expo(st, k, f(1000) / dr_)
    a = math.exp(-dt / tx)
    b = math.sqrt(f(1) - a * a)
    one, ms = f(1), f(0.001)
    rc = ru = rI = q = one
    nc, nu = randn(st, k), randn(st, k)
    uc = uu = U * (one + tf * ms) / (one + U * tf * ms)
    xc_ = xu_ = one / (one + uc * tD * ms) if model == 2 else one          # without depression the resources stay at 1
    sc = su = f(0)
    tail, acc, spont = f(0), f(0), 0
    i0, nT = int(t0) - 150, T // ev
    h = r // 2
    lead = lag = count = 0                                 # steps in a dip inside the 10 ms window that smooths the input
    for i in range(T):
        e = i - h + r - 1                                  # step that enters the window, step that leaves it
        while lead < nd and off[lead] <= e:
            lead += 1
        if lead < nd and on[lead] <= e < T:
            count += 1
        e -= r
        while lag < nd and off[lag] <= e:
            lag += 1
        if lag < nd and on[lag] <= e:
            count -= 1
        silent = s0 <= i < s1
        m = f(0) if silent else one - dd * f(count) / f(r)
        sn = sg if i >= noisy else f(0)
        if model:
            g = beta * rc * uc * xc_ / U
            sc = g / (one + g)
            g = beta * ru * uu * xu_ / U
            su = g / (one + g)
        if i % ev == 0:
            j = i // ev
            w = j - i0
            if 0 <= w < 10 * nbin:
                acc += rc - ru
                if w % 10 == 9:
                    bins[w // 10, k] = acc / f(10)
                    acc = f(0)
            if j >= nT - 100:
                tail += (uc - uu if model else sc - su) / f(100)
            if j >= 100 and i < c0 and (rc > f(10) or ru > f(10)):
                spont = 1
        c = I0 * m - wff * q - wI * rI
        xc = ws * sc + wa * rc + c + sn * nc + (camp if c0 <= i < c1 else f(0)) - (INHIBITION if silent else f(0))
        xu = ws * su + wa * ru + c + sn * nu
        fc = rm / (one + math.exp(-(xc - one) / kap))
        fu = rm / (one + math.exp(-(xu - one) / kap))
        dI = (wEI * (rc + ru) - rI) / tI
        q += dt * (m - q) / tff
        if model == 2:
            dxc = (one - xc_) / tD - uc * xc_ * rc * ms
            dxu = (one - xu_) / tD - uu * xu_ * ru * ms
            xc_ += dt * dxc
            xu_ += dt * dxu
        if model:
            uc += dt * ((U - uc) / tf + U * (one - uc) * rc * ms)
            uu += dt * ((U - uu) / tf + U * (one - uu) * ru * ms)
        else:
            sc += dt * (-sc + beta * rc * (one - sc)) / tN
            su += dt * (-su + beta * ru * (one - su)) / tN
        rc += dt * (fc - rc) / tr
        ru += dt * (fu - ru) / tr
        rI += dt * dI
        nc = nc * a + b * randn(st, k)
        nu = nu * a + b * randn(st, k)
    held[k] = tail > f(0.05)
    pre[k] = spont


@cuda.jit(fastmath=True)
def noise(rho, st, bins, dw, E0, T1, T2):
    """dw: rate difference in the windows; E0: noise of the trial; T1, T2: sum and sum of squares of its shuffles"""
    k = cuda.grid(1)
    if k >= E0.shape[1]:
        return
    f = np.float32
    c = f(0)
    for i in range(NW + 9):
        c += bins[i, k]
        if i >= 9:
            dw[i - 9, k] = c / f(10)
            c -= bins[i - 9, k]
    for i in range(NW):
        T1[i, k] = T2[i, k] = f(0)
    ring = cuda.local.array(10, np.float32)
    a, b = f(math.sqrt((1 - rho) / 10)), f(math.sqrt(rho))
    for s in range(S):
        o = b * randn(st, k)
        c = f(0)
        for i in range(10):
            ring[i] = f(0)
        for i in range(NW + 9):
            w = randn(st, k)
            c += w - ring[i % 10]
            ring[i % 10] = w
            if i >= 9:
                e = a * c + o
                if s == 0:
                    E0[i - 9, k] = e
                else:
                    T1[i - 9, k] += e
                    T2[i - 9, k] += e * e


@cuda.jit(device=True, fastmath=True)
def zscore(g, dw, e0, t1, t2):
    f = np.float32
    return (g * dw + e0 - t1 / f(30)) / math.sqrt((t2 - t1 * t1 / f(30)) / f(29))


@cuda.jit(fastmath=True)
def extremes(gains, n, dw, E0, T1, T2, lo, hi):
    k = cuda.grid(1)
    if k >= E0.shape[1]:
        return
    for j in range(gains.size):
        a, b = np.float32(1e30), np.float32(-1e30)
        for i in range(60, 151):
            z = zscore(gains[j], dw[i, k], E0[i, k], T1[i, k], T2[i, k])
            a, b = min(a, z), max(b, z)
        cuda.atomic.min(lo, (k // n, j), a)
        cuda.atomic.max(hi, (k // n, j), b)


@cuda.jit(fastmath=True)
def histogram(gains, n, dw, E0, T1, T2, lo, hi, H):
    k = cuda.grid(1)
    if k >= E0.shape[1]:
        return
    s = k // n
    for j in range(gains.size):
        h = (hi[s, j] - lo[s, j]) / np.float32(NB)
        for i in range(60, 151):
            z = zscore(gains[j], dw[i, k], E0[i, k], T1[i, k], T2[i, k])
            cuda.atomic.add(H, (s, j, max(0, min(NB - 1, int((z - lo[s, j]) / h)))), 1)


@cuda.jit
def mixture(lo_, hi_, H, out):
    """fastmodel.mu_on from the histogram: the larger mean of a mixture of two Gaussians (EM started from k-means)"""
    k = cuda.grid(1)
    if k >= out.size:
        return
    s, j = k // out.shape[1], k % out.shape[1]
    lo, h = float(lo_[s, j]), (float(hi_[s, j]) - float(lo_[s, j])) / NB
    N = cx = 0.0
    for i in range(NB):
        N += H[s, j, i]
        cx += H[s, j, i] * (lo + h * (i + 0.5))
    m = cx / N
    for _ in range(300):
        i = max(0, min(NB - 2, int((m - lo) / h)))
        n0 = x0 = 0.0
        for l in range(i + 1):
            n0 += H[s, j, l]
            x0 += H[s, j, l] * (lo + h * (l + 0.5))
        m2 = (x0 / max(n0, 1.0) + (cx - x0) / max(N - n0, 1.0)) / 2
        if abs(m2 - m) < 1e-9:
            break
        m = m2
    prev, last = -1e9, False
    w0 = m0 = m1 = v0 = v1 = 0.0
    for it in range(101):
        a0 = a1 = b0 = b1 = c0 = c1 = ll = 0.0             # weight, sum and sum of squares of the two parts under the current responsibilities
        for l in range(NB):
            c = H[s, j, l]
            x = lo + h * (l + 0.5)
            if it == 0:
                r = 1.0 if x < m else 0.0
            else:
                f0 = w0 / N * math.exp(-0.5 * (x - m0) ** 2 / v0) / math.sqrt(2 * math.pi * v0)
                f1 = (N - w0) / N * math.exp(-0.5 * (x - m1) ** 2 / v1) / math.sqrt(2 * math.pi * v1)
                r = f0 / (f0 + f1 + 1e-300)
                ll += c * math.log(f0 + f1 + 1e-300)
            a0 += c * r
            a1 += c * (1 - r)
            b0 += c * r * x
            b1 += c * (1 - r) * x
            c0 += c * r * x * x
            c1 += c * (1 - r) * x * x
        w0, m0, m1 = a0, b0 / a0, b1 / a1
        v0, v1 = c0 / a0 - m0 * m0 + 1e-6, c1 / a1 - m1 * m1 + 1e-6
        if it:                                             # ll: of the previous means; as in mu_on, one more step after convergence and no other
            last = abs(ll / N - prev) < 0.001
            prev = ll / N
        if last or it == 100:
            break
    out[s, j] = max(m0, m1)


@cuda.jit(fastmath=True)
def states(rho, gain, n, st, dw, E0, T1, T2, cnt, tot, fr, hist):
    """threshold (the shuffles drawn again: st as noise() got it) and stats; sums over trials: counts, lengths, delay windows, length histograms"""
    k = cuda.grid(1)
    if k >= E0.shape[1]:
        return
    f = np.float32
    p = k // n
    g = gain[p]
    ring = cuda.local.array(10, np.float32)
    a, b = f(math.sqrt((1 - rho) / 10)), f(math.sqrt(rho))
    t1 = t2 = t3 = f(0)                                    # the three largest masses of the shuffles
    for s in range(S):
        o = b * randn(st, k)
        c = mass = big = f(0)
        for i in range(10):
            ring[i] = f(0)
        for i in range(NW + 9):
            w = randn(st, k)
            c += w - ring[i % 10]
            ring[i % 10] = w
            j = i - 9
            if s and 10 <= j < 151:
                e = a * c + o
                x0 = g * dw[j, k] + E0[j, k]
                mm = (x0 + T1[j, k] - e) / f(30)
                v = (x0 * x0 + T2[j, k] - e * e - f(30) * mm * mm) / f(29)
                z = (e - mm) / math.sqrt(v)
                mass = mass + z if z > f(1.96) else f(0)
                big = max(big, mass)
        if big > t1:
            t1, t2, t3 = big, t1, t2
        elif big > t2:
            t2, t3 = big, t2
        elif big > t3:
            t3 = big
    thr = t3 + f(0.55) * (t2 - t3)                         # 95th percentile of 30 values
    for s in range(2):
        i = 10
        while i < 151:
            j, ms = i, f(0)
            while j < 151:
                z = zscore(g, dw[j, k], E0[j, k], T1[j, k], T2[j, k])
                if not (z > f(1.96) if s == 0 else z < f(0.8416)):
                    break
                ms += z
                j += 1
            if j == i:
                i += 1
                continue
            if (ms > thr if s == 0 else j - i >= 5):
                L = (j - i) * 10
                cuda.atomic.add(cnt, (p, s), 1)
                cuda.atomic.add(tot, (p, s), L)
                cuda.atomic.add(fr, (p, s), max(0, j - max(i, 60)))
                cuda.atomic.add(hist, (p, s, 30 if L > 600 else min(L // 20, 29)), 1)
            i = j


def timing(P):
    """Steps of the simulation: number, steps per ms and per 10 ms, cue onset and offset (the same for all sets)"""
    t0, cd, td, dt = (float(v) for v in P[0, [ORDER.index(k) for k in ('t_pre', 'cue_dur', 't_delay', 'dt')]])
    assert np.ptp(P[:, 18:22], axis=0).max() == 0
    return tuple(int(round(v / dt)) for v in (t0 + cd + td, 1, 10, t0, t0 + cd))


def launch(f, N, *args, block=128):
    f[(N + block - 1) // block, block](*args)


class Evaluator:
    """Statistics of parameter sets (`rows`), n trials each, in parts of at most `sets` sets"""

    def __init__(self, n, rho, seed, sets):
        self.n, self.rho, self.sets = n, rho, sets
        N = n * sets
        self.st, self.sn = create_xoroshiro128p_states(N, seed), create_xoroshiro128p_states(N, seed + 1)
        self.s0 = create_xoroshiro128p_states(N, seed + 2)
        self.bins = cuda.device_array((NW + 9, N), np.float32)
        self.traces = [cuda.device_array((NW, N), np.float32) for _ in range(4)]           # dw, E0, T1, T2 of noise()
        self.held, self.pre = cuda.device_array(N, np.int8), cuda.device_array(N, np.int8)
        self.gains = cuda.to_device(GAINS.astype(np.float32))

    def __call__(self, model, P, mu_on):
        """mu_on: decoding strength that the gain must give. Returns the statistics (sets x mcmc.STATS), the counts of state lengths
        (sets x On, Off x 31: 20 ms bins, the last one longer than 600 ms), the fractions of trials with the memory held and with
        spontaneous activity, and the gains"""
        parts = [self._part(model, P[b:b + self.sets], mu_on) for b in range(0, len(P), self.sets)]
        return [np.concatenate(x) for x in zip(*parts)]

    def _part(self, model, P, mu_on):
        P, n, m = np.asarray(P, np.float32), self.n, len(P)
        T, ev, r, c0, c1 = timing(P)
        assert (T // ev - 100 - (c0 // ev - 150)) // 10 + 1 == NW
        N = m * n
        bins, held, pre, tr = self.bins[:, :N], self.held[:N], self.pre[:N], [x[:, :N] for x in self.traces]
        launch(sim, N, MODELS.index(model), cuda.to_device(P), n, T, ev, r, NW + 9, c0, c1, 0, 0, 0, self.st, bins, held, pre)
        self.s0.copy_to_device(self.sn)                    # the same noise twice: in noise() and in states()
        launch(noise, N, self.rho, self.s0, bins, *tr)
        G = len(GAINS)
        lo, hi = cuda.to_device(np.full((m, G), 1e30, np.float32)), cuda.to_device(np.full((m, G), -1e30, np.float32))
        H, mu = cuda.to_device(np.zeros((m, G, NB), np.int32)), cuda.device_array((m, G), np.float64)
        launch(extremes, N, self.gains, n, *tr, lo, hi)
        launch(histogram, N, self.gains, n, *tr, lo, hi, H)
        mixture[m, G](lo, hi, H, mu)
        gain = np.array([readout.gain_for(mu_on, x) for x in np.maximum.accumulate(mu.copy_to_host(), 1)])
        cnt, tot, fr = (cuda.to_device(np.zeros((m, 2), np.int32)) for _ in range(3))
        hist = cuda.to_device(np.zeros((m, 2, 31), np.int32))
        launch(states, N, self.rho, cuda.to_device(gain.astype(np.float32)), n, self.sn, *tr, cnt, tot, fr, hist)
        cnt, tot, fr, hist = (x.copy_to_host().astype(float) for x in (cnt, tot, fr, hist))
        stats = np.c_[cnt / n, tot / np.maximum(cnt, 1), fr / (n * 91)]
        return stats, hist, held.copy_to_host().reshape(m, n).mean(1), pre.copy_to_host().reshape(m, n).mean(1), gain


def rates(model, P, n, seed, delay, noisy=False, silence=(0, 0)):
    """Mean rate difference (cued - uncued) in the last 100 ms of a delay of `delay` ms without dips (sets x n). noisy: the input
    noise acts from the end of the cue on, not from the start. silence: start and end (ms after the end of the cue)"""
    P = np.array(P, np.float32)
    P[:, ORDER.index('dip_depth')], P[:, ORDER.index('t_delay')] = 0, delay
    T, ev, r, c0, c1 = timing(P)
    N, nbin = len(P) * n, (T // ev - (c0 // ev - 150)) // 10
    bins, held, pre = cuda.device_array((nbin, N), np.float32), cuda.device_array(N, np.int8), cuda.device_array(N, np.int8)
    launch(sim, N, MODELS.index(model), cuda.to_device(P), n, T, ev, r, nbin, c0, c1, c1 if noisy else 0, *(c1 + int(t * ev) for t in silence),
           create_xoroshiro128p_states(N, seed), bins, held, pre)
    return bins[nbin - 10:].copy_to_host().mean(0).reshape(len(P), n)
