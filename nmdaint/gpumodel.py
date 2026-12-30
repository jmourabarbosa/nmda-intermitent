"""The simulators of the three rate models (nmdaint/fastmodel.sim: nmda, stp; with tau_d > 0: stpd) on the GPU (numba-cuda), one thread
per trial, many parameter sets at once; same equations, dips and outputs, other random numbers, single precision. The read-out stays on the CPU (fastmodel.simulate)."""
import math

import numpy as np

if not hasattr(np, 'row_stack'):
    np.row_stack = np.vstack                               # removed from numpy, still used by numba-cuda 0.30
from numba import cuda
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_normal_float32 as randn, xoroshiro128p_uniform_float32 as rand

MAX_DIPS = 128
MODELS = ('nmda', 'stp', 'stpd')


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
def kernel(model, P, n, T, ev, r, nbin, c0, c1, st, bins, held, pre):
    """trial k of parameter set k // n; bins: mean of the rate difference in 10 ms bins from t_pre - 150 ms;
    c0, c1: steps of cue onset and offset (integers: t = i dt is not exact in single precision)"""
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
        m = one - dd * f(count) / f(r)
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
                    bins[k, w // 10] = acc / f(10)
                    acc = f(0)
            if j >= nT - 100:
                tail += (uc - uu if model else sc - su) / f(100)
            if j >= 100 and i < c0 and (rc > f(10) or ru > f(10)):
                spont = 1
        c = I0 * m - wff * q - wI * rI
        xc = ws * sc + wa * rc + c + sg * nc + (camp if c0 <= i < c1 else f(0))
        xu = ws * su + wa * ru + c + sg * nu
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


def sim(model, P, n, seed, block=128):
    """P: parameter sets x fastmodel.ORDER and tau_d (only used by stpd). Returns dw (sets, n, windows), held and pre (sets, n), as the CPU simulators."""
    P = np.asarray(P, np.float32)
    t0, cd, td, dt = (float(v) for v in P[0, 18:22])
    assert np.ptp(P[:, 18:22], axis=0).max() == 0
    T, ev, r = int(round((t0 + cd + td) / dt)), int(round(1 / dt)), int(round(10 / dt))
    nw = (T // ev - 100 - (int(t0) - 150)) // 10 + 1
    N = len(P) * n
    bins, held, pre = cuda.device_array((N, nw + 9), np.float32), cuda.device_array(N, np.int8), cuda.device_array(N, np.int8)
    kernel[(N + block - 1) // block, block](MODELS.index(model), cuda.to_device(P), n, T, ev, r, nw + 9, int(round(t0 / dt)), int(round((t0 + cd) / dt)), create_xoroshiro128p_states(N, seed), bins, held, pre)
    c = np.cumsum(np.pad(bins.copy_to_host().astype(float), ((0, 0), (1, 0))), 1)
    return ((c[:, 10:] - c[:, :-10]) / 10).reshape(len(P), n, nw), held.copy_to_host().reshape(-1, n).astype(float), pre.copy_to_host().reshape(-1, n).astype(float)


def trials(model, P, n, seed):
    """sim for a list of ratemodel.params: per set, what fastmodel.sim returns"""
    from .fastmodel import ORDER
    P = [[float(p[k]) for k in ORDER] + [float(p.get('tau_d', 1))] for p in P]
    return list(zip(*sim(model, P, n, seed)))
