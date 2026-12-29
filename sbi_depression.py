"""The STP rate model with synaptic depression: a copy of nmdaint/fastmodel.sim (stp) with the available resources x of each pool
(Tsodyks-Markram; Mi, Katkov & Tsodyks 2017),
    dx/dt = (1 - x) / tau_d - u x r,    synaptic drive g = beta r u x / U  (without depression: beta r u / U).
tau_d -> 0 gives the model without depression."""
import math

import numba as nb
import numpy as np

from nmdaint.fastmodel import J, ORDER

ORDER = (*ORDER, 'tau_d')


@nb.njit(**J)
def sim(p, n, seed):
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
        xc_ = xu_ = 1 / (1 + uc * tD * 0.001)                   # available resources, at rest at 1 Hz
        tail = 0.0
        for i in range(T):
            g = beta * rc * uc * xc_ / U
            sc = g / (1 + g)
            g = beta * ru * uu * xu_ / U
            su = g / (1 + g)
            t = i * dt
            if i % ev == 0:
                j = i // ev
                d[j] = rc - ru
                if j >= nT - 100:
                    tail += (uc - uu) / 100
                if t >= 100 and t < t0 and (rc > 10 or ru > 10):
                    pre[k] = 1
            c = I0 * m[i] - wff * q - wI * rI
            xc = ws * sc + wa * rc + c + sg * nc + (camp if t0 <= t < t1 else 0.0)
            xu = ws * su + wa * ru + c + sg * nu
            fc = rm / (1 + math.exp(-(xc - 1) / kap))
            fu = rm / (1 + math.exp(-(xu - 1) / kap))
            dI = (wEI * (rc + ru) - rI) / tI
            q += dt * (m[i] - q) / tff
            xc_ += dt * ((1 - xc_) / tD - uc * xc_ * rc * 0.001)
            xu_ += dt * ((1 - xu_) / tD - uu * xu_ * ru * 0.001)
            uc += dt * ((U - uc) / tf + U * (1 - uc) * rc * 0.001)
            uu += dt * ((U - uu) / tf + U * (1 - uu) * ru * 0.001)
            rc += dt * (fc - rc) / tr
            ru += dt * (fu - ru) / tr
            rI += dt * dI
            nc = nc * a + b * np.random.randn()
            nu = nu * a + b * np.random.randn()
        for w in range(nw):
            dw[k, w] = d[i0 + 10 * w : i0 + 10 * w + 100].mean()
        held[k] = tail > 0.05
    return (dw, held, pre)
