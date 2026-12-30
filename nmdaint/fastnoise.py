"""fastmodel.noise with the normal numbers of numpy's Generator, which are several times faster to draw; same definition."""
import math

import numba as nb
import numpy as np


@nb.njit(fastmath=True, cache=True)
def smooth(W, O, rho, E0, M, SD, AL):
    """W: white noise (trials x traces x windows + 9), O: the constant of each trace"""
    n, S, nw = W.shape[0], W.shape[1], E0.shape[1]
    q = S - 1
    e = np.empty((S, nw))
    A, B = math.sqrt((1 - rho) / 10), math.sqrt(rho)
    for k in range(n):
        for s in range(S):
            c = 0.0
            for i in range(9):
                c += W[k, s, i]
            for i in range(nw):
                c += W[k, s, i + 9]
                e[s, i] = A * c + B * O[k, s]
                c -= W[k, s, i]
        for i in range(nw):
            E0[k, i] = e[0, i]
            M[k, i] = SD[k, i] = 0.0
        for s in range(1, S):
            for i in range(nw):
                M[k, i] += e[s, i]
                SD[k, i] += e[s, i] ** 2
                AL[k, s - 1, i] = e[s, i]
        for i in range(nw):
            SD[k, i] = math.sqrt((SD[k, i] - M[k, i] ** 2 / q) / (q - 1))
            M[k, i] /= q


def noise(n, nw, rho, seed, S=31, chunk=100):
    rng = np.random.default_rng(seed)
    E0, M, SD, AL = np.empty((n, nw)), np.empty((n, nw)), np.empty((n, nw)), np.empty((n, S - 1, nw), np.float32)
    for b in range(0, n, chunk):
        i = slice(b, min(n, b + chunk))
        m = i.stop - b
        smooth(rng.standard_normal((m, S, nw + 9), np.float32), rng.standard_normal((m, S), np.float32), rho, E0[i], M[i], SD[i], AL[i])
    return E0, M, SD, AL
