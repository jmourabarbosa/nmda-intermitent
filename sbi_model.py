"""The rate models as simulators for the sbi package: parameters -> On/Off statistics of one session (all units)."""
import functools
import sys
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

try:                                                                   # behaviour.py needs R only for its mixed model, not used here
    import rpy2.robjects
except ImportError:
    sys.modules.update({f'rpy2{m}': MagicMock() for m in ('', '.robjects', '.robjects.conversion')})

import sbi_depression
from nmdaint import behaviour as B, fastmodel as fm, paths, ratemodel, readout

# prior: uniform between these limits; LOG parameters are uniform in their logarithm
DIPS = dict(dip_rate=(0.5, 12.0), dip_mean=(20.0, 500.0), dip_shape=(0.7, 10.0), dip_depth=(0.0, 1.0),
            sigma=(0.005, 0.04), I_0=(1.1, 1.8))
PRIOR = dict(nmda=dict(tau_N=(20.0, 1500.0), w_s=(0.5, 4.0), **DIPS), stp=dict(tau_f=(100.0, 3000.0), w_s=(0.3, 6.0), **DIPS),
             stpd=dict(tau_f=(100.0, 3000.0), w_s=(0.3, 20.0), tau_d=(2.0, 1000.0), U=(0.02, 0.8), **DIPS))       # stpd: with depression
FIRST_LIMIT = dict(nmda=75.0, stp=100.0)               # lower limit of the time constant in the first simulations, widened afterwards
LOG = ('tau_N', 'tau_f', 'tau_d', 'U', 'w_s', 'sigma', 'dip_mean')
MU_RANGE, N_RANGE = (0.6, 4.2), (330, 700)            # decoding strengths and numbers of correct trials of the 25 sessions
MIN_HELD, MAX_SPONT = 0.95, 0.02                      # memory held, activity without a cue (fractions of trials)
EDGES = np.r_[2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30]   # state lengths: 20 ms bins from 40 ms, joined into 11 bins


def limits(model):
    lo, hi = np.array([np.log(v) if k in LOG else v for k, v in PRIOR[model].items()]).T
    return lo, hi


def params(model, theta):
    """theta: one row of prior samples (LOG parameters as logarithms)."""
    p = {k: float(np.exp(v) if k in LOG else v) for k, v in zip(PRIOR[model], theta)}
    return ratemodel.params('stp' if model == 'stpd' else model, dt=0.2, t_pre=1000.0, **p)


def run(model, p, n, seed):
    f = sbi_depression if model == 'stpd' else fm
    v = np.array([float(p[k]) for k in f.ORDER])
    return f.sim(v, n, seed) if model == 'stpd' else f.sim(v, model == 'stp', n, seed)


def summary(stats, hist, mu, n):
    """The vector sbi sees: six statistics, square root of the On and Off length distributions, decoding strength, trials."""
    h = [np.add.reduceat(np.asarray(q, float), EDGES) for q in hist]
    return np.r_[[stats[k] for k in readout.LOSS_SCALE], *[np.sqrt(q / max(q.sum(), 1)) for q in h], mu, np.log(n)]


@functools.cache
def noise_factor(nw):
    """Matrix that gives white noise the measured autocorrelation of the shuffled decoders (sbi_noise.py; mean of sessions)."""
    r = pd.read_csv(paths.results('recordings', 'shuffle_acf.csv')).groupby('lag_ms').acf.mean().values[:nw]
    w, V = np.linalg.eigh(r[np.abs(np.subtract.outer(np.arange(nw), np.arange(nw)))])
    return (V * np.sqrt(np.maximum(w, 0))).T.astype(np.float32)


def noise(n, nw, seed):
    """As fastmodel.noise, with Gaussian noise of the measured autocorrelation: the trials' own noise, mean and SD of their
    30 shuffles, and the shuffles. (fastmodel: overlapping windows plus an offset, smoother than the data's, with too few
    short On states.)"""
    e = np.random.default_rng(seed).standard_normal((n, readout.N_SHUFF + 1, nw), np.float32) @ noise_factor(nw)
    q = e[:, 1:].astype(float)
    return e[:, 0].astype(float), q.mean(1), q.std(1, ddof=1), np.ascontiguousarray(e[:, 1:])


def simulate(model, theta, mu, n, seed):
    """n trials read out with the gain that gives decoding strength mu: summary vector (NaN if the memory is not held or
    starts without a cue), per trial the longest Off period and memory held."""
    p = params(model, theta)
    bad = np.full(len(readout.LOSS_SCALE) + 2 * len(EDGES) + 2, np.nan), None, None
    _, held, pre = run(model, p, 64, seed)                          # quick look: most prior samples fail here
    if held.astype(bool).mean() < 0.9 or pre.mean() > 0.1:
        return bad
    dw, held, pre = run(model, p, n, seed + 1)
    if held.astype(bool).mean() < MIN_HELD or pre.mean() > MAX_SPONT:
        return bad
    E0, M, SD, AL = noise(n, dw.shape[1], seed + 2)
    mus = np.maximum.accumulate([fm.mu_on(((c * dw + E0 - M) / SD)[:, 60:151].copy()) for c in readout.GAIN_GRID])
    if not mus[0] <= mu <= mus[-1]:
        return bad                                                   # this decoding strength cannot be reached
    x0 = readout.gain_for(mu, mus) * dw + E0
    c, l, f, hist, longest = fm.stats((x0 - M) / SD, fm.threshold(x0, AL))
    s = dict(n_on=c[0], n_off=c[1], on_mean=l[0], off_mean=l[1], frac_on=f[0], frac_off=f[1])
    return summary(s, hist, mu, n), longest, held.astype(bool)


def draw(model, theta, seed):
    """One training example, a session of random size and decoding strength: summary vector, then the fraction held."""
    rng = np.random.default_rng(seed)
    x, _, held = simulate(model, theta, rng.uniform(*MU_RANGE), int(rng.integers(*N_RANGE)), int(rng.integers(2**31 - 9)))
    return np.r_[x, np.nan if held is None else held.mean()]


def observed():
    """Summary vector of every recorded session (sessions x features), session names and monkeys."""
    read = lambda f: pd.read_csv(paths.results('recordings', f), dtype={'session': str})
    r = read('readout_per_session.csv')
    r = r[r.set == 'all'].set_index('session').sort_index()
    h = read('state_lengths_per_session.csv').pivot(index=['session', 'state'], columns='bin_lo_ms', values='count')
    monkey = read('per_trial.csv').groupby('session').monkey.first()[r.index]
    x = [summary(r.loc[s], [h.loc[(s, 'on')].values, h.loc[(s, 'off')].values], r.mu_on[s], r.n_trials[s]) for s in r.index]
    return np.array(x), r.index.values, monkey.values
