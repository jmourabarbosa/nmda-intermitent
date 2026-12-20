"""Read-out of the rate model like the recordings.

The decoder's confidence trace of a trial is modelled as x(t) = c dr(t) + eta(t), and the traces of its N_SHUFF label
shuffles as noise eta alone (traces):
  dr    cued minus uncued pool rate in 100 ms windows every 10 ms, as the recordings' rates;
  c     read-out gain, not fitted: for each decoded population it is set so that the model's decoding strength
        (onoff.mu_on of the delay z) equals the data's mean over sessions; reference() calibrates the gains that
        every analysis of the fitted models uses;
  eta   unit-variance noise with the autocorrelation of overlapping 100 ms windows plus a constant per-trial offset
        holding a share rho of the variance, per decoded population (its pre-cue z autocorrelation at 200 ms).
The z score, the On threshold of each trial and the states then come from these traces as in the recordings
(onoff.read).

The seven decoded populations: the 5, 20 and 50 most cue-selective neurons, 5, 20 and 50 random neurons, and all
neurons. The model is fitted to 'all' only (fit.py); the others are predictions.
"""
import functools

import numpy as np
import pandas as pd

from . import onoff, paths, ratemodel
from .decoder import N_SHUFF
from .onoff import STEP, WIN

SETS = {'top 5': ('top', 5), 'top 20': ('top', 20), 'top 50': ('top', 50), 'rand 5': ('random', 5),
        'rand 20': ('random', 20), 'rand 50': ('random', 50), 'all': ('all', None)}
KS = (5, 10, 20, 50)                             # the population sizes every session has
SUBSAMPLES = {**{f'top {k}': ('top', k) for k in KS}, **{f'rand {k}': ('random', k) for k in KS}, 'all': ('all', None)}
GAIN_GRID = 10 ** np.linspace(-2.6, -0.3, 10)
REF_TRIALS, REF_SEED = 2112, 1                   # the reference calibration of the gains
# fit loss: scale of each of six statistics (onoff.stats), and the weight of the length-distribution term
LOSS_SCALE = dict(n_off=0.3, off_mean=20.0, frac_off=0.05, n_on=0.3, on_mean=20.0, frac_on=0.05)
W_HIST = 50
RHO_LAG = 200                                    # ms: beyond the 100 ms windows


def autocorrelation(z, lags):
    """Autocorrelation of z (trials, times) at each lag (in time points), around the mean of all trials."""
    x = z - z.mean()
    return np.array([(x[:, :x.shape[1] - k] * x[:, k:]).mean() / (x * x).mean() for k in lags])


@functools.cache
def noise_share():
    """Share of the read-out noise that is constant within a trial, per decoded population: the recordings' pre-cue z
    autocorrelation at RHO_LAG (random draws averaged within each session), mean over sessions, to two decimals."""
    a = pd.read_csv(paths.results('recordings', 'precue_acf.csv'))
    m = a[a.lag_ms == RHO_LAG].groupby('set').acf.mean()
    return {lab: float(round(m[lab], 2)) for lab in SETS}


def load_data(sets=SETS):
    """Recordings, per decoded population of sets: {set: {statistic: values over sessions, in session order}} (the
    statistics of onoff.stats, mu_on and accuracy; random draws averaged within each session) and the pooled
    state-length counts {(set, 'on'/'off'): 20 ms bins from 0 to 600 ms, then > 600 ms}."""
    rows = pd.read_csv(paths.results('recordings', 'readout_per_session.csv'))
    hrows = pd.read_csv(paths.results('recordings', 'readout_histograms.csv'))
    ses, hist = {}, {}
    for lab, (s, n) in sets.items():
        sel = rows[(rows.set == s) & ((rows.n == n) if n else True)]
        cols = [c for c in sel.columns if c not in ('session', 'set', 'n', 'draw')]
        ses[lab] = {c: np.array([np.nanmean(g[c].values) for _, g in sel.groupby('session', sort=True)]) for c in cols}
        for st in ('on', 'off'):
            h = hrows[(hrows.set == s) & ((hrows.n == n) if n else True) & (hrows.state == st)]
            hist[lab, st] = np.bincount(h.bin_lo_ms.values // 20, weights=h['count'].values, minlength=31)
    return ses, hist


def rate_diff(sim, t_from=-100):
    """Cued minus uncued rate in 100 ms windows every 10 ms, and the window centres (from t_from ms)."""
    dw = (onoff.window_sum(sim['rc'] - sim['ru'], WIN) / WIN)[:, ::STEP]             # 1 ms samples
    tz = sim['t'][0] + np.arange(dw.shape[1]) * STEP + WIN / 2
    return dw[:, tz >= t_from], tz[tz >= t_from]


def noise(shape, rho, rng):
    """Read-out noise eta: running sums of white noise over 100 ms windows (variance 1 - rho) plus a per-trial
    offset (variance rho)."""
    k = WIN // STEP
    eps = onoff.window_sum(rng.standard_normal((shape[0], shape[1] + k - 1)), k) / np.sqrt(k)
    return np.sqrt(1 - rho) * eps + np.sqrt(rho) * rng.standard_normal((shape[0], 1))


def shuffles(shape, rho, rng):
    """Noise of the trials (row 0) and of their N_SHUFF label shuffles: (1 + N_SHUFF, trials, times)."""
    return np.stack([noise(shape, rho, rng) for _ in range(N_SHUFF + 1)])


def traces(x, eta):
    """The model's confidence traces (1 + N_SHUFF, trials, times): the signal x = c dr plus noise, and the shuffles;
    eta: shuffles()."""
    return np.concatenate([(x + eta[0])[None], eta[1:]])


def gain_curve(dw, eta, delay, rng, grid=GAIN_GRID):
    """mu_on of the delay z of the gain c, for each c of the grid (made non-decreasing); eta: shuffles()."""
    return np.maximum.accumulate([onoff.mu_on(onoff.decoder_z(traces(c * dw, eta))[:, delay], rng) for c in grid])


def gain_for(target, mus, grid=GAIN_GRID):
    """Gain at which the decoding strength equals target, interpolated in log gain (the last gain if out of range)."""
    return float(10 ** np.interp(target, mus, np.log10(grid)))


def evaluate(p, ses, n_trials=1056, seed=0, sets=tuple(SETS), sim=None, gains=None):
    """Simulate the model (or use sim) and read it out for each decoded population: memory correct, and per set the
    gain (and the calibration curve mus over GAIN_GRID), z, states and their statistics. gains: fixed gain per set
    instead of calibrating to the data."""
    sim = ratemodel.simulate(p, n_trials, seed=seed * 100 + 1) if sim is None else sim
    dw, tz = rate_diff(sim)
    rng = np.random.default_rng(seed * 100 + 2)
    valid, delay = onoff.windows(tz)
    out = dict(mem=float(ratemodel.memory_correct(sim).mean()), sim=sim, tz=tz, sets={})
    for lab in sets:
        eta = shuffles(dw.shape, noise_share()[lab], rng)
        mus = gain_curve(dw, eta, delay, rng) if gains is None else None
        c = gain_for(ses[lab]['mu_on'].mean(), mus) if gains is None else gains[lab]
        z, state = onoff.read(traces(c * dw, eta), valid)
        out['sets'][lab] = dict(gain=c, mus=mus, z=z, state=state, **onoff.stats(state, delay))
    return out


def reference(p, ses):
    """The reference read-out of model p: REF_TRIALS trials, seed REF_SEED, all decoded populations. Its gains are the
    ones used for the model everywhere."""
    return evaluate(p, ses, n_trials=REF_TRIALS, seed=REF_SEED)


def gain_sweep(out, rho, factors, seed=0):
    """The simulated trials of an evaluate() output read out at the all-units gain x each factor, with noise share
    rho: one row per gain with the decoding strength (mu_on) and the On/Off statistics."""
    dw, tz = rate_diff(out['sim'])
    rng = np.random.default_rng(seed)
    valid, delay = onoff.windows(tz)
    eta = shuffles(dw.shape, rho, rng)
    rows = []
    for f in factors:
        z, state = onoff.read(traces(f * out['sets']['all']['gain'] * dw, eta), valid)
        st = onoff.stats(state, delay)
        rows.append(dict(factor=f, mu_on=onoff.mu_on(z[:, delay], rng), **{k: v for k, v in st.items() if k[:2] != 'h_'}))
    return pd.DataFrame(rows)


def summary(out, ses, hist):
    """One row per decoded population of an evaluate() output: memory, gain, fit loss and the On/Off statistics."""
    keys = ('n_off', 'off_median', 'off_mean', 'frac_off', 'n_on', 'on_median', 'on_mean', 'frac_on')
    return pd.DataFrame([dict(set=lab, memory=out['mem'], gain=r['gain'],
                              loss=loss(r, ses[lab], {s: hist[lab, s] for s in ('on', 'off')}), **{k: r[k] for k in keys})
                         for lab, r in out['sets'].items()]).set_index('set')


def loss(r, d, h):
    """Fit loss of one decoded population: mean squared scaled error of the six statistics plus W_HIST x the summed
    squared Hellinger-type distance between the model's and the data's On and Off length distributions (states of
    40 ms or longer). r: model statistics (onoff.stats), d: the data's over sessions, h: data length counts by state."""
    L = np.mean([((r[k] - d[k].mean()) / sc) ** 2 for k, sc in LOSS_SCALE.items()])
    for st in ('on', 'off'):
        p, q = r['h_' + st][2:], h[st][2:]
        L += W_HIST * np.sum((np.sqrt(p / max(p.sum(), 1)) - np.sqrt(q / q.sum())) ** 2)
    return L
