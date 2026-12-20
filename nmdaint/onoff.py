"""On and Off states (Panichello et al. 2024), shared by the recordings and the rate model; the spiking network
uses the same labels with a pooled null (pooled_threshold, spiking_readout).

Each trial has a confidence trace of the decoder for the cued location with the true labels and with N_SHUFF label
shuffles (in the models, traces that stand for them). The z score of the trial is its true trace against its own
shuffles at each time point (decoder_z), and it is labelled at 10 ms steps:
    On   runs of z > 1.96 whose summed z (cluster mass) exceeds the trial's threshold, the 95th percentile of the
         largest cluster mass of each of its shuffles (null_threshold);
    Off  runs of z < 0.8416 (P > 0.20) lasting at least 5 time points (50 ms).
States are labelled 0-1,400 ms after cue onset; fractions of time On/Off are taken over the delay, 500-1,400 ms.
The decoding strength mu_on is the upper mean of a two-component Gaussian mixture fitted to the delay z values.
"""
import numpy as np
from sklearn.mixture import GaussianMixture

STEP, WIN = 10, 100        # ms between time points; ms of the windows in which rates are counted
ON_Z, OFF_Z = 1.96, 0.8416
MIN_OFF = 5                # time points
STATE_WIN, DELAY = (0, 1400), (500, 1400)


def windows(t):
    """Boolean masks over the time points t (ms from cue onset): those that are labelled, and the delay."""
    return (t >= STATE_WIN[0]) & (t <= STATE_WIN[1]), (t >= DELAY[0]) & (t <= DELAY[1])


def window_sum(x, k):
    """Sums of k consecutive samples along axis 1, one per starting sample (running sums), in the dtype of x."""
    c = np.cumsum(np.concatenate([np.zeros_like(x[:, :1]), x], 1), 1)
    return c[:, k:] - c[:, :-k]


def runs(mask):
    """(start, stop) index pairs of the runs of True in a 1-d boolean array."""
    a = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(a == 1)[0], np.where(a == -1)[0]))


def decoder_z(C):
    """C: confidences (1 + n_shuff, trials, times), row 0 with the true labels: z of row 0 against the shuffles of
    the same trial and time point."""
    C = C - 0.5                    # z is shift-invariant; centring avoids cancellation when C ~ 0.5
    return (C[0] - C[1:].mean(0)) / np.maximum(C[1:].std(0, ddof=1), 1e-300)


def null_threshold(C):
    """On threshold of each trial (as the authors' clusterMassOneSampZ.m): each shuffle row of the confidences C
    (1 + n_shuff, trials, times) is z-scored against the other rows of its trial; the threshold is the 95th percentile,
    over the shuffles, of the largest cluster mass (summed z of a run of z > 1.96) of each."""
    C = C - 0.5
    S = C.shape[0]
    tot, tot2 = C.sum(0), (C ** 2).sum(0)
    m = (tot - C[1:]) / (S - 1)
    z = (C[1:] - m) / np.sqrt(np.maximum(((tot2 - C[1:] ** 2) - (S - 1) * m ** 2) / (S - 2), 1e-300))
    mass = largest = np.zeros(z.shape[:-1])
    for t in range(z.shape[-1]):
        mass = np.where(z[..., t] > ON_Z, mass + z[..., t], 0.0)
        largest = np.maximum(largest, mass)
    return np.percentile(largest, 95, axis=0)


def pooled_threshold(z_null, valid=None):
    """One On threshold for all trials: 95th percentile of the masses of all runs of z > 1.96 in null z traces
    (rows), within `valid`."""
    valid = np.ones(z_null.shape[-1], bool) if valid is None else valid
    masses = [row[a:b].sum() for row in z_null.reshape(-1, z_null.shape[-1]) for a, b in runs((row > ON_Z) & valid)]
    return float(np.percentile(masses, 95)) if masses else np.inf


def label(z, thr, valid=None):
    """States of each trial (row of z): +1 On, -1 Off, 0 neither. thr: On cluster-mass threshold, of each trial or
    one for all; valid: time points that can be labelled (default all)."""
    valid = np.ones(z.shape[-1], bool) if valid is None else valid
    thr = np.broadcast_to(thr, len(z))
    state = np.zeros(z.shape, int)
    for k, row in enumerate(z):
        for a, b in runs((row > ON_Z) & valid):
            if row[a:b].sum() > thr[k]:
                state[k, a:b] = 1
        for a, b in runs((row < OFF_Z) & valid):
            if b - a >= MIN_OFF:
                state[k, a:b] = -1
    return state


def read(C, valid=None):
    """z (trials, times) of the confidences C (1 + n_shuff, trials, times) and its On/Off states, labelled within
    `valid` (default all time points) with each trial's own threshold."""
    z = decoder_z(C)
    valid = np.ones(z.shape[-1], bool) if valid is None else valid
    return z, label(z, null_threshold(C[..., valid]), valid)


def stats(state, delay):
    """On/Off states per trial (n_on, n_off), their lengths in ms (mean, median; h_on, h_off: counts in 20 ms bins,
    the last one 580-600 ms inclusive, then a bin for > 600 ms) and the fraction of the delay (boolean mask over time
    points) in each state. Used for the recordings and the models alike."""
    out = {}
    for name, lab in (('on', 1), ('off', -1)):
        d = [[(b - a) * STEP for a, b in runs(s == lab)] for s in state]
        dur = np.concatenate(d + [[]])
        out.update({f'n_{name}': np.mean([len(x) for x in d]), f'frac_{name}': (state[:, delay] == lab).mean(),
                    f'{name}_mean': dur.mean() if len(dur) else 0.0, f'{name}_median': np.median(dur) if len(dur) else 0.0,
                    f'h_{name}': np.bincount(np.where(dur > 600, 30, np.minimum(dur.astype(int) // 20, 29)), minlength=31)})
    return out


def trial_stats(state, delay):
    """Per trial (rows of state, the labelled time points), in the delay (boolean mask over them): the fraction of time
    Off, the longest Off period (as a fraction of the delay), the number of Off periods and whether the delay ends Off."""
    sd = state[:, delay]
    lengths = [[b - a for a, b in runs(s == -1)] for s in sd]
    return dict(frac_off=(sd == -1).mean(1), longest_off=np.array([max(L, default=0) for L in lengths]) / sd.shape[1],
                n_off=np.array([len(L) for L in lengths], float), end_off=(sd[:, -1] == -1).astype(float))


def mixture(z, rng, n_max=40000):
    """Two-component Gaussian mixture of the z values (at most n_max of them, drawn with rng)."""
    v = z.ravel()
    v = rng.choice(v, n_max, replace=False) if len(v) > n_max else v
    return GaussianMixture(2, random_state=0).fit(v[:, None])


def mu_on(z, rng):
    """Decoding strength: the upper mean of the mixture of the z values."""
    return float(mixture(z, rng).means_.max())
