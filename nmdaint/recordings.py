"""Decoding of the recordings and their On/Off states.

Data: 25 sessions of lateral prefrontal recordings (Panichello et al. 2024), spikes at 1 ms from -500 to 1,450 ms
after cue onset, 8 cue locations.

Per session, correct trials:
  rates     spike counts in 100 ms windows every 10 ms (window centres -400 ... 1,400 ms), in Hz, z-scored across
            trials for each unit and time point.
  decoder   for each cue and its opposite cue (4 pairs) and each time point, leave-one-trial-out, for the true
            labels and N_SHUFF label shuffles (decoder.confidence). Confidence = the probability given to the
            trial's true cue.
  z         the true confidence against the shuffles at each time point; the On threshold of each trial comes from
            its shuffles; states are labelled 0-1,400 ms (onoff.read).
  unit sets all units; top k units (ranked by a one-way ANOVA of the delay rate across cues, computed on the other
            half of the trials, so that a trial never ranks its own units); random k units (N_RAND draws).
Error trials are decoded with the decoders fitted on all correct trials of their cue pair (same shuffles), with
rates z-scored by the correct trials' mean and SD.
"""
import glob
import os

import numpy as np
from scipy.io import loadmat
from scipy.special import expit
from scipy.stats import f_oneway

from . import decoder, onoff, paths
from .decoder import LAM, N_SHUFF, zscore
from .onoff import STEP, WIN
from .population import trial_halves

KS = (5, 10, 20, 50, 100, 200)    # all drawn, as they fix the random-number sequence; the paper shows 5, 20, 50
N_RAND = 10
T_RANGE = (-400, 1400)


def files():
    """The session files, the largest first (for parallel jobs)."""
    return sorted(glob.glob(os.path.join(paths.DATA, '*.mat')), key=lambda f: -os.path.getsize(f))


def monkey(session):
    return {'21': 'A', '22': 'H', '24': 'J'}[str(session)[:2]]


def load(path):
    """One session file: spikes (trials x 1 ms x units), cue index 0-7, cue angle (rad) of each index, the index of
    the opposite cue, correct (bool) and the stop condition of each trial ('correct', 'incorrect', 'fix_break',
    'target_break' or 'terminated')."""
    d = loadmat(path, simplify_cells=True)
    cue = d['cueAngIdx'].astype(int) - 1
    ang = np.array([np.angle(np.mean(np.exp(1j * d['cueAng'][cue == c]))) for c in range(8)])
    opp = np.array([np.argmin(np.abs(np.angle(np.exp(1j * (ang - a - np.pi))))) for a in ang])
    return dict(name=os.path.basename(path)[:-4], spks=d['spks'], t0=d['tc'][0] - 0.5, cue=cue, cue_ang=ang, opp=opp,
                correct=d['isCorr'].astype(bool), stop=np.array([str(x) for x in d['stopCondition']]))


def rates(s, trials):
    """Times (window centres, ms) and rates (Hz, float32; trials x times x units): spikes in [t - 50, t + 50)."""
    spks = s['spks'][trials]
    n = spks.shape[1] // STEP
    counts = spks[:, :n * STEP].reshape(len(spks), n, STEP, -1).sum(2, dtype=np.float32)
    R = onoff.window_sum(counts, WIN // STEP) / (WIN / 1000.0)
    t = s['t0'] + WIN / 2 + STEP * np.arange(R.shape[1])
    keep = (t >= T_RANGE[0]) & (t <= T_RANGE[1])
    return t[keep], R[:, keep]


class Session:
    """Rates, trial halves, unit sets and shuffled labels of one session, and decoders of any set of units.

    The random-number sequence (seed 0: trial halves, random unit sets, label shuffles, then the subsampling of the
    mixture fits in readout_row) defines the published values."""

    def __init__(self, path):
        rng = np.random.default_rng(0)
        s = load(path)
        self.name, self.opp, self.cue_ang = s['name'], s['opp'], s['cue_ang']
        self.trial_index = np.flatnonzero(s['correct'])
        self.error_index = np.flatnonzero(~s['correct'])
        self.stop = s['stop']
        self.t, R = rates(s, s['correct'])
        _, Re = rates(s, ~s['correct'])
        self.cue, self.cue_err = s['cue'][s['correct']], s['cue'][~s['correct']]
        self.Z, self.Z_err = zscore(R), zscore(Re, R)
        del s, R, Re
        self.n_tr, _, self.n_units = self.Z.shape
        self.sw, self.delay = onoff.windows(self.t)                 # labelled time points, delay
        self.half = trial_halves(self.cue, rng)
        delay_rate = self.Z[:, self.delay].mean(1)
        self.F = [np.nan_to_num(f_oneway(*[delay_rate[(self.half == h) & (self.cue == c)] for c in range(8)],
                                         axis=0).statistic) for h in (0, 1)]
        self.sets = self.unit_sets(rng)
        self.pairs = sorted({min(c, self.opp[c]) for c in range(8)})
        self.labels = {}
        for c in self.pairs:
            idx = np.flatnonzero((self.cue == c) | (self.cue == self.opp[c]))
            y = (self.cue[idx] == c).astype(float)
            self.labels[c] = idx, y, decoder.shuffled_labels(y, rng)
        self.rng = rng

    def unit_sets(self, rng):
        """{(set, k, draw): (units for trials of half 0, units for trials of half 1)}."""
        allu = np.arange(self.n_units)
        sets = {('all', self.n_units, 0): (allu, allu)}
        for k in KS:
            if k > self.n_units:
                continue
            sets['top', k, 0] = np.argsort(-self.F[1])[:k], np.argsort(-self.F[0])[:k]   # ranked on the other half
            for r in range(N_RAND):
                u = np.sort(rng.choice(self.n_units, k, replace=False))
                sets['random', k, r] = u, u
        return sets

    def confidence(self, units):
        """Leave-one-out confidences of the true cue, (1 + n_shuff, trials, times); units: (units for the trials of
        half 0, for half 1)."""
        conf = np.zeros((N_SHUFF + 1, self.n_tr, len(self.t)))
        same = np.array_equal(*units)
        for c in self.pairs:
            idx, _, Y = self.labels[c]
            for u, h in (((units[0], None),) if same else ((units[0], 0), (units[1], 1))):
                cf = decoder.confidence(self.Z[idx][:, :, u], Y)
                m = np.ones(len(idx), bool) if h is None else self.half[idx] == h
                conf[:, idx[m]] = cf[:, m]
        return conf

    def error_confidence(self):
        """Confidences of the cued location on the error trials (all units; decoders fitted on all correct trials of
        the cue pair)."""
        conf = np.zeros((N_SHUFF + 1, len(self.cue_err), len(self.t)))
        for c in self.pairs:
            idx, _, Y = self.labels[c]
            e = np.flatnonzero((self.cue_err == c) | (self.cue_err == self.opp[c]))
            if len(e) == 0:
                continue
            w = decoder.ridge_logistic_weights(self.Z[idx].transpose(1, 0, 2), Y, LAM)          # T, S, units + 1
            p = expit(np.einsum('etd,tsd->set', decoder.add_intercept(self.Z_err[e]), w))
            conf[:, e] = np.where((self.cue_err[e] == c)[None, :, None], p, 1 - p)
        return conf

    def states(self, conf):
        """z (trials x times) and On/Off states (trials x labelled time points) of the confidences conf."""
        z, st = onoff.read(conf, self.sw)
        return z, st[:, self.sw].astype(np.int8)

    def readout_row(self, key, conf, z, st):
        """On/Off statistics of one unit set (one row of the read-out table: onoff.stats, lengths NaN without states)
        and its state-length counts."""
        s = onoff.stats(st, self.delay[self.sw])
        hist = {name: s.pop(f'h_{name}') for name in ('on', 'off')}
        for name in ('on', 'off'):
            if s[f'n_{name}'] == 0:
                s[f'{name}_mean'] = s[f'{name}_median'] = np.nan
        zz = z[:, self.delay].ravel()
        return dict(session=self.name, set=key[0], n=key[1], draw=key[2], n_trials=self.n_tr,
                    accuracy=float(np.mean(conf[0][:, self.delay] > 0.5)), **{k: float(v) for k, v in s.items()},
                    mu_on=onoff.mu_on(zz[np.isfinite(zz)], self.rng)), hist
