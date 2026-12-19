"""Validation of the model read-out z = c dr + eta on synthetic data.

The fitted rate model is simulated for two cue locations A and B (the pools swap roles); its pool rates drive 330
synthetic neurons: a fraction F_TUNED follows pool A or pool B (half each), the others are untuned;
    rate_i(t) = g_trial (b_i + k a_i r_pool(t) / 50 Hz),  b_i lognormal (median 5 Hz), a_i ~ U(0.5, 1.5),
g_trial ~ N(1, GAIN_SD) shared by all neurons of a trial; Poisson spikes at 1 ms. The spikes go through the
recordings' pipeline (100 ms windows, z-scored rates, decoder.ridge_logistic_loo, 30 label
shuffles, recordings.decoder_z / null_threshold, On/Off labels), and, on the same trials, through the model read-out
with its gain calibrated to the pipeline's mu_on and its noise share rho set to the pipeline's pre-cue z
autocorrelation at 200 ms. Three tuning strengths k, chosen so that the pipeline's mu_on is near the data's
random-20, all-unit and top-20 decoders. Reference: the pipeline rerun on new spikes from the same rates.
penalty_sweep decodes the spikes of a session at several L2 penalties and calibrates the read-out on each (Fig. S5).
"""
import copy

import numpy as np
import pandas as pd
from scipy.special import expit

from . import decoder, onoff, ratemodel, readout, recordings
from .onoff import STEP, WIN

N_UNITS, F_TUNED, N_PER_CUE, GAIN_SD = 330, 0.3, 70, 0.1
LEVELS = {'weak': 3.3, 'medium': 4.8, 'strong': 8.3}          # tuning k (Hz at a pool rate of 50 Hz)
TARGETS = {'weak': 'rand 20', 'medium': 'all', 'strong': 'top 20'}   # the data's decoder each level is matched to
N_SESSIONS = 8
GRID = 10 ** np.linspace(-3, 0, 25)


class Session:
    """The model's trials for the two cues, the synthetic neurons they drive, and the true dips."""

    def __init__(self, k, seed):
        self.rng = rng = np.random.default_rng(seed)
        self.sim = sim = ratemodel.simulate(ratemodel.params(), 2 * N_PER_CUE, seed=seed)
        cueA = np.r_[np.ones(N_PER_CUE, bool), np.zeros(N_PER_CUE, bool)]
        self.rA = np.where(cueA[:, None], sim['rc'], sim['ru'])
        self.rB = np.where(cueA[:, None], sim['ru'], sim['rc'])
        tuned = rng.random(N_UNITS) < F_TUNED
        self.pool = rng.random(N_UNITS) < 0.5                      # True: follows pool A
        self.b = np.exp(rng.normal(np.log(5), 0.6, N_UNITS))
        self.amp = rng.uniform(0.5, 1.5, N_UNITS) * k * tuned
        self.n_b, self.w, self.y = self.rA.shape[1] // STEP, WIN // STEP, cueA.astype(float)
        tt = sim['t'][0] + STEP * np.arange(self.n_b - self.w + 1) + WIN / 2          # window centres
        self.keep = (tt >= -250) & (tt <= 1400)
        self.tt = tt[self.keep]
        self.sw, self.delay = onoff.windows(self.tt)               # labelled time points, delay
        dw, tz = readout.rate_diff(sim, t_from=-250)
        self.dw = dw[:, np.isin(tz, self.tt)]
        mm = sim['m'][:, :self.n_b * STEP].reshape(len(cueA), self.n_b, STEP).mean(2)
        depth = (1 - onoff.window_sum(mm, self.w) / self.w)[:, self.keep]          # true dips, in the same 100 ms windows
        self.dip = (depth > 0.5 * ratemodel.FIT['nmda']['dip_depth'])[:, self.sw]

    def spikes(self, r):
        """New trial gains and Poisson spikes from the same rates: z-scored rates and the cue labels with their
        shuffles."""
        n = len(self.y)
        g = np.clip(r.normal(1, GAIN_SD, n), 0.3, None)
        counts = np.zeros((n, self.n_b, N_UNITS), np.float32)
        for i in range(n):
            drive = np.where(self.pool[None], self.rA[i][:, None], self.rB[i][:, None]) / 50.0
            lam = g[i] * (self.b[None] + self.amp[None] * drive) / 1000.0
            counts[i] = r.poisson(lam[:self.n_b * STEP].reshape(self.n_b, STEP, N_UNITS).sum(1))
        Z = decoder.zscore((onoff.window_sum(counts, self.w) / (WIN / 1000.0))[:, self.keep])
        return Z, np.stack([self.y] + [r.permutation(self.y) for _ in range(decoder.N_SHUFF)])

    def decode(self, Z, Y, lam=decoder.LAM):
        """z and On/Off states of the spikes, decoded as the recordings with L2 penalty lam."""
        p = expit(decoder.ridge_logistic_loo(Z.transpose(1, 0, 2), Y, lam)[0])
        conf = np.where(self.y[None, None] == 1, p, 1 - p).transpose(0, 2, 1)
        z = np.array([recordings.decoder_z(conf[:, i]) for i in range(len(self.y))])
        st = np.array([onoff.label(z[i, self.sw][None], recordings.null_threshold(conf[:, i][:, self.sw]))[0]
                       for i in range(len(self.y))])
        return z, st

    def calibrate(self, z, r):
        """The model read-out calibrated on the decoder's z: noise share rho, decoding strength, gain c and noise."""
        x = z[:, self.tt < 0] - z[:, self.tt < 0].mean()
        rho = float(np.clip((x[:, :-20] * x[:, 20:]).mean() / (x * x).mean(), 0, 0.9))
        mu = onoff.mu_on(z[:, self.delay], r)
        eta = readout.noise(self.dw.shape, rho, r)
        return rho, mu, readout.gain_for(mu, readout.gain_curve(self.dw, eta, self.delay, r, GRID), GRID), eta


def session(k, seed):
    """One synthetic session at the paper's penalty: the decoder against the read-out, and an example trial."""
    S = Session(k, seed)
    rng, dsel = S.rng, S.delay
    z_p, st_p = S.decode(*S.spikes(rng))
    z_p2, _ = S.decode(*S.spikes(np.random.default_rng(seed + 500)))
    rho, mu_pipe, c, eta = S.calibrate(z_p, rng)
    z_s = c * S.dw + eta
    st_s = onoff.label(z_s[:, S.sw], readout.null_threshold(S.dw.shape, rho, rng))
    corr = lambda a, b_: float(np.corrcoef(a[:, dsel].ravel(), b_[:, dsel].ravel())[0, 1])
    out = dict(seed=seed, k=k, rho=rho, mu_on_pipeline=mu_pipe, gain_c=c, corr_z_pipeline_repeat=corr(z_p, z_p2),
               corr_z_pipeline_vs_shortcut=corr(z_p, z_s))
    for name, st in (('pipeline', st_p), ('shortcut', st_s)):
        st = onoff.stats(st, dsel[S.sw])
        out.update({f'{name}_{m}': float(st[m]) for m in ('n_off', 'n_on', 'frac_off')})
    example = dict(tt=S.tt, z_pipeline=z_p[0], z_shortcut=z_s[0], dip=S.dip[0])
    return out, example


def penalty_sweep(k, seed, lams):
    """The spikes of one synthetic session decoded at each L2 penalty of lams: one row per penalty with the decoding
    strength and the gain of the read-out calibrated on it."""
    S = Session(k, seed)
    Z, Y = S.spikes(S.rng)
    rows = []
    for lam in lams:
        _, mu, c, _ = S.calibrate(S.decode(Z, Y, lam)[0], copy.deepcopy(S.rng))      # the random numbers of session()
        rows.append(dict(seed=seed, k=k, lam=lam, mu_on=mu, gain_c=c))
    return rows


def gain_r2(sweep, n_boot=2000, seed=0):
    """Per penalty of a penalty_sweep table: R2 of the proportional fit c = b k of the calibrated gain to the tuning
    strength over the synthetic sessions (negative when the fit is worse than a constant), with a 95% bootstrap
    interval over sessions."""
    def r2(k, c):
        b = (k * c).sum() / (k * k).sum()
        return 1 - ((c - b * k) ** 2).sum() / ((c - c.mean()) ** 2).sum()

    rng, rows = np.random.default_rng(seed), []
    for lam, g in sweep.groupby('lam'):
        k, c = g.k.values, g.gain_c.values
        lo, hi = np.percentile([r2(k[i], c[i]) for i in rng.integers(0, len(k), (n_boot, len(k)))], (2.5, 97.5))
        rows.append(dict(lam=lam, r2=r2(k, c), r2_lo=lo, r2_hi=hi))
    return pd.DataFrame(rows)
