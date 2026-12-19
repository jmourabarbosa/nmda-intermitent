"""Spiking ring attractor (Compte, Brunel, Goldman-Rakic & Wang 2000) with NMDA-only recurrent excitation (decay
150 ms) and a common input to the excitatory cells that briefly drops (dips) and overshoots when it recovers.

Leaky integrate-and-fire neurons, N_E pyramidal cells and N_I interneurons on a ring (angle theta):

    C dV/dt = -g_L (V - E_L) - I_ext - I_NMDA - I_GABA + I_cue

    I_ext  = g_ext s_ext (V - E_E)                      external Poisson AMPA input, rate nu_ext (x m_eff(t) on E cells)
    I_NMDA = g_N (V - E_E) B(V) sum_j W_ij s_j          recurrent NMDA from E cells, B(V) the Mg2+ block
    I_GABA = g_G (V - E_I) sum_j s_GABA_j               recurrent GABA_A from I cells (all-to-all)

    NMDA gating of E cell j:  dx/dt = -x / tau_x + sum_k delta(t - t_k),  ds/dt = -s / tau_N + alpha x (1 - s)
    AMPA / GABA_A gating:     ds/dt = -s / tau + sum_k delta(t - t_k)

E->E weights fall off with the difference in preferred angle, W = J_minus + (J_plus - J_minus) exp(-dtheta^2 / 2
sigma^2), mean 1; E->I, I->E and I->I are uniform.
Heterogeneity, fixed per network: firing thresholds (SD sd_vth, stratified along the ring), and each E cell i gets a
fraction h_i of its E->E input through a broad kernel 1 + kappa_broad cos(dtheta) instead of W.

Common input m(t): 1, except during dips (Poisson onsets, gamma lengths, from cue onset) when it drops to 1 - depth,
with 10 ms ramps. The E cells receive m_eff = m + kick_A (m - m_bar), m_bar following m instantly into a dip and
recovering with tau_kick, so the input overshoots after each dip. Interneurons get a constant nu_ext.
Simulated with Brian 2 (Stimberg et al. 2019), exponential Euler at dt (the Mg2+ block held over each step). The
all-to-all sums are set at every step by a network operation (the E->E sum as a circular convolution by FFT, as in
the Brian 2 implementation of this model in neurodynex3.working_memory_network); the trials of a batch are simulated
side by side in one network.
Units in P: ms, mV, nS, pF, pA, Hz. Parameter sources: PARAMETERS.md.
"""
import brian2 as b2
import numpy as np
from joblib import Parallel, delayed
from brian2 import Hz, ms, mV, nS, pA, pF
from scipy import stats

b2.prefs.codegen.target = 'cython'
b2.BrianLogger.log_level_error()

P = dict(
    N_E=2048, N_I=512,                                                       # populations
    C_E=500.0, gL_E=25.0, EL=-70.0, Vth=-50.0, Vreset=-60.0, ref_E=2.0,      # pyramidal cells
    C_I=200.0, gL_I=20.0, ref_I=1.0,                                         # interneurons
    E_E=0.0, E_I=-70.0, Mg=1.0,                                              # reversal potentials, Mg2+
    tau_AMPA=2.0, tau_x=2.0, alpha=0.5, tau_N=150.0, tau_GABA=10.0,          # synapses
    g_EE=0.33, g_EI=0.292, g_IE=1.336, g_II=1.024,                           # recurrent conductances (nS)
    nu_ext=1800.0, g_ext_E=3.1, g_ext_I=2.38,                                # external input
    J_plus=3.0, sigma_deg=18.0,                                              # E->E footprint
    sd_vth=0.3, h_max=1.0, h_a=1.0, h_b=1.0, kappa_broad=0.25,               # heterogeneity
    cue_amp=500.0, cue_sigma_deg=18.0, cue_dur=50.0,                         # cue current to E cells
    t_pre=500.0, t_delay=1500.0, dt=0.1,                                     # trial (cue onset at t_pre)
    dip_rate=7.0, dip_mean=150.0, dip_shape=8.7, dip_depth=0.5, ramp=10.0, kick_A=1.0, tau_kick=150.0,
    net_seed=1)


def params(**over):
    assert set(over) <= set(P), f'unknown parameters {set(over) - set(P)}'
    return {**P, **over}


def _stratified(rng, n, ppf, block=16):
    """Every block of 16 neighbouring cells holds the same 16 quantiles of the distribution, in random order."""
    q = ppf((np.arange(block) + 0.5) / block)
    return np.concatenate([rng.permutation(q) for _ in range(n // block)])


class Network:
    """Fixed structure of one network: angles, thresholds, broad-input fractions and the E->E kernels (as their FFT)."""

    def __init__(self, p):
        self.p = p
        NE, NI = p['N_E'], p['N_I']
        self.theta_E = 2 * np.pi * np.arange(NE) / NE
        rng = np.random.default_rng(p['net_seed'])
        self.vth = np.r_[p['Vth'] + p['sd_vth'] * _stratified(rng, NE, stats.norm.ppf),
                         p['Vth'] + p['sd_vth'] * _stratified(rng, NI, stats.norm.ppf)]
        self.h = p['h_max'] * _stratified(rng, NE, lambda q: stats.beta.ppf(q, p['h_a'], p['h_b']))
        d = np.angle(np.exp(1j * self.theta_E))                  # angular distance of cell k from cell 0
        g = np.exp(-d ** 2 / (2 * np.deg2rad(p['sigma_deg']) ** 2))
        J_minus = (1 - p['J_plus'] * g.mean()) / (1 - g.mean())
        self.W_fft = np.fft.rfft(J_minus + (p['J_plus'] - J_minus) * g)
        self.broad_fft = np.fft.rfft(1 + p['kappa_broad'] * np.cos(d))

    def cue_current(self, cue_deg):
        d = np.angle(np.exp(1j * (self.theta_E[None] - np.deg2rad(np.asarray(cue_deg, float))[:, None])))
        return self.p['cue_amp'] * np.exp(-d ** 2 / (2 * np.deg2rad(self.p['cue_sigma_deg']) ** 2))


def dips(n_tr, T, p, rng, t_free):
    """(n_tr, n) common input at resolution dt over T ms with random dips after t_free ms (the dip process starts
    up to 500 ms before t_free, so that it is near-stationary there)."""
    dt = p['dt']
    m = np.ones((n_tr, int(round(T / dt))))
    for k in range(n_tr):
        t = t_free - rng.random() * 500 + rng.exponential(1000 / p['dip_rate'])
        while t < T:
            d = rng.gamma(p['dip_shape'], p['dip_mean'] / p['dip_shape'])
            if t + d > t_free:
                a = max(t, t_free)
                length = t + d - a
                m[k, int(a / dt):int(min(T, a + length) / dt)] = 1 - p['dip_depth']
            t += d + rng.exponential(1000 / p['dip_rate'])
    w = int(round(p['ramp'] / dt))
    pad = np.c_[np.ones((n_tr, w)), m, np.ones((n_tr, w))]
    return np.array([np.convolve(r, np.ones(w) / w, mode='same') for r in pad])[:, w:-w]


def overshoot(m, A, a):
    """m_eff = m + A (m - m_bar): m_bar follows m instantly downwards and relaxes to it upwards (factor a per step)."""
    out, mb = np.empty_like(m), m[:, 0].copy()
    for i in range(m.shape[1]):
        mb = np.where(m[:, i] < mb, m[:, i], m[:, i] + (mb - m[:, i]) * a)
        out[:, i] = m[:, i] + A * (m[:, i] - mb)
    return out


EQS = '''
dV/dt = (-gL * (V - EL) - g_ext * s_ext * (V - E_E) - g_N * s_N * block * (V - E_E) - g_G * s_G * (V - E_I)
         + I_cue * int(t >= t_cue and t < t_cue + cue_dur)) / C : volt (unless refractory)
ds_ext/dt = -s_ext / tau_AMPA : 1          # external AMPA gating
block : 1                                  # Mg2+ block of the NMDA current, set at every step from V
s_N : 1                                    # recurrent NMDA input, sum_j W_ij s_j
s_G : 1                                    # recurrent GABA input, sum_j s_GABA_j
vth : volt (constant)
I_cue : amp (constant)
trial : integer (constant)
'''
EQS_E = EQS + '''
dx/dt = -x / tau_x : 1
ds/dt = -s / tau_N + alpha * x * (1 - s) : 1
ds_end/dt = last * s / (100 * ms) : 1      # mean NMDA gating over the last 100 ms of the delay
last : 1 (shared)
'''
EQS_I = EQS + '''
ds_GABA/dt = -s_GABA / tau_GABA : 1
'''


def simulate(net, cue_deg, seed=0, rec_idx=(), raster=False, dip_free=0.0, t_after=0.0):
    """Trials with cues at cue_deg (one per trial), dips from cue onset + dip_free. Returns 10 ms spike counts of the
    recorded cells rec_idx (0..N_E-1 E cells, N_E.. I cells), the NMDA gating and spike counts of the E cells in the
    last 100 ms of the delay, the common input with and without overshoot (1 ms) and the E raster (1 ms) if asked.
    t_after: ms simulated after the delay with the common input at 1 (it only lengthens the trials)."""
    p = net.p
    cue_deg = np.atleast_1d(np.asarray(cue_deg, float))
    B, NE, NI, dt = len(cue_deg), p['N_E'], p['N_I'], p['dt']
    rng = np.random.default_rng(seed)
    T = p['t_pre'] + p['t_delay']
    m = dips(B, T, p, rng, p['t_pre'] + dip_free)
    m = np.c_[m, np.ones((B, int(round(t_after / dt))))]
    m_eff = overshoot(m, p['kick_A'], np.exp(-dt / p['tau_kick']))
    b2.seed(int(rng.integers(0, 2 ** 31 - 1)))

    ns = dict(EL=p['EL'] * mV, E_E=p['E_E'] * mV, E_I=p['E_I'] * mV, Mg=p['Mg'], Vreset=p['Vreset'] * mV,
              tau_AMPA=p['tau_AMPA'] * ms, tau_x=p['tau_x'] * ms, tau_N=p['tau_N'] * ms, tau_GABA=p['tau_GABA'] * ms,
              alpha=p['alpha'] / ms, nu_ext=p['nu_ext'] * Hz, t_cue=p['t_pre'] * ms, cue_dur=p['cue_dur'] * ms,
              m_eff=b2.TimedArray(m_eff.T, dt * ms))
    clock = b2.Clock(dt * ms)
    kw = dict(threshold='V >= vth', method='exponential_euler', clock=clock)
    E = b2.NeuronGroup(B * NE, EQS_E, reset='V = Vreset; x += 1', refractory=p['ref_E'] * ms, **kw,
                       namespace=dict(ns, C=p['C_E'] * pF, gL=p['gL_E'] * nS, g_ext=p['g_ext_E'] * nS,
                                      g_N=p['g_EE'] * nS, g_G=p['g_IE'] * nS))
    I = b2.NeuronGroup(B * NI, EQS_I, reset='V = Vreset; s_GABA += 1', refractory=p['ref_I'] * ms, **kw,
                       namespace=dict(ns, C=p['C_I'] * pF, gL=p['gL_I'] * nS, g_ext=p['g_ext_I'] * nS,
                                      g_N=p['g_EI'] * nS, g_G=p['g_II'] * nS))
    E.trial, I.trial = np.repeat(np.arange(B), NE), np.repeat(np.arange(B), NI)
    E.vth, I.vth = np.tile(net.vth[:NE], B) * mV, np.tile(net.vth[NE:], B) * mV
    E.I_cue = net.cue_current(cue_deg).ravel() * pA
    for G in (E, I):
        G.V = 'EL + (vth - EL) * rand()'
    # external Poisson input, its rate following the common input on the E cells
    ext = [E.run_regularly('s_ext += poisson(nu_ext * m_eff(t, trial) * dt)', when='start'),
           I.run_regularly('s_ext += poisson(nu_ext * dt)', when='start')]
    mg = [G.run_regularly('block = 1 / (1 + Mg * exp(-0.062 * V / mV) / 3.57)', when='start') for G in (E, I)]
    s, s_GABA = E.variables['s'].get_value(), I.variables['s_GABA'].get_value()
    h = net.h[None]

    @b2.network_operation(clock=clock, when='start')
    def recurrent():
        F = np.fft.rfft(s.reshape(B, NE), axis=1)
        E.variables['s_N'].set_value(((1 - h) * np.fft.irfft(F * net.W_fft, NE, axis=1)
                                      + h * np.fft.irfft(F * net.broad_fft, NE, axis=1)).ravel())
        I.variables['s_N'].set_value(np.repeat(F[:, 0].real, NI))
        g = s_GABA.reshape(B, NI).sum(1)
        E.variables['s_G'].set_value(np.repeat(g, NE))
        I.variables['s_G'].set_value(np.repeat(g, NI))

    mons = b2.SpikeMonitor(E), b2.SpikeMonitor(I)
    network = b2.Network(E, I, *ext, *mg, recurrent, *mons)
    network.run((T - 100) * ms)
    E.last = 1
    network.run(100 * ms)
    E.last = 0
    network.run(t_after * ms)

    n = m.shape[1]
    b10, b1 = int(round(10 / dt)), int(round(1 / dt))
    rec_idx = np.asarray(rec_idx, np.int64)
    counts = np.zeros((B, n // b10, len(rec_idx)), np.uint8)
    rec_map = -np.ones(NE + NI, np.int64)
    rec_map[rec_idx] = np.arange(len(rec_idx))
    for mon, N, first in ((mons[0], NE, 0), (mons[1], NI, NE)):
        step, tr, cell = np.round(mon.t_[:] / (dt * 1e-3)).astype(np.int64), mon.i[:] // N, mon.i[:] % N
        r = rec_map[first + cell]
        np.add.at(counts, (tr[r >= 0], step[r >= 0] // b10, r[r >= 0]), 1)
        if first == 0:
            end = (step >= int(round((T - 100) / dt))) & (step < int(round(T / dt)))
            c_end = np.bincount(tr[end] * NE + cell[end], minlength=B * NE).reshape(B, NE).astype(np.int32)
            ras = None
            if raster:
                ras = np.zeros((B, n // b1, NE), np.uint8)
                np.add.at(ras, (tr, step // b1, cell), 1)
    return dict(counts=counts, s_end=np.array(E.s_end[:]).reshape(B, NE), c_end=c_end, raster=ras, m=m[:, b1 - 1::b1],
                m_eff=m_eff[:, b1 - 1::b1], cue_deg=cue_deg, t10=np.arange(counts.shape[1]) * 10.0 - p['t_pre'],
                t1=np.arange(m.shape[1] // b1) * 1.0 - p['t_pre'])


def _smooth(x, w):
    """Circular running mean over 2w + 1 cells."""
    return np.array([np.convolve(np.r_[r[-w:], r, r[:w]], np.ones(2 * w + 1) / (2 * w + 1), 'valid') for r in x])


def memory(sim, net, min_rate=15.0, min_s=0.2):
    """Memory held at the end of the delay (last 100 ms), from the whole E population: if a bump of activity is
    active (smoothed rate profile peaking > min_rate Hz above its median), whether its peak is within 22.5 deg of the
    cue; otherwise (e.g. the trial ends in a dip) the same test on the NMDA gating profile (peak > min_s)."""
    w = int(round(net.p['N_E'] * 10 / 360))
    held = {}
    for nm, prof, thr in (('rate', _smooth(sim['c_end'] / 0.1, w), min_rate), ('nmda', _smooth(sim['s_end'], w), min_s)):
        base = np.median(prof, 1, keepdims=True)
        top = np.maximum(prof - base - 0.5 * (prof.max(1, keepdims=True) - base), 0)
        ang = np.rad2deg(np.arctan2(top @ np.sin(net.theta_E), top @ np.cos(net.theta_E)))
        err = (ang - sim['cue_deg'] + 180) % 360 - 180
        held[nm] = (prof.max(1) - base[:, 0] > thr), (prof.max(1) - base[:, 0] > thr) & (np.abs(err) <= 22.5)
    return np.where(held['rate'][0], held['rate'][1], held['nmda'][1])


N_REC, N_TRIALS, BATCH = 330, 480, 64      # recorded cells (E and I in proportion), trials per session (60 per cue)


def batch(net, cue, seed, rec, **kw):
    """One batch of trials: the recorded cells' 10 ms counts, memory held and the time of each count bin."""
    sim = simulate(net, 45.0 * cue, seed=seed, rec_idx=rec, **kw)
    return sim['counts'], memory(sim, net), sim['t10']


def session(net, seed, sim_seed, n_trials=N_TRIALS, n_jobs=4, **kw):
    """A simulated session: recorded cells drawn at random over the ring and cues in random order (seed), trials
    simulated in batches of BATCH (n_jobs at a time), batch b seeded with sim_seed * 1000 + b. Returns the recorded
    cells' 10 ms counts, cue index, memory held, the time of each count bin and the recorded cells."""
    rng = np.random.default_rng(seed)
    NE, NI = net.p['N_E'], net.p['N_I']
    n_i = int(round(N_REC * NI / (NE + NI)))
    rec = np.sort(np.r_[rng.choice(NE, N_REC - n_i, replace=False), NE + rng.choice(NI, n_i, replace=False)])
    cue = rng.permutation(np.repeat(np.arange(8), n_trials // 8))
    parts = Parallel(n_jobs)(delayed(batch)(net, cue[i:i + BATCH], sim_seed * 1000 + i // BATCH, rec, **kw)
                             for i in range(0, n_trials, BATCH))
    return dict(counts=np.concatenate([p[0] for p in parts]), cue=cue, rec=rec, t10=parts[0][2],
                held=np.concatenate([p[1] for p in parts]))
