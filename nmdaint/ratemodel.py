"""Rate model of the memory network: two memory pools (cued c, uncued u) with shared inhibition I.

    tau_r  dr_X/dt = -r_X + Phi( w_s s_X + w_a r_X - w_I r_I + I_0 m(t) - w_ff q + cue_X + sigma xi_X )
    tau_I  dr_I/dt = -r_I + w_EI (r_c + r_u)              shared inhibition (competition)
    tau_ff dq/dt   = -q + m(t)                            feed-forward inhibition, lagging the common input

Phi(x) = r_max / (1 + exp(-(x - 1) / kappa)); xi are Ornstein-Uhlenbeck noises (tau_xi). Time in ms, rates in Hz.
m(t) is the common (attentional) input: 1, except during dips (Poisson onsets, gamma-distributed lengths) when it
drops to 1 - depth, with 10 ms ramps. When a dip ends, the lagging feed-forward inhibition gives both pools a
brief kick and the pool that kept more of its slow recurrent variable s wins the competition.

The slow recurrent variable s_X:
  'nmda'  NMDA gating,  tau_N ds_X/dt = -s_X + beta r_X (1 - s_X).
  'stp'   no slow synapse; the saturating synaptic activation S_X = g / (1 + g), g = beta r_X u_X / U, weighted by
          short-term facilitation u_X (Tsodyks-Markram; Mi, Katkov & Tsodyks 2017):
          du_X/dt = (U - u_X) / tau_f + U (1 - u_X) r_X, U = 0.3, tau_f = 1.5 s (depression off).
The memory is held at the end of the delay when the slow variable (NMDA gating, or facilitation u) of the cued pool
exceeds the uncued pool's by more than 0.05 (memory_correct).
Simulated with Brian 2 (Stimberg et al. 2019), one 'neuron' per trial: the Euler method at dt, the noises by their
exact step.
"""
import brian2 as b2
import numpy as np
from brian2 import ms
from scipy.ndimage import uniform_filter1d

b2.prefs.codegen.target = 'cython'
b2.BrianLogger.log_level_error()

FIXED = dict(r_max=150.0, kappa=0.06, w_a=0.0141, beta=0.02, w_I=0.04, w_EI=0.5, w_ff=0.8, tau_ff=15.0, I_0=1.496,
             tau_r=10.0, tau_I=1.0, tau_xi=10.0, cue_amp=1.0, cue_dur=50.0, t_pre=300.0, t_delay=1600.0, dt=0.1,
             U=0.3, tau_N=100.0, tau_f=1500.0)       # slow time constants: NMDA gating, facilitation
# fitted to the On/Off statistics of the all-units read-out (fit.py)
FIT = dict(nmda=dict(w_s=1.437, dip_rate=10.68, dip_mean=88.74, dip_shape=8.772, dip_depth=0.5852, sigma=0.007686),
           stp=dict(w_s=0.8586, dip_rate=4.933, dip_mean=186.2, dip_shape=0.7177, dip_depth=0.6782, sigma=0.01056))
# equations of one pool X (c: cued, u: uncued; {cue}: the cue current, to the cued pool only), its slow variable, and
# the shared inhibition and feed-forward inhibition
POOL = '''
dr{X}/dt = (-r{X} + r_max / (1 + exp(-(w_s * s{X} + w_a * r{X} - w_I * rI + I_0 * m(t, i) - w_ff * q + {cue}
                                    + sigma * n{X} - 1) / kappa))) / tau_r : 1
n{X} : 1                                                 # Ornstein-Uhlenbeck noise of unit variance (NOISE)
'''
NOISE = 'n{X} = n{X} * exp(-dt / tau_xi) + sqrt(1 - exp(-2 * dt / tau_xi)) * randn()'       # its exact step of dt
SLOW = dict(nmda='ds{X}/dt = (-s{X} + beta * r{X} * (1 - s{X})) / tau_N : 1',
            stp='''s{X} = beta * r{X} * u{X} / U / (1 + beta * r{X} * u{X} / U) : 1
                   du{X}/dt = (U - u{X}) / tau_f + U * (1 - u{X}) * r{X} * Hz : 1''')
SHARED = '''
drI/dt = (w_EI * (rc + ru) - rI) / tau_I : 1
dq/dt = (m(t, i) - q) / tau_ff : 1
'''
CUE = 'cue_amp * int(t >= t_pre and t < t_pre + cue_dur)'


def params(model='nmda', **over):
    return {'model': model, **FIXED, **FIT[model], **over}


def common_input(n_tr, T, p, rng, t_free=0.0, ramp=10.0):
    """(n_tr, T / dt) common input m(t) over T ms at resolution dt, with random dips after t_free ms (the dip process
    starts up to 500 ms before t_free, so that it is near-stationary there) and linear ramps of `ramp` ms at their
    edges. Shared by the rate model and the spiking network."""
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
    return uniform_filter1d(m, int(round(ramp / dt)), mode='constant', cval=1.0)       # running mean: linear ramps


def single_dip(p, n_tr, onset, length, ramp=10.0):
    """(n_tr, n) common input with one dip of the fitted depth from `onset` ms after cue onset."""
    t = np.arange(int(round((p['t_pre'] + p['cue_dur'] + p['t_delay']) / p['dt']))) * p['dt'] - p['t_pre']
    m = np.where((t >= onset) & (t < onset + length), 1 - p['dip_depth'], 1.0)
    return np.tile(uniform_filter1d(m, int(round(ramp / p['dt'])), mode='constant', cval=1.0), (n_tr, 1))


def simulate(p, n_tr, seed=0, quiet=0.0, m=None):
    """n_tr trials with pool c cued: 1 ms traces (n_tr, n_t) of rc, ru, sc, su (and uc, uu for 'stp'), the common
    input m, and the time t from cue onset. quiet: no dips in the first `quiet` ms after cue onset. m: a given
    common input (n_tr, n steps of dt) instead of random dips."""
    rng = np.random.default_rng(seed)
    T, stp = p['t_pre'] + p['cue_dur'] + p['t_delay'], p['model'] == 'stp'
    m = common_input(n_tr, T, p, rng, p['t_pre'] + quiet) if m is None else m
    b2.seed(int(rng.integers(0, 2 ** 31 - 1)))
    eqs = SHARED + ''.join((POOL + SLOW[p['model']]).format(X=X, cue=cue) for X, cue in (('c', CUE), ('u', '0')))
    ns = {k: v * ms if k.startswith(('tau_', 't_', 'cue_dur')) else v for k, v in p.items() if k not in ('model', 'dt')}
    G = b2.NeuronGroup(n_tr, eqs, method='euler', dt=p['dt'] * ms, namespace=dict(ns, m=b2.TimedArray(m.T, p['dt'] * ms)))
    G.rc = G.ru = G.rI = 1
    G.q, G.nc, G.nu = m[:, 0], 'randn()', 'randn()'
    if stp:
        G.uc = G.uu = p['U'] * (1 + p['tau_f'] * 1e-3) / (1 + p['U'] * p['tau_f'] * 1e-3)      # facilitation at rest (1 Hz)
    G.run_regularly('\n'.join(NOISE.format(X=X) for X in 'cu'))       # in this order (Brian draws several xi in hash order)
    rec = b2.StateMonitor(G, ['rc', 'ru', 'sc', 'su'] + ['uc', 'uu'] * stp, record=True, dt=1 * ms)
    b2.Network(G, rec).run(T * ms)
    every = int(round(1 / p['dt']))
    return dict({v: np.array(getattr(rec, v)) for v in rec.record_variables}, m=m[:, ::every], t=np.arange(m.shape[1] // every) - p['t_pre'])


def memory_trace(sim):
    """Cued minus uncued slow variable: NMDA gating, or facilitation u in the STP model."""
    return sim['uc'] - sim['uu'] if 'uc' in sim else sim['sc'] - sim['su']


def memory_correct(sim):
    """Memory held at the end of the delay: memory_trace above 0.05 over the last 100 ms."""
    return memory_trace(sim)[:, -100:].mean(1) > 0.05
