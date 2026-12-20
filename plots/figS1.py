"""Supplementary Figure 1: reading the model out like the data."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from scipy.stats import norm

from nmdaint import onoff, readout
from .style import C_OFF, C_ON, GREY, INK, LIGHT, letter, limits, shade

C_RO, C_REP = '#2b83ba', GREY
POPC = {'all': INK, 'top 20': '#636363', 'rand 20': '#bdbdbd'}
FS = 6.5
NAMES = {'rand 20': 'Random 20', 'all': 'All units', 'top 20': 'Top 20'}


def thresholds(a):
    a.axhline(onoff.ON_Z, color=C_ON, lw=0.6, ls=(0, (3, 2)))
    a.axhline(onoff.OFF_Z, color=C_OFF, lw=0.6, ls=(0, (3, 2)))


def labels(a, items, x, y, dy=0.12, ha='left'):
    for n, (txt, c) in enumerate(items):
        a.text(x, y - n * dy, txt, color=c, transform=a.transAxes, ha=ha, va='top', fontsize=FS)


def hlabels(a, items, loc='upper right'):
    box = HPacker(children=[TextArea(t, textprops=dict(color=c, fontsize=FS)) for t, c in items], align='baseline', pad=0, sep=8)
    a.add_artist(AnchoredOffsetbox(loc, child=box, pad=0.1, borderpad=0.2, frameon=False))


def draw(m, acf, data_z, rho):
    """m: the model read-out example (t, rc, ru, m, tz, dw, eta, z, state, gain, rho, delay_z, mu_on_model, grid,
    mu_on_grid, mu_on_data); acf: pre-cue z autocorrelation per session, set and lag; data_z: delay z of one session
    with its mixture fit (session, z, gmm_weights, gmm_means, gmm_sds, mu_on_mean); rho: read-out noise share per
    kind of decoded population."""
    plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
    C0, RHO = float(m['gain']), float(m['rho'])
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.35, 1.0], hspace=0.45, wspace=1.3,
                  left=0.105, right=0.985, top=0.955, bottom=0.17)

    # a: one model trial through the read-out
    sub = GridSpecFromSubplotSpec(4, 1, subplot_spec=gs[0, :], hspace=0.2)
    t1, tz = m['t'], m['tz']
    ax = [fig.add_subplot(sub[0])]
    ax += [fig.add_subplot(sub[i], sharex=ax[0]) for i in (1, 2, 3)]
    for a in ax[:3]:
        for i, j in onoff.runs(m['m'] < 0.99):
            a.axvspan(t1[i], t1[j - 1], color=LIGHT, alpha=0.7, lw=0)
    ax[0].plot(t1, m['rc'], color=INK, lw=0.8)
    ax[0].plot(t1, m['ru'], color=GREY, lw=0.8)
    ax[0].set_ylabel('Rate (Hz)')
    hlabels(ax[0], [('Cued pool', INK), ('Uncued pool', GREY), ('Grey: dips of the common input', '#9e9e9e')])
    ax[1].plot(tz, m['dw'], color=INK, lw=0.8)
    ax[1].set_ylabel(r'$\Delta r$ (Hz)')
    labels(ax[1], [(r'$\Delta r$ = cued $-$ uncued rate, 100 ms windows every 10 ms', INK)], 0.99, 0.98, ha='right')
    ax[2].plot(tz, m['eta'], color=GREY, lw=0.6)
    ax[2].plot(tz, C0 * m['dw'], color=INK, lw=0.8)
    ax[2].set_ylabel('z units')
    hlabels(ax[2], [(rf'$c\cdot\Delta r$ ($c$ = {C0:.3f} per Hz)', INK), (rf'Noise $\eta$ ($\rho$ = {RHO})', GREY)])
    shade(ax[3], tz, m['state'])
    ax[3].plot(tz, m['z'], color=INK, lw=0.8)
    thresholds(ax[3])
    ax[3].set_ylabel('z')
    ax[3].set_xlabel('Time from cue onset (ms)')
    hlabels(ax[3], [(r'$z$ of $c\cdot\Delta r + \eta$ against 30 noise traces', INK), ('On', C_ON), ('Off', C_OFF)])
    for a in ax[:3]:
        plt.setp(a.get_xticklabels(), visible=False)
    ax[0].set_xlim(-200, onoff.STATE_WIN[1])
    for a in ax:
        a.yaxis.set_label_coords(-0.045, 0.5)
    letter(ax[0], 'a', x=-0.085, y=1.0)

    # b: pre-cue z autocorrelation of three decoded populations, and of the model's noise
    cx = fig.add_subplot(gs[1, 0:2])
    za = acf
    lag = np.arange(0, acf.lag_ms.max() + 1, 10)
    for pop in POPC:
        mean = za[za.set == pop].groupby('lag_ms').acf.mean()
        cx.plot(mean.index, mean.values, color=POPC[pop], lw=1.1)
        rho_k = rho[pop]
        cx.plot(lag, (1 - rho_k) * np.clip(1 - lag / readout.WIN, 0, None) + rho_k, color=POPC[pop], lw=0.9, ls=(0, (3, 2)))
    cx.axvline(readout.WIN, color=LIGHT, lw=0.6)
    cx.set_xlim(0, lag[-1]); cx.set_ylim(0, 1.02)
    cx.set_xlabel('Lag (ms)'); cx.set_ylabel('Pre-cue z autocorrelation')
    labels(cx, [('Solid: data, dashed: model noise', INK), ('All units', POPC['all']), ('Top 20', POPC['top 20']),
                ('Random 20', '#9e9e9e')], 0.98, 0.98, 0.11, 'right')
    letter(cx, 'b', x=-0.4, y=1.02)

    # c: delay z of one session with its mixture, and the model's delay z
    ex = data_z
    dx = fig.add_subplot(gs[1, 2:4])
    q = np.percentile(m['delay_z'], (0.1, 99.9))               # the paper's window, widened if the model leaves it
    lo_z, hi_z = min(-4, np.floor(q[0])), max(9, np.ceil(q[1]))
    bins = np.linspace(lo_z, hi_z, int(round((hi_z - lo_z) * 4)) + 1)
    h_data = dx.hist(ex['z'], bins, density=True, color=LIGHT, lw=0)[0]
    xs = np.linspace(lo_z, hi_z, 400)
    for q, ls in zip(np.argsort(ex['gmm_means']), ((0, (1.5, 1.5)), '-')):
        dx.plot(xs, ex['gmm_weights'][q] * norm.pdf(xs, ex['gmm_means'][q], ex['gmm_sds'][q]), color=INK, lw=0.9, ls=ls)
    h_model = dx.hist(m['delay_z'], bins, density=True, histtype='step', color=C_RO, lw=0.9)[0]
    mu_d = ex['gmm_means'].max()
    dx.axvline(mu_d, color=INK, lw=0.7, ls=(0, (3, 2)))
    dx.set_xlabel('Delay z (500-1,400 ms)'); dx.set_ylabel('Density')
    limits(dx, 'y', 0, 0.62, np.r_[h_data, h_model])
    labels(dx, [(f"Data, session {ex['session']}", '#9e9e9e'), ('Mixture: lower component', INK),
                ('Mixture: upper component', INK), ('Model', C_RO)], 0.99, 0.98, 0.1, 'right')
    dx.text(0.0, -0.36, f"Dashed: decoding strength (upper mean), session {mu_d:.2f};\nmean of sessions "
            f"{float(ex['mu_on_mean']):.2f}; model {float(m['mu_on_model']):.2f}", transform=dx.transAxes, fontsize=5.5,
            color=GREY, va='top')
    letter(dx, 'c', x=-0.36, y=1.02)

    # d: the model's decoding strength against the gain; the data's sets the gain
    ex_ = fig.add_subplot(gs[1, 4:6])
    ex_.plot(m['grid'], m['mu_on_grid'], color=C_RO, lw=1, marker='o', ms=2)
    ex_.axhline(float(m['mu_on_data']), color=INK, lw=0.7, ls=(0, (3, 2)))
    ex_.axvline(C0, color=INK, lw=0.7, ls=(0, (3, 2)))
    ex_.set_xscale('log')
    ex_.set_xlabel('Gain c (z per Hz)'); ex_.set_ylabel('Model decoding strength')
    labels(ex_, [('Data decoding strength', INK), (f'sets c = {C0:.3f}', INK)], 0.03, 0.98)
    letter(ex_, 'd', x=-0.36, y=1.02)
    return fig
