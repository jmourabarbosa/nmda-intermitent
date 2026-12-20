"""Figure 2: On/Off statistics against decoding strength when the same 25 sessions are subsampled in different ways,
and the NMDA model read out at varying gain."""
import matplotlib.pyplot as plt
import numpy as np

from nmdaint import readout
from .style import C_OFF, C_ON, INK, LIGHT, letter
from .unit_sets import PANELS

MARKERS = {'top': ('^', 'Most selective'), 'random': ('o', 'Random'), 'all': ('s', 'All neurons')}


def sem(v):
    return np.std(v, ddof=1) / np.sqrt(len(v))


def draw(back, sub, test, sweep):
    """back: every session and population of readout.SETS (drawn faint); sub: the populations of readout.SUBSAMPLES,
    the same sessions in each (mean +- SEM over sessions); test: per statistic, the median within-session Spearman
    rho with decoding strength and its P (columns rho, p); sweep: the model at varying gain (readout.gain_sweep)."""
    fig, axs = plt.subplots(2, 3, figsize=(6.6, 4.2), gridspec_kw=dict(hspace=0.55, wspace=0.55, left=0.09, right=0.98,
                                                                       top=0.94, bottom=0.11))
    mu = sub['all']['mu_on']
    band = mu.mean() + np.array([-2, 2]) * sem(mu)                                 # the fitted decoder, mean +- 2 SEM
    for j, (a, (key, name, state)) in enumerate(zip(axs.ravel(), PANELS)):
        col = C_ON if state == 'on' else C_OFF
        a.axvspan(*band, color=LIGHT, lw=0, zorder=0)
        a.text(np.sqrt(band[0] * band[1]), 0.98, 'Fitted', transform=a.get_xaxis_transform(), rotation=90, ha='center',
               va='top', fontsize=7)
        for lab, d in back.items():                                                # one faint dot per session and population
            a.scatter(d['mu_on'], d[key], s=10, marker=MARKERS[readout.SETS[lab][0]][0], lw=0, facecolor=col,
                      alpha=0.25, zorder=1)
        for kind in ('top', 'random'):                                             # each kind joined in order of size
            labs = [lab for lab, (s, _) in readout.SUBSAMPLES.items() if s == kind]
            a.plot([sub[lab]['mu_on'].mean() for lab in labs], [sub[lab][key].mean() for lab in labs], color=col,
                   lw=0.6, alpha=0.6, zorder=2)
        for lab, (kind, k) in readout.SUBSAMPLES.items():
            d = sub[lab]
            x, y = d['mu_on'].mean(), d[key].mean()
            a.errorbar(x, y, xerr=sem(d['mu_on']), yerr=sem(d[key]), fmt=MARKERS[kind][0], ms=5, mfc=col, mec=INK,
                       mew=0.5, ecolor=INK, elinewidth=0.6, capsize=0, zorder=4)
            if j == 0 and k in (readout.KS[0], readout.KS[-1]):
                a.annotate(f'k = {k}' if k == readout.KS[0] else str(k), (x, y), xytext=(0, 6),
                           textcoords='offset points', ha='center', fontsize=5.5)
        a.plot(sweep.mu_on, sweep[key], color=INK, lw=1.2, zorder=3)
        top = state == 'on' or key == 'frac_off'                                   # an empty corner of each panel
        p = f'{test.p[key]:.0e}'.replace('e-0', 'e-')
        a.text(0.03 if state == 'on' else 0.97, 0.97 if top else 0.03,
               f'ρ = {test.rho[key]:.2f}\nP = {p}'.replace('-0.', '−0.'), transform=a.transAxes,
               ha='left' if state == 'on' else 'right', va='top' if top else 'bottom', fontsize=6.5)
        a.set_xscale('log'); a.set_xlim(0.8, 8); a.set_xticks([1, 2, 4, 8], ['1', '2', '4', '8']); a.minorticks_off()
        a.set_ylim(0, 1 if 'frac' in key else 8 if key[:2] == 'n_' else 300)
        if 'frac' in key:
            a.set_yticks([0, 0.5, 1], ['0', '', '1'])
        a.set_ylabel(name)
        letter(a, 'abcdef'[j], x=-0.38, y=1.02)
    for a in axs[1]:
        a.set_xlabel('Decoding strength')
    h = [plt.Line2D([], [], ls='', marker=m, mfc='w', mec=INK, mew=0.6, ms=4, label=t) for m, t in MARKERS.values()]
    h += [plt.Line2D([], [], color=INK, lw=1.2, label='Model')]
    axs[0, 0].legend(handles=h, loc='upper right', bbox_to_anchor=(1.12, 1.05), fontsize=6, handletextpad=0.4,
                     labelspacing=0.25, borderaxespad=0.1)
    return fig
