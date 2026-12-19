"""Figure 1: an example trial of the rate model read out at three gains, the On/Off length distributions at the
calibrated gain and the mean lengths at the three gains."""
import matplotlib.pyplot as plt
import numpy as np

from nmdaint import onoff
from .style import C_OFF, C_ON, C_UN, GREY, INK, LIGHT, letter, shade

SHADES = {'off': ('#16606d', C_OFF, '#86d3e0'), 'on': ('#9c1215', C_ON, '#f39a9c')}
Z_INK = ('#7f7f7f', INK, '#bdbdbd')


def draw(e, lengths, gains, quiet, cue_dur, r_max):
    """e: the example trial (t, rc, ru, sc, su, m at 1 ms; tz, dw, eta, state of the read-out; gain); gains: {name:
    gain relative to the calibrated one}, the calibrated one (1) in the middle; lengths: {name: onoff.stats of all
    simulated trials read out at that gain}; quiet: ms of delay without dips; cue_dur: ms; r_max: rate ceiling (Hz)."""
    GAINS = [(k, f, k.capitalize()) for k, f in gains.items()]
    t, tz, state = e['t'], e['tz'], e['state']
    span = t[-1] + 1 - t[0]                                    # arrows sized as a fraction of the time axis
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.0, 0.35, 2.0], hspace=0.22, left=0.08, right=0.71, top=0.9, bottom=0.14)
    gh = fig.add_gridspec(2, 1, hspace=0.45, left=0.85, right=0.99, top=0.9, bottom=0.14)
    a, b, d = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    # a, top: pool rates and NMDA gating
    shade(a, tz, state)
    a.axvspan(0, cue_dur, color=LIGHT, lw=0)
    a.plot(t, e['rc'] / r_max, color=INK)
    a.plot(t, e['sc'], color=INK, ls=(0, (1, 1.5)))
    a.plot(t, e['ru'] / r_max, color=C_UN, lw=1.1, zorder=4)
    a.plot(t, e['su'], color=C_UN, ls=(0, (1, 1.5)), zorder=4)
    a.set_ylim(-0.06, 1)                                       # below 0, so that the silent uncued pool shows
    a.set_yticks([0, 0.5, 1], ['0', '', '1']); a.set_ylabel('Rate / NMDA')
    xa = a.get_xaxis_transform()
    for dx, label in ((1, 'With attention fluctuations'), (-1, 'Without attention fluctuations')):
        a.annotate('', xy=(quiet + dx * span * 160 / 2800, 1.06), xytext=(quiet + dx * span * 15 / 2800, 1.06), xycoords=xa,
                   textcoords=xa, arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.6, mutation_scale=5), annotation_clip=False)
        a.text(quiet + dx * span * 180 / 2800, 1.06, label, transform=xa, fontsize=7.5, va='center', ha='left' if dx > 0 else 'right')
    mid = (t > quiet / 2 - 100) & (t < quiet / 2 + 100)       # labels in the middle of the delay without dips
    a.text(quiet / 2, e['sc'][mid].max() + 0.04, 'NMDA, cued pool', fontsize=7.5, ha='center', va='bottom')
    a.text(quiet / 2, e['rc'][mid].min() / r_max - 0.04, 'Rate, cued pool', fontsize=7.5, ha='center', va='top')
    a.text(quiet / 2, 0.03, 'Uncued pool (rate and NMDA)', color=C_UN, fontsize=7.5, ha='center', va='bottom')
    for lab, v, c in (('Off', -1, C_OFF), ('On', 1, C_ON)):  # the first Off state, the first On state with dips
        first = [(a0, b0) for a0, b0 in onoff.runs(state == v) if v == -1 or tz[a0] > quiet][:1]
        for a0, b0 in first:
            a.text((tz[a0] + tz[b0 - 1]) / 2, 0.96, lab, color=c, fontsize=7.5, va='top', ha='center')
    letter(a, 'a')
    # a, middle: common input
    b.plot(t, e['m'], color=INK, lw=0.7)
    b.set_ylim(0, 1.1); b.set_yticks([])
    b.spines['left'].set_visible(False); b.spines['bottom'].set_visible(False); b.tick_params(bottom=False)
    b.text(-0.01, 0.5, 'Attention\nsignal', transform=b.transAxes, ha='right', va='center', fontsize=7.5)
    # a, bottom: decoding z at three gains, same noise
    shade(d, tz, state)
    for (_, f, _), c in zip(GAINS, Z_INK):
        d.plot(tz, f * e['gain'] * e['dw'] + e['eta'], color=c, lw=0.9 if f == 1.0 else 0.7, zorder=3 if f == 1.0 else 2)
    for q, ((_, _, lab), c) in enumerate(zip(GAINS, Z_INK)):        # one row per gain, right of the panel
        d.text(1.005, 0.95 - 0.15 * q, lab + ' gain', transform=d.transAxes, color=c, fontsize=7.5, va='top')
    for y, c, txt, va in ((0, GREY, '', 'center'), (onoff.ON_Z, C_ON, 'P < 0.05', 'bottom'), (onoff.OFF_Z, C_OFF, 'P > 0.20', 'top')):
        d.axhline(y, color=c, ls=(0, (3, 2)), lw=0.6)
        d.text(1.005, y, txt, transform=d.get_yaxis_transform(), color=c, fontsize=7.5, va=va)   # labels above and below
    z = e['gain'] * e['dw'] + e['eta']
    top = max(gains.values()) * e['gain'] * e['dw'].max() + e['eta'].max() + 0.3
    d.set_ylim(z.min() - 0.3, top)
    d.set_yticks([0, 5, 10], ['0', '', '10']) if top < 15 else None
    d.set_ylabel('Decoding z')
    d.set_xlabel('Time from cue onset (ms)')
    for ax in (a, b, d):
        ax.axvline(quiet, color=GREY, ls=(0, (3, 2)), lw=0.6)
        ax.set_xlim(t[0], t[-1] + 1)
    for ax in (a, b):
        ax.tick_params(labelbottom=False)
    # b: length distribution at the calibrated gain (fraction of states in 40 ms bins); triangles: mean length at each gain
    mid = lengths[next(k for k, f in gains.items() if f == 1)]
    hist = {name: (mid[f'h_{name}'][:30][0::2] + mid[f'h_{name}'][:30][1::2]) / max(mid[f'h_{name}'].sum(), 1) for name in ('off', 'on')}
    top = np.ceil(max(h.max() for h in hist.values()) * 10) / 10          # same axis for both states
    for j, (name, c) in enumerate((('off', C_OFF), ('on', C_ON))):
        h = fig.add_subplot(gh[j], sharex=fig.axes[-1] if j else None)
        h.bar(np.arange(0, 600, 40), hist[name], width=40, align='edge', color=c, lw=0)
        for i, (key, _, lab) in enumerate(GAINS):
            h.plot(lengths[key][f'{name}_mean'], 0.96 * top, 'v', ms=4.5, color=SHADES[name][i], mec=INK, mew=0.4, clip_on=False,
                   zorder=5)
            h.text(0.97, 0.66 - 0.17 * i, f"{lab}, {float(lengths[key][f'n_{name}']):.1f}/trial", transform=h.transAxes,
                   ha='right', va='top', color=SHADES[name][i], fontsize=6.5)
        h.set_xlim(0, 620); h.set_xticks([0, 200, 400, 600])
        h.set_ylim(0, top); h.set_yticks([0, top / 2, top], ['0', '', f'{top:g}'])
        h.set_ylabel('Fraction\nof states', labelpad=-14)
        h.text(0.97, 0.9, f'{name.capitalize()} states', transform=h.transAxes, ha='right', va='top', color=c, fontsize=7.5)
        if j == 0:
            h.tick_params(labelbottom=False)
            letter(h, 'b', x=-0.55, y=1.0)
        else:
            h.set_xlabel('State length (ms)')
    return fig
