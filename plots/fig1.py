"""Figure 1: schematics of the task with its decoder and of the rate model, an example trial of the model read out at
three gains, the On/Off length distributions at the calibrated gain and the mean lengths at the three gains."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from nmdaint import onoff
from .style import C_OFF, C_ON, C_UN, GREY, INK, LIGHT, length_fractions, letter, shade

SHADES = {'off': ('#16606d', C_OFF, '#86d3e0'), 'on': ('#9c1215', C_ON, '#f39a9c')}
Z_INK = ('#7f7f7f', INK, '#bdbdbd')


def arrow(ax, a, b, style='-|>', color=INK, rad=0.0, lw=0.8, size=6):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, color=color, lw=lw, mutation_scale=size, shrinkA=0, shrinkB=0,
                                 connectionstyle=f'arc3,rad={rad}'))


def task_panel(ax):
    """Schematic of the task and of the decoder of Panichello et al. (2024), in a 10 x 10 box. The dots are made up."""
    label = dict(ha='center', va='center', fontsize=6)
    angles, cue = np.deg2rad(45 * np.arange(8)), 1
    toward = np.array([np.cos(angles), np.sin(angles)]).T
    # the trial
    for i, name in enumerate(('Fixation', 'Cue', 'Delay', 'Saccade')):
        centre = np.array([1.1 + 2.6 * i, 8.2])
        ax.add_patch(Rectangle(centre - 1.1, 2.2, 2.2, fc='#ececec', ec=INK, lw=0.5, clip_on=False))
        if name == 'Saccade':
            arrow(ax, centre, centre + 0.75 * toward[cue], size=5)
        else:
            ax.plot(*centre, 'o', ms=2, color=INK, mew=0)
        if name == 'Cue':
            ax.plot(*(centre + 0.75 * toward[cue]), 's', ms=3.6, color=INK, mew=0)
        ax.text(centre[0], 6.6, name, **label)
    # the two locations that the decoder compares, and the separation between them
    for i, (x, y) in enumerate(np.array([1.75, 2.75]) + 1.25 * toward):
        ax.plot(x, y, 's', color={cue: INK, cue + 4: C_UN}.get(i, LIGHT), ms=5 if i in (cue, cue + 4) else 3.6, mew=0)
    ax.plot(*np.array([[0.35, 4.15], [3.15, 1.35]]).T, color=GREY, lw=0.8, zorder=1)
    ax.text(3.0, 4.3, 'Cued', **label)
    ax.text(1.0, 0.9, 'Opposite', color=C_UN, **label)
    # the decoder: its boundary and the regions labelled On and Off (z beyond the thresholds of c)
    ax.plot([5, 5, 9.7], [4.85, 0.75, 0.75], color=INK, lw=0.6)
    ax.text(7.35, 0.3, 'Rate, neuron 1', **label)
    ax.text(4.5, 2.8, 'Rate, neuron 2', rotation=90, **label)
    rng = np.random.default_rng(2942)
    for c, centre in ((INK, (7.95, 2.2)), (C_UN, (6.65, 3.5))):              # overlapping: some trials are misclassified
        ax.plot(*(centre + np.clip(rng.normal(0, 0.62, (20, 2)), -1.25, 1.25)).T, 'o', ms=1.9, color=c, mew=0, alpha=0.75)
    x = np.linspace(5, 9.7, 500)
    at = lambda z: np.clip(x - 4.45 - 0.75 * z, 0.75, 4.85)                    # z grows with the distance from the boundary
    ax.fill_between(x, at(onoff.OFF_Z), 4.85, color=C_OFF, alpha=0.15, lw=0)
    ax.fill_between(x, 0.75, at(onoff.ON_Z), color=C_ON, alpha=0.15, lw=0)
    ax.plot([5.2, 9.3], [0.75, 4.85], color=GREY, lw=0.8)
    ax.text(5.6, 1.95, 'Off', color=C_OFF, **{**label, 'fontsize': 6.5})
    ax.text(9.3, 1.15, 'On', color=C_ON, **{**label, 'fontsize': 6.5})


def model_panel(ax):
    """Schematic of the rate model, in a 10 x 10 box."""
    label = dict(ha='center', va='center', fontsize=6.5, zorder=4)
    ax.plot([3, 4, 4, 4.7, 4.7, 5.7, 5.7, 6.1, 6.1, 7], 8.35 + 0.8 * np.array([1, 1, 0, 0, 1, 1, 0, 0, 1, 1]), color=INK)
    ax.text(5, 9.75, 'Attention signal', **label)
    ax.text(0.7, 9.05, 'Cue', **label)
    arrow(ax, (0.7, 8.6), (1.85, 6.15))
    ax.add_patch(Circle((5, 1.2), 0.95, fc=LIGHT, ec=INK, lw=0.8))
    ax.text(5, 1.2, 'Inh.', **label)
    for s, c, name in ((-1, INK, 'Cued'), (1, C_UN, 'Uncued')):               # s: side of the pool
        x = 5 + 2.4 * s
        ax.add_patch(Circle((x, 4.9), 1.2, fc='white', ec=c, lw=1.3, zorder=3))
        ax.text(x, 4.9, f'{name}\npool', color=c, linespacing=1.0, **label)
        arrow(ax, (5 + 0.35 * s, 8.1), (x - 0.75 * s, 6.2))                    # attention
        arrow(ax, (x + s, 5.65), (x + 1.05 * s, 4.22), color=c, rad=-1.9 * s, lw=1.1)          # self-excitation
        ax.text(x + 1.8 * s, 3.65, 'NMDAr', color=c, **{**label, 'fontsize': 6})
        arrow(ax, (x - 0.15 * s, 3.62), (5 + s, 1.2), color=c, rad=-0.25 * s)  # to and from the shared inhibition
        arrow(ax, (5 + 0.6 * s, 2.05), (x - s, 3.78), style='|-|,widthA=0,widthB=.25', size=7)


def draw(e, lengths, gains, quiet, cue_dur, r_max):
    """e: the example trial (t, rc, ru, sc, su, m at 1 ms; tz and, of the read-out, z = {name: z at that gain} and the
    state at the calibrated gain); gains: {name: gain relative to the calibrated one}, the calibrated one (1) in the
    middle; lengths: {name: onoff.stats of all simulated trials read out at that gain}; quiet: ms of delay without
    dips; cue_dur: ms; r_max: rate ceiling (Hz)."""
    GAINS = [(k, f, k.capitalize()) for k, f in gains.items()]
    t, tz, state = e['t'], e['tz'], e['state']
    span = t[-1] + 1 - t[0]                                    # arrows sized as a fraction of the time axis
    FW, FH = 7.2, 3.75
    fig = plt.figure(figsize=(FW, FH))
    box = lambda x0, y0, w, h: fig.add_axes([x0 / FW, y0 / FH, w / FW, h / FH])
    for panel, y0, name in ((task_panel, 1.93, 'a'), (model_panel, 0.12, 'b')):
        s = box(0.12, y0, 1.55, 1.55)
        s.set_xlim(0, 10); s.set_ylim(0, 10); s.axis('off')
        panel(s)
        letter(s, name, x=-0.02, y=1.0)
    a, b, d = box(2.42, 2.13, 2.95, 1.3), box(2.42, 1.77, 2.95, 0.24), box(2.42, 0.42, 2.95, 1.25)
    # c, top: pool rates and NMDA gating
    shade(a, tz, state)
    a.axvspan(0, cue_dur, color=LIGHT, lw=0)
    a.plot(t, e['rc'] / r_max, color=INK)
    a.plot(t, e['sc'], color=INK, ls=(0, (1, 1.5)))
    a.plot(t, e['ru'] / r_max, color=C_UN, lw=1.1, zorder=4)
    a.plot(t, e['su'], color=C_UN, ls=(0, (1, 1.5)), zorder=4)
    a.set_ylim(-0.06, 1)                                       # below 0, so that the silent uncued pool shows
    a.set_yticks([0, 0.5, 1], ['0', '', '1']); a.set_ylabel('Rate / NMDA')
    xa = a.get_xaxis_transform()
    for dx, label in ((1, 'Fluctuating attention'), (-1, 'Constant attention')):
        a.annotate('', xy=(quiet + dx * span * 160 / 2800, 1.06), xytext=(quiet + dx * span * 15 / 2800, 1.06), xycoords=xa,
                   textcoords=xa, arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.6, mutation_scale=5), annotation_clip=False)
        a.text(quiet + dx * span * 180 / 2800, 1.06, label, transform=xa, fontsize=7.5, va='center', ha='left' if dx > 0 else 'right')
    mid = (t > quiet / 2 - 100) & (t < quiet / 2 + 100)       # labels in the middle of the delay without dips
    low, high = sorted([(e['sc'][mid], 'NMDA, cued pool'), (e['rc'][mid] / r_max, 'Rate, cued pool')], key=lambda v: v[0].mean())
    a.text(quiet / 2, high[0].max() + 0.04, high[1], fontsize=7.5, ha='center', va='bottom')
    a.text(quiet / 2, low[0].min() - 0.04, low[1], fontsize=7.5, ha='center', va='top')
    a.text(quiet / 2, 0.03, 'Uncued pool', color=C_UN, fontsize=7.5, ha='center', va='bottom')
    for lab, v, c in (('Off', -1, C_OFF), ('On', 1, C_ON)):  # the first Off state, the first On state with dips
        first = [(a0, b0) for a0, b0 in onoff.runs(state == v) if v == -1 or tz[a0] > quiet][:1]
        for a0, b0 in first:
            a.text((tz[a0] + tz[b0 - 1]) / 2, 0.96, lab, color=c, fontsize=7.5, va='top', ha='center')
    letter(a, 'c', x=-0.17)
    # c, middle: common input
    b.plot(t, e['m'], color=INK, lw=0.7)
    b.set_ylim(0, 1.1); b.set_yticks([])
    b.spines['left'].set_visible(False); b.spines['bottom'].set_visible(False); b.tick_params(bottom=False)
    b.text(-0.01, 0.5, 'Attention\nsignal', transform=b.transAxes, ha='right', va='center', fontsize=7.5)
    # c, bottom: decoding z at three gains, same noise
    shade(d, tz, state)
    for (k, f, _), c in zip(GAINS, Z_INK):
        d.plot(tz, e['z'][k], color=c, lw=0.9 if f == 1.0 else 0.7, zorder=3 if f == 1.0 else 2)
    for q, ((_, _, lab), c) in enumerate(zip(GAINS, Z_INK)):        # one row per gain, right of the panel
        d.text(1.005, 0.95 - 0.15 * q, lab + ' gain', transform=d.transAxes, color=c, fontsize=7.5, va='top')
    for y, c, txt, va in ((0, GREY, '', 'center'), (onoff.ON_Z, C_ON, 'P < 0.05', 'bottom'), (onoff.OFF_Z, C_OFF, 'P > 0.20', 'top')):
        d.axhline(y, color=c, ls=(0, (3, 2)), lw=0.6)
        d.text(1.005, y, txt, transform=d.get_yaxis_transform(), color=c, fontsize=7.5, va=va)   # labels above and below
    top = max(z.max() for z in e['z'].values()) + 0.3
    d.set_ylim(min(z.min() for z in e['z'].values()) - 0.3, top)
    d.set_yticks([0, 5, 10], ['0', '', '10']) if top < 15 else None
    d.set_ylabel('Decoding z')
    d.set_xlabel('Time from cue onset (ms)')
    for ax in (a, b, d):
        ax.axvline(quiet, color=GREY, ls=(0, (3, 2)), lw=0.6)
        ax.set_xlim(t[0], t[-1] + 1)
    for ax in (a, b):
        ax.tick_params(labelbottom=False)
    # d: length distribution at the calibrated gain (fraction of states in 40 ms bins); triangles: mean length at each gain
    mid = lengths[next(k for k, f in gains.items() if f == 1)]
    hist = {name: length_fractions(mid[f'h_{name}']) for name in ('off', 'on')}
    top = np.ceil(max(h.max() for h in hist.values()) * 10) / 10          # same axis for both states
    for j, (name, c, y0, height) in enumerate((('off', C_OFF, 2.13, 1.3), ('on', C_ON, 0.42, 1.25))):
        h = box(6.27, y0, 0.8, height)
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
            letter(h, 'd', x=-0.5)
        else:
            h.set_xlabel('State length (ms)')
    return fig
