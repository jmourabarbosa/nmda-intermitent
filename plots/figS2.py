"""Supplementary Figure 2: validation of the model read-out on synthetic data, and the decoder's L2 penalty."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from nmdaint import decoder, onoff
from .figS1 import C_REP, C_RO, NAMES, labels, thresholds
from .style import GREY, INK, LIGHT, letter, limits

LO = -1.0        # lower end of the R2 axis; lower values are marked at the axis with their value
CHANCE = 0.5     # accuracy of a decoder of two cue locations at chance: the lower end of the accuracy axis


def draw(syn, E, ses, gains, targets, acc, r2):
    """syn: one row per synthetic session (synthetic.session); E: a synthetic example trial; ses: readout.load_data()[0];
    gains: the model's gain for each of the data's decoded populations in targets; targets: {synthetic level: the data's
    decoded population it matches}; acc: leave-one-out accuracy of the recordings (sessions x penalties, penalties as
    columns); r2: R2 of the proportional fit of the calibrated gain to the tuning strength of the synthetic neurons, per
    penalty (synthetic.gain_r2)."""
    LV = list(targets)
    plt.rcParams.update({'font.size': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
    fig = plt.figure(figsize=(7.2, 6.6))
    gs = GridSpec(3, 6, figure=fig, height_ratios=[1.0, 0.95, 0.95], hspace=0.75, wspace=1.3,
                  left=0.105, right=0.985, top=0.965, bottom=0.08)

    # a: synthetic example trial
    fx = fig.add_subplot(gs[0, 0:2])
    tt = E['tt']
    tsw = tt[(tt >= 0) & (tt <= 1400)]
    for i, j in onoff.runs(E['dip']):
        fx.axvspan(tsw[i], tsw[j - 1], color=LIGHT, alpha=0.7, lw=0)
    fx.plot(tt, E['z_pipeline'], color=INK, lw=0.8)
    fx.plot(tt, E['z_shortcut'], color=C_RO, lw=0.8)
    thresholds(fx)
    fx.set_xlim(-200, onoff.STATE_WIN[1])
    fx.set_xlabel('Time from cue onset (ms)'); fx.set_ylabel('z')
    labels(fx, [('Decoder on synthetic spikes', INK), (r'Read-out $c\cdot\Delta r + \eta$', C_RO), ('True dips', '#9e9e9e')],
           0.99, 0.98, 0.11, 'right')
    letter(fx, 'a', x=-0.4, y=1.02)

    # b: decoding strength of the synthetic decoder vs the data's decoders
    gx = fig.add_subplot(gs[0, 2:4])
    jit = np.random.default_rng(0).uniform(-0.08, 0.08, 8)
    vals = []
    for i, (lv, lab) in enumerate(targets.items()):
        v = ses[lab]['mu_on']
        gx.errorbar(i - 0.15, v.mean(), 2 * v.std(ddof=1) / np.sqrt(len(v)), fmt='o', color=INK, ms=3, capsize=0, elinewidth=0.6)
        w = syn[syn.level == lv].mu_on_pipeline.values
        gx.plot(i + 0.15 + jit[:len(w)], w, '.', color=C_RO, ms=3, alpha=0.7, mew=0)
        gx.plot([i + 0.05, i + 0.25], [w.mean()] * 2, color=C_RO, lw=1)
        vals += [*w, v.mean() + 2 * v.std(ddof=1) / np.sqrt(len(v))]
    gx.set_xticks(range(len(targets)), [NAMES.get(lab, lab) for lab in targets.values()])
    gx.set_xlim(-0.5, len(targets) - 0.5); limits(gx, 'y', 0, 5, vals)
    gx.set_ylabel('Decoding strength')
    labels(gx, [(f"Data ({len(ses['all']['mu_on'])} sessions)", INK), (f'Synthetic decoder ({syn.level.value_counts().iloc[0]} sessions)', C_RO)], 0.03, 0.98)
    letter(gx, 'b', x=-0.36, y=1.02)

    # c: gain recovered by the calibration against the tuning strength of the synthetic neurons
    hx0 = fig.add_subplot(gs[0, 4:6])
    kk, cc = syn.k.values, syn.gain_c.values
    slope = float((kk * cc).sum() / (kk * kk).sum())
    hx0.plot(kk + np.random.default_rng(1).uniform(-0.12, 0.12, len(kk)), cc, '.', color=C_RO, ms=3, alpha=0.7, mew=0)
    kmax = limits(hx0, 'x', 0, 9, kk)[1]
    xs_ = np.linspace(0, kmax, 10)
    hx0.plot(xs_, slope * xs_, color=GREY, lw=0.7, ls=(0, (3, 2)))
    limits(hx0, 'y', 0, 0.11, cc)
    hx0.set_xlabel('Tuning strength (Hz)'); hx0.set_ylabel('Calibrated gain c')
    gm_ = syn.groupby('level').gain_c.mean()
    labels(hx0, [('Recovered c: ' + ', '.join(f'{gm_[lv]:.3f}' for lv in LV), C_RO),
                 ('Model c: ' + ', '.join(f'{gains[lab]:.3f}' for lab in targets.values()), INK), ('Dashed: proportional fit', GREY)],
           0.03, 0.98, 0.11)
    letter(hx0, 'c', x=-0.36, y=1.02)

    # d: agreement of the read-out with the decoder
    mu_lv = syn.groupby('level').mu_on_pipeline.mean()
    gx2 = fig.add_subplot(gs[1, 0:2])
    for q, (col, c_) in enumerate((('corr_z_pipeline_repeat', C_REP), ('corr_z_pipeline_vs_shortcut', C_RO))):
        s = syn.groupby('level')[col].agg(['mean', 'sem']).loc[LV]
        gx2.errorbar(np.arange(3) + (q - 0.5) * 0.2, s['mean'], 2 * s['sem'], fmt='o', color=c_, ms=3, capsize=0, elinewidth=0.6)
    gx2.set_xticks(range(3), [f'{lv.capitalize()}\n({mu_lv[lv]:.1f})' for lv in LV])
    gx2.set_xlim(-0.5, 2.5); gx2.set_ylim(0, 1)
    gx2.set_xlabel('Decoding strength'); gx2.set_ylabel('Correlation with decoder z')
    labels(gx2, [('Decoder rerun (new spikes)', C_REP), ('Read-out', C_RO)], 0.03, 0.98)
    letter(gx2, 'd', x=-0.4, y=1.02)

    # e: On/Off statistics, decoder vs read-out
    hs = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, 2:6], wspace=0.75)
    for q, (st, lab) in enumerate((('n_on', 'On per trial'), ('n_off', 'Off per trial'), ('frac_off', 'Fraction Off'))):
        hx = fig.add_subplot(hs[q])
        for r_, (pre, c_) in enumerate((('pipeline', INK), ('shortcut', C_RO))):
            s = syn.groupby('level')[f'{pre}_{st}'].agg(['mean', 'sem']).loc[LV]
            hx.errorbar(np.arange(3) + (r_ - 0.5) * 0.25, s['mean'], 2 * s['sem'], fmt='o', color=c_, ms=2.5, capsize=0, elinewidth=0.6)
        hx.set_xticks(range(3), ['Weak', 'Medium', 'Strong'], rotation=45, ha='right', rotation_mode='anchor')
        hx.set_xlim(-0.6, 2.6)
        hx.set_ylabel(lab, labelpad=1)
        if q == 0:
            letter(hx, 'e', x=-0.75, y=1.02)
        if q == 1:
            labels(hx, [('Decoder', INK), ('Read-out', C_RO)], 0.97, 0.98, 0.11, 'right')

    # f, g: the decoder's L2 penalty, accuracy of the recordings' decoder and R2 of the read-out's gain
    ax, bx = fig.add_subplot(gs[2, 0:3]), fig.add_subplot(gs[2, 3:6])
    for a in (ax, bx):
        a.axvline(decoder.LAM, color=GREY, ls=':', lw=0.8)
        a.set_xscale('log')
        a.set_xlim(decoder.LAMS[0] / 3, decoder.LAMS[-1] * 1.6)
        a.set_xticks(10.0 ** np.arange(-3, 6, 2))
        a.minorticks_off()
        a.set_xlabel(r'L2 penalty $\lambda$')
    ax.text(decoder.LAM * 1.4, 0.98, rf'$\lambda$ = {decoder.LAM:,.0f}', color=GREY, fontsize=7, va='top',
            transform=ax.get_xaxis_transform())

    lam, m, se = acc.columns.values, acc.mean().values, acc.sem().values
    ax.fill_between(lam, m - se, m + se, color=INK, alpha=0.15, lw=0)
    ax.plot(lam, m, '-o', color=INK, ms=2.2, lw=1)
    ax.set_ylim(CHANCE, 0.75); ax.set_yticks([0.5, 0.6, 0.7])              # from chance
    ax.text(0.03, 0.02, 'Chance', color=GREY, fontsize=7, va='bottom', transform=ax.transAxes)
    ax.set_ylabel('Leave-one-out accuracy')
    letter(ax, 'f', x=-0.24, y=1.02)

    v, low = r2[r2.r2 >= LO], r2[r2.r2 < LO]
    bx.errorbar(v.lam, v.r2, [v.r2 - np.maximum(v.r2_lo, LO), v.r2_hi - v.r2], color=INK, marker='o', ms=3, lw=1,
                capsize=2, elinewidth=0.8)
    bx.plot(low.lam, np.full(len(low), LO + 0.08), 'v', color=INK, ms=4.5, mew=0, clip_on=False)
    for x, y in zip(low.lam, low.r2):
        bx.text(x, LO + 0.16, f'{y:.1f}'.replace('-', '\u2212'), color=INK, fontsize=6, ha='center', va='bottom')
    bx.axhline(0, color=LIGHT, lw=0.6)
    bx.set_ylim(LO, 1.03)
    bx.set_ylabel('R² of the proportional fit')
    letter(bx, 'g', x=-0.22, y=1.02)
    return fig
