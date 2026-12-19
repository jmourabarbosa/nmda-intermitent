"""Supplementary Figure 5: the decoder's L2 penalty."""
import matplotlib.pyplot as plt
import numpy as np

from nmdaint import decoder
from .style import GREY, INK, LIGHT, letter

LO = -1.0        # lower end of the R2 axis; lower values are marked at the axis with their value
CHANCE = 0.5     # accuracy of a decoder of two cue locations at chance: the lower end of the accuracy axis


def draw(acc, r2):
    """acc: leave-one-out accuracy of the recordings (sessions x penalties, penalties as columns); r2: R2 of the
    proportional fit of the calibrated gain to the tuning strength of the synthetic neurons, per penalty
    (synthetic.gain_r2)."""
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.5))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.2, wspace=0.38)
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
    letter(ax, 'a', x=-0.24, y=1.0)

    v, low = r2[r2.r2 >= LO], r2[r2.r2 < LO]
    bx.errorbar(v.lam, v.r2, [v.r2 - np.maximum(v.r2_lo, LO), v.r2_hi - v.r2], color=INK, marker='o', ms=3, lw=1,
                capsize=2, elinewidth=0.8)
    bx.plot(low.lam, np.full(len(low), LO + 0.08), 'v', color=INK, ms=4.5, mew=0, clip_on=False)
    for x, y in zip(low.lam, low.r2):
        bx.text(x, LO + 0.16, f'{y:.1f}'.replace('-', '\u2212'), color=INK, fontsize=6, ha='center', va='bottom')
    bx.axhline(0, color=LIGHT, lw=0.6)
    bx.set_ylim(LO, 1.03)
    bx.set_ylabel('R² of the proportional fit')
    letter(bx, 'b', x=-0.22, y=1.0)
    return fig
