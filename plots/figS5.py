"""Supplementary Figure 5: choice of the decoder's L2 penalty by leave-one-out accuracy."""
import matplotlib.pyplot as plt
import numpy as np

from .style import C_FIT, INK


def draw(acc, best):
    """acc: leave-one-out accuracy (sessions x penalties, penalties as columns); best: the chosen penalty."""
    lam, m, se = acc.columns.values, acc.mean().values, acc.sem().values
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    fig.subplots_adjust(left=0.2, right=0.95, top=0.92, bottom=0.2)
    ax.fill_between(lam, m - se, m + se, color=INK, alpha=0.15, lw=0)
    ax.plot(lam, m, '-o', color=INK, ms=2.2, lw=1)
    ax.axvline(best, color=C_FIT, ls=':', lw=0.8)
    ax.text(best * 1.3, 0.98, rf'$\lambda$ = {best:g}', color=C_FIT, fontsize=7, va='top', transform=ax.get_xaxis_transform())
    ax.set_xscale('log')
    ax.set_xlim(lam[0], lam[-1]); ax.set_ylim(0.65, 0.75)
    ax.set_xticks(10.0 ** np.arange(-3, 6, 2))
    ax.set_xlabel(r'L2 penalty $\lambda$'); ax.set_ylabel('Leave-one-out accuracy')
    return fig
