"""Supplementary Figure 6: one imposed silence in both models, the time constant fitted with the total Off time, and the
fit of both models to the On/Off statistics and the errors for each time constant."""
import matplotlib.pyplot as plt
import numpy as np

from .fig3 import XLABEL, bootstrap_panel, error_panel, letter, misfit_panel, single_dip_panel
from .style import GREY


def draw(single_dip, fits, misfit):
    """single_dip: {model: (dip lengths, trials, memory held)}; fits: {'longest_off', 'frac_off': behaviour.fit_tau};
    misfit: results/ratemodel/misfit_tau.csv, fits to the On/Off statistics and the errors."""
    FW, FH, SIDE = 5.4, 3.75, 1.12
    fig = plt.figure(figsize=(FW, FH))
    (a, b, c), (d, e, f) = ([fig.add_axes([x0 / FW, y0 / FH, SIDE / FW, SIDE / FH]) for x0 in (0.55, 2.3, 4.05)] for y0 in (2.3, 0.48))
    single_dip_panel(a, single_dip); letter(a, 'a')
    for ax, off, txt in ((b, 'longest_off', 'b'), (c, 'frac_off', 'c')):             # trials per bin
        n, cen = fits[off]['n'], fits[off]['bin_ms']
        w = cen[1] - cen[0]
        ax.bar(cen, n, width=0.85 * w, color=GREY, alpha=0.6, lw=0)
        ax.set_ylim(0, 4000); ax.set_yticks([0, 2000, 4000], ['0', '', '4000'])
        ax.set_xlim(0, cen[-1] + w / 2); ax.set_xticks(np.linspace(0, cen[-1] + w / 2, 4))
        ax.set_xlabel(XLABEL[off]); letter(ax, txt)
    b.set_ylabel('Trials per bin', labelpad=1)
    error_panel(d, fits['frac_off'], 'frac_off'); letter(d, 'd')
    bootstrap_panel(e, fits['frac_off']); letter(e, 'e')
    misfit_panel(f, misfit, 'Fit to On/Off and errors'); letter(f, 'f')
    return fig
