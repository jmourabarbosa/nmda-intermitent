"""Supplementary Figure 6: one imposed silence in both models, trials per longest Off period, and the fit of both models to
the On/Off statistics and the errors for each time constant."""
import matplotlib.pyplot as plt
import numpy as np

from .fig3 import letter, misfit_panel, single_dip_panel
from .style import GREY


def draw(single_dip, n, bin_ms, misfit):
    """single_dip: {model: (dip lengths, trials, memory held)}; n, bin_ms: trials per bin of the longest Off period and
    bin centres; misfit: results/ratemodel/misfit_tau.csv, fits to the On/Off statistics and the errors."""
    FW, FH, SIDE = 5.4, 1.95, 1.12
    fig = plt.figure(figsize=(FW, FH))
    a, b, c = (fig.add_axes([x0 / FW, 0.48 / FH, SIDE / FW, SIDE / FH]) for x0 in (0.55, 2.3, 4.05))
    single_dip_panel(a, single_dip); letter(a, 'a')
    w = bin_ms[1] - bin_ms[0]
    b.bar(bin_ms, n, width=0.85 * w, color=GREY, alpha=0.6, lw=0)
    b.set_ylim(0, 4000); b.set_yticks([0, 2000, 4000], ['0', '', '4000'])
    b.set_xlim(0, bin_ms[-1] + w / 2); b.set_xticks(np.linspace(0, bin_ms[-1] + w / 2, 4))
    b.set_xlabel('Longest Off period (ms)'); b.set_ylabel('Trials per bin', labelpad=1); letter(b, 'b')
    misfit_panel(c, misfit, 'Fit to On/Off and errors'); letter(c, 'c')
    return fig
