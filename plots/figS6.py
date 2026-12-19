"""Supplementary Figure 6: total Off time and the longest Off period as predictors of errors."""
import matplotlib.pyplot as plt

from nmdaint.behaviour import wilson
from .fig3 import letter, weights_panel
from .style import C_FIT, GREY, INK, limits, plain_log

TITLES = {'frac_off': 'Total Off time', 'longest_off': 'Longest Off period'}


def draw(fits, glmm, weights):
    """fits: {'frac_off', 'longest_off': behaviour.fit_tau with 'bin_ms' and 'p_correct_model'}; glmm, weights:
    behaviour.glmm with the longest Off period in place of the total Off time."""
    FW, FH, W, H = 7.2, 3.5, 1.5, 1.05
    fig = plt.figure(figsize=(FW, FH))
    box = lambda x0, y0, w=W, h=H: fig.add_axes([x0 / FW, y0 / FH, w / FW, h / FH])
    for j, (off, f) in enumerate(fits.items()):
        x0 = 0.6 + 2.15 * j
        n, err, cen = f['n'], f['n'] - f['k'], f['bin_ms']
        width = 0.85 * (cen[1] - cen[0])
        xmax = cen[-1] + (cen[1] - cen[0]) / 2                                 # the delay window (ms)
        # a, b: trials and errors per bin
        a = box(x0, 2.05)
        a.bar(cen, n, width=width, color=GREY, alpha=0.6, lw=0)
        a.bar(cen, err, width=width, color=C_FIT, lw=0)
        a.set_yscale('log'); a.set_ylim(top=6000); plain_log(a, 5)
        a.set_xlim(0, xmax); a.set_xticks([0, xmax / 3, 2 * xmax / 3, xmax], [])
        a.set_title(TITLES[off], fontsize=8, pad=4)
        if j == 0:
            a.set_ylabel('Trials per bin')
            a.text(0.97, 0.97, 'All trials', color=GREY, fontsize=7, ha='right', va='top', transform=a.transAxes)
            a.text(0.97, 0.84, 'Errors', color=C_FIT, fontsize=7, ha='right', va='top', transform=a.transAxes)
        letter(a, 'ab'[j])
        # c, d: error rate, data and the best-fitting NMDA model
        a = box(x0, 0.5)
        pe = err / n
        hi, lo = (1 - v for v in wilson(f['k'], n))                           # of the error rate
        a.plot(cen, 1 - f['p_correct_model'], color=C_FIT, lw=1.2)
        a.errorbar(cen, pe, yerr=[pe - lo, hi - pe], fmt='o', ms=3, color=INK, elinewidth=0.6, capsize=0)
        a.set_xlim(0, xmax); a.set_xticks([0, xmax / 3, 2 * xmax / 3, xmax])
        limits(a, 'y', 0, 0.15, [lo, hi], [0, 0.05, 0.1, 0.15], ['0', '', '0.1', ''])
        a.set_xlabel(f'{TITLES[off]} (ms)')
        if j == 0:
            a.set_ylabel('Error rate')
            a.text(1 / 30, 0.95, 'Monkeys', fontsize=6.5, color=INK, va='top', transform=a.transAxes)
        a.text(1 / 30, 0.83, rf"NMDA, $\tau_N$ = {float(f['tau']):.0f} ms", fontsize=6.5, color=C_FIT, va='top',
               transform=a.transAxes)
        letter(a, 'cd'[j])
    # e: the mixed model of errors with the longest Off period in place of the total Off time
    a = box(5.95, 1.2, 1.12, 1.12)
    weights_panel(a, glmm, weights)
    a.set_title('Errors, mixed model', fontsize=8, pad=4)
    letter(a, 'e', x=-0.88)
    return fig
