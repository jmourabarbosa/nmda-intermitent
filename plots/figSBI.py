"""Simulation-based inference of the rate models (scripts/sbi_run.py): posterior of the slow time constant, On/Off
misfit of the posterior samples, and the monkeys' errors predicted from them (medians and 95% intervals over the
posterior samples)."""
import matplotlib.pyplot as plt
import numpy as np

from nmdaint.behaviour import wilson
from .fig3 import letter
from .style import C_STP, GREY, INK

MODELS = dict(nmda=('NMDA', INK, 'tau_N'), stp=('STP', C_STP, 'tau_f'), stpd=('STP+D', '#e08214', 'tau_f'))    # +D: with depression
BINS = np.geomspace(20, 3000, 31)            # histogram of the time constants (ms)
Q = (2.5, 50, 97.5)                          # 95% interval and median


def tau_panel(ax, posterior):
    """Posterior of the slow time constant of each model; above, its median and 95% interval, and the model."""
    for i, (m, (name, col, tau)) in enumerate(MODELS.items()):
        t = posterior[m][tau]
        ax.hist(t, BINS, weights=np.full(len(t), 1 / len(t)), histtype='stepfilled', fc=col, alpha=0.2, lw=0)
        ax.hist(t, BINS, weights=np.full(len(t), 1 / len(t)), histtype='step', ec=col, lw=0.9)
        lo, med, hi = np.percentile(t, Q)
        y = [1.04 + 0.09 * i] * 2                                  # axes fraction
        ax.plot([lo, hi], y, color=col, lw=1.4, solid_capstyle='butt', transform=ax.get_xaxis_transform(), clip_on=False)
        ax.plot(med, y[0], 'o', ms=3.5, color=col, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.text(1.04, y[0], name, color=col, fontsize=6.5, va='center', transform=ax.transAxes)
    ax.set_xscale('log'); ax.set_xlim(BINS[0], BINS[-1]); ax.set_xticks([30, 100, 300, 1000, 3000], ['30', '100', '300', '1000', '3000'])
    ax.minorticks_off(); ax.set_xlabel('Time constant (ms)'); ax.set_ylabel('Posterior probability', labelpad=1)


def interval_panel(ax, posterior, column, label):
    """Median and 95% interval of one column of the posterior samples, for each model."""
    for i, (m, (name, col, _)) in enumerate(MODELS.items()):
        lo, med, hi = np.percentile(posterior[m][column], Q)
        ax.plot([i, i], [lo, hi], color=col, lw=1.4, solid_capstyle='butt')
        ax.plot(i, med, 'o', ms=4, color=col)
    ax.set_xlim(-0.6, len(MODELS) - 0.4); ax.set_xticks(range(len(MODELS)), [v[0] for v in MODELS.values()], fontsize=6.5)
    ax.set_ylabel(label, labelpad=1)


def error_panel(ax, posterior, k, n, bin_ms):
    """Error rate per bin of the longest Off period: the monkeys (Wilson 95% intervals) and each model's prediction."""
    for m, (name, col, _) in MODELS.items():
        lo, med, hi = np.percentile(1 - posterior[m].filter(like='correct_').values, Q, axis=0)
        ax.fill_between(bin_ms, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(bin_ms, med, color=col, lw=1.2)
    pe = 1 - k / n
    hi, lo = (1 - v for v in wilson(k, n))
    ax.errorbar(bin_ms, pe, yerr=[pe - lo, hi - pe], fmt='o', ms=3, color=GREY, elinewidth=0.6, capsize=0)
    xmax = bin_ms[-1] + (bin_ms[1] - bin_ms[0]) / 2                # the delay window (ms)
    ax.set_xlim(0, xmax); ax.set_xticks(np.linspace(0, xmax, 4)); ax.set_ylim(0, None)
    ax.set_xlabel('Longest Off period (ms)'); ax.set_ylabel('Error rate', labelpad=1)
    ax.text(1 / 30, 0.9, 'Monkeys', fontsize=6.5, color=GREY, transform=ax.transAxes)


def draw(posterior, k, n, bin_ms):
    """posterior: {model: results/sbi/posterior_MODEL.csv}; k, n: correct trials and trials per bin of the longest Off
    period (bin centres bin_ms)."""
    FW, FH, SIDE, BOT = 7.2, 2.1, 1.12, 0.48
    fig = plt.figure(figsize=(FW, FH))
    a, b, c, d = (fig.add_axes([x0 / FW, BOT / FH, SIDE / FW, SIDE / FH]) for x0 in (0.6, 2.45, 4.1, 5.9))
    tau_panel(a, posterior); letter(a, 'a', y=1.2)
    interval_panel(b, posterior, 'misfit', 'On/Off misfit'); letter(b, 'b', y=1.2)
    error_panel(c, posterior, k, n, bin_ms); letter(c, 'c', y=1.2)
    interval_panel(d, posterior, 'll_gain', 'Log-likelihood gain\nof the errors'); letter(d, 'd', y=1.2)
    return fig
