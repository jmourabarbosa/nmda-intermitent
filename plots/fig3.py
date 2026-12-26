"""Figure 3: the longest Off period and errors, the NMDA time constant fitted to the monkeys' error rate, and the fit of
both models to the On/Off statistics for each time constant. The panels are shared with Supplementary Figure 6."""
import matplotlib.pyplot as plt
import numpy as np

from nmdaint.behaviour import wilson
from . import style
from .style import C_FIT, C_STP, GREY, INK, limits

DPI = 300
STATS = {'longest_off': 'Longest Off', 'n_off': '# Off states', 'end_off': 'Ends Off',
         'prev_error': 'Previous unrewarded'}
BIN_BOOT = 5                              # bootstrap: histogram bins (ms)
XLIM_BOOT = (75, 195)                     # x axis (ms); samples outside are not drawn
TAU_MAX = 1500                            # misfit panel: longest time constant drawn (ms)


def letter(ax, txt, x=-0.3, y=1.04):
    style.letter(ax, txt, x, y)


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def weights_panel(a, glmm, weights):
    """Weight of each statistic in the joint logistic mixed model of errors (behaviour.glmm), with the session weights."""
    g, sw = glmm.set_index('predictor'), weights
    order = g.beta.sort_values(ascending=False).index                         # largest weight on top
    jit = np.random.default_rng(0)
    for q, stat in enumerate(order):
        col = INK if g.loc[stat, 'p_lrt'] < 0.05 else GREY                       # black when significant
        r, s = g.loc[stat], sw[sw.predictor == stat]
        a.plot(s.beta, q + jit.uniform(-0.18, 0.18, len(s)), '.', ms=2.5, color=GREY, alpha=0.5, mew=0)
        a.plot([r.ci_lo, r.ci_hi], [q, q], color=col, lw=1.4, solid_capstyle='butt')
        a.plot(r.beta, q, 'o', ms=4, color=col)
        a.text(max(r.ci_hi, s.beta.max()) + 0.04, q, stars(r.p_lrt), ha='left', va='center_baseline', fontsize=7)
    a.axvline(0, color=GREY, ls=(0, (3, 2)), lw=0.6)
    limits(a, 'x', -0.7, 0.8, np.r_[sw.beta, g.ci_lo, g.ci_hi], [-0.5, 0, 0.5], ['−0.5', '0', '0.5'])
    a.set_yticks(range(len(order)), [STATS[s] for s in order]); a.set_ylim(len(order) - 0.5, -0.5)
    a.tick_params(axis='y', length=0)
    a.set_xlabel(r'$\beta$ weight')


def single_dip_panel(ax, single_dip):
    """Memory held against the length of one imposed silence, both models (no read-out)."""
    for (model, (L, n, held)), col in zip(single_dip.items(), (INK, C_STP)):
        lo, hi = wilson(held, n)
        ax.fill_between(L, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(L, held / n, '-', color=col, lw=1.2)
    ax.set_xlim(0, L.max()); ax.set_xticks([0, L.max() / 2, L.max()]); ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.5, 1], ['0', '', '1']); ax.yaxis.labelpad = 1
    ax.set_xlabel('Silence duration (ms)'); ax.set_ylabel('Fraction memory held')
    ax.set_title('Model prediction', fontsize=8, pad=4)
    xa = ax.get_yaxis_transform()                              # x in axes fraction, y in data
    for (model, _), col, x, y, ha in zip(single_dip.items(), (INK, C_STP), (0.45, 0.98), (0.45, 0.92), ('left', 'right')):
        ax.text(x, y, f'{model.upper()} model', color=col, fontsize=7, ha=ha, va='center' if ha == 'left' else 'top',
                transform=xa)


def error_panel(ax, fit):
    """Error rate per bin of the longest Off period: the monkeys and the best-fitting NMDA model (behaviour.fit_tau)."""
    n, cen = fit['n'], fit['bin_ms']
    pe = 1 - fit['k'] / n
    hi, lo = (1 - v for v in wilson(fit['k'], n))              # of the error rate
    ax.plot(cen, 1 - fit['p_correct_model'], color=C_FIT, lw=1.2)
    ax.errorbar(cen, pe, yerr=[pe - lo, hi - pe], fmt='o', ms=3, color=INK, elinewidth=0.6, capsize=0)
    xmax = cen[-1] + (cen[1] - cen[0]) / 2                     # the delay window (ms)
    ax.set_xlim(0, xmax); ax.set_xticks(np.linspace(0, xmax, 4))
    limits(ax, 'y', 0, 0.15, [lo, hi], [0, 0.05, 0.1, 0.15], ['0', '', '0.1', ''])
    ax.set_xlabel('Longest Off period (ms)'); ax.set_ylabel('Error rate', labelpad=1)
    ax.text(1 / 30, 0.17, 'Monkeys', fontsize=6.5, color=INK, transform=ax.transAxes)
    ax.text(1 / 30, 0.05, rf"NMDA, $\tau_N$ = {float(fit['tau']):.0f} ms", fontsize=6.5, color=C_FIT,
            transform=ax.transAxes)


def bootstrap_panel(ax, fit):
    """Best tau_N of each bootstrap sample over sessions."""
    lo95, med, hi95 = np.percentile(fit['boot'], (2.5, 50, 97.5))
    ax.hist(fit['boot'], bins=np.arange(XLIM_BOOT[0], XLIM_BOOT[1] + 1, BIN_BOOT), color=C_FIT, alpha=0.8, lw=0)
    ax.set_xlim(*XLIM_BOOT)
    for x in (lo95, hi95):
        ax.axvline(x, color=C_FIT, lw=0.6, ls=(0, (1, 1.5)))
    ax.axvline(med, color=INK, lw=0.6, ls=(0, (3, 2)))
    ax.set_xticks([lo95, med, hi95], [f"{x:.0f}" for x in (lo95, med, hi95)], rotation=45)   # rotated: 2 are close
    ax.set_xlabel(r'Best $\tau_N$ (ms)', labelpad=2); ax.set_title('Bootstrap samples', fontsize=8, pad=4)


def misfit_panel(ax, misfit, title='Fit to On/Off and errors'):
    """Misfit to the On/Off statistics of both models refitted at each time constant up to TAU_MAX, relative to that of
    the NMDA model with tau_N = 150 ms, +- s.e.m. (misfit: model, tau_ms, ratio, sem)."""
    ax.axhline(1, color=GREY, ls=(0, (3, 2)), lw=0.6, zorder=0)
    for model, col in (('stp', C_STP), ('nmda', INK)):
        m = misfit[(misfit.model == model) & (misfit.tau_ms <= TAU_MAX)]
        ax.fill_between(m.tau_ms, m.ratio - m['sem'], m.ratio + m['sem'], color=col, alpha=0.18, lw=0)
        ax.plot(m.tau_ms, m.ratio, '-o', ms=2.5, color=col, lw=1.2, clip_on=False)
    ax.set_yscale('log'); ax.set_ylim(0.9, 3.6); ax.set_yticks([1, 2, 3], ['1x', '2x', '3x'])
    ax.set_xlim(0, TAU_MAX); ax.set_xticks([150, 500, 1000, 1500]); ax.minorticks_off()
    ax.set_xlabel('Time constant (ms)'); ax.set_ylabel('Relative misfit', labelpad=1)
    ax.set_title(title, fontsize=8, pad=4)
    ax.text(0.22, 0.95, 'STP model', color=C_STP, fontsize=7, va='center', transform=ax.transAxes)
    ax.text(0.22, 0.84, 'NMDA model', color=INK, fontsize=7, va='center', transform=ax.transAxes)


def draw(glmm, weights, tau, misfit):
    """glmm, weights: behaviour.glmm with the longest Off period; tau: behaviour.fit_tau; misfit:
    results/ratemodel/misfit_tau.csv, fits to the On/Off statistics and the errors."""
    FW, FH, SIDE, BOT = 7.2, 1.95, 1.12, 0.48
    fig = plt.figure(figsize=(FW, FH))
    a, b, c, d = (fig.add_axes([x0 / FW, BOT / FH, SIDE / FW, SIDE / FH]) for x0 in (1.2, 2.8, 4.28, 5.92))
    weights_panel(a, glmm, weights); letter(a, 'a', x=-0.98)
    error_panel(b, tau); letter(b, 'b')
    bootstrap_panel(c, tau); letter(c, 'c')
    misfit_panel(d, misfit); letter(d, 'd')
    return fig
