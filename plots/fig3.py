"""Figure 3: single-dip test of the two models, Off states and errors, and the NMDA time constant fitted to the
monkeys' performance."""
import matplotlib.pyplot as plt
import numpy as np

from nmdaint.behaviour import wilson
from .style import C_FIT, C_STP, GREY, INK, limits

DPI = 300
STATS = {'frac_off': 'Total Off time', 'longest_off': 'Longest Off', 'n_off': '# Off states', 'end_off': 'Ends Off',
         'prev_error': 'Previous unrewarded'}


def letter(ax, txt, x=-0.3, y=1.04):
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=10, weight='bold', va='bottom')


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


XLIM_D, BIN_D = (115, 235), 5   # d: x axis and histogram bins (ms); samples outside are not drawn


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


def draw(single_dip, glmm, weights, tau):
    """single_dip: {model: (dip lengths, trials, memory held)}; glmm, weights: behaviour.glmm; tau:
    behaviour.fit_tau with 'bin_ms' and 'p_correct_model'."""
    plt.rcParams.update({'xtick.minor.size': 1.5})
    FW, FH, SIDE, BOT = 7.2, 1.95, 1.12, 0.48
    fig = plt.figure(figsize=(FW, FH))
    sx, a, bx, dx = (fig.add_axes([x0 / FW, BOT / FH, SIDE / FW, SIDE / FH]) for x0 in (0.55, 2.72, 4.37, 6.0))
    # a: single-dip test, both models (no read-out)
    for (model, (L, n, held)), col in zip(single_dip.items(), (INK, C_STP)):
        lo, hi = wilson(held, n)
        sx.fill_between(L, lo, hi, color=col, alpha=0.18, lw=0)
        sx.plot(L, held / n, '-', color=col, lw=1.2)
    sx.set_xlim(0, L.max()); sx.set_xticks([0, L.max() / 2, L.max()]); sx.set_ylim(0, 1.03)
    sx.set_yticks([0, 0.5, 1], ['0', '', '1']); sx.yaxis.labelpad = 1
    sx.set_xlabel('Silence duration (ms)'); sx.set_ylabel('Fraction memory held')
    sx.set_title('Model prediction', fontsize=8, pad=4)
    xa = sx.get_yaxis_transform()                              # x in axes fraction, y in data
    for (model, _), col, x, y, ha in zip(single_dip.items(), (INK, C_STP), (0.45, 0.98), (0.45, 0.92), ('left', 'right')):
        sx.text(x, y, f'{model.upper()} model', color=col, fontsize=7, ha=ha, va='center' if ha == 'left' else 'top',
                transform=xa)
    letter(sx, 'a')
    weights_panel(a, glmm, weights)                            # b
    letter(a, 'b', x=-0.88)
    # c: fraction correct against Off time, data and the best-fitting NMDA model
    t = tau
    k, n, cen = t['k'], t['n'], t['bin_ms']
    pk = k / n
    lo, hi = wilson(k, n)
    bx.plot(cen, t['p_correct_model'], color=C_FIT, lw=1.2)
    bx.errorbar(cen, pk, yerr=[pk - lo, hi - pk], fmt='o', ms=3, color=INK, elinewidth=0.6, capsize=0)
    xmax = cen[-1] + (cen[1] - cen[0]) / 2                     # the delay window (ms)
    bx.set_xlim(0, xmax); bx.set_xticks(np.linspace(0, xmax, 4))
    limits(bx, 'y', 0.85, 1, np.r_[lo, hi, t['p_correct_model']], [0.85, 0.9, 0.95, 1], ['', '0.9', '', '1'])
    bx.set_xlabel('Total Off time (ms)'); bx.set_title('Fraction correct', fontsize=8, pad=4)
    bx.text(1 / 30, 0.24, 'Monkeys', fontsize=6.5, color=INK, transform=bx.transAxes)
    bx.text(1 / 30, 0.08, rf"NMDA, $\tau_N$ = {float(t['tau']):.0f} ms", fontsize=6.5, color=C_FIT, transform=bx.transAxes)
    letter(bx, 'c')
    # d: bootstrap over sessions
    lo95, med, hi95 = np.percentile(t['boot'], (2.5, 50, 97.5))
    dx.hist(t['boot'], bins=np.arange(XLIM_D[0], XLIM_D[1] + 1, BIN_D), color=C_FIT, alpha=0.8, lw=0)
    dx.set_xlim(*XLIM_D)
    for x in (lo95, hi95):
        dx.axvline(x, color=C_FIT, lw=0.6, ls=(0, (1, 1.5)))
    dx.axvline(med, color=INK, lw=0.6, ls=(0, (3, 2)))
    dx.set_xticks([lo95, med, hi95], [f"{x:.0f}" for x in (lo95, med, hi95)], rotation=45)   # rotated: 2 are close
    dx.set_xlabel(r'Best $\tau_N$ (ms)', labelpad=2); dx.set_title('Bootstrap samples', fontsize=8, pad=4)
    letter(dx, 'd')
    return fig
