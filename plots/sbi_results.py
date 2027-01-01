"""Plots of figure_notebooks/sbi_results.ipynb: the fits of the rate models to the recordings and the recovery of known time constants. Each function draws
one figure. Bands and bars are percentiles over posterior samples; colours and names of the models as in figSBI.py."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nmdaint import sbi_model
from .figSBI import MODELS
from .style import GREY, INK, LIGHT, letter

LABEL = dict(tau_N='$τ_N$', tau_f='$τ_f$', tau_d='$τ_d$', U='U', w_s='$w_s$', I_0='$I_0$', sigma='noise σ', dip_mean='dip duration', dip_rate='dip rate',
             dip_shape='dip shape', dip_depth='dip depth')
TAUS = [(m, k) for m in MODELS for k in sbi_model.PRIOR[m] if k.startswith('tau')]          # NMDA tau_N, STP tau_f, STP+D tau_f and tau_d
TICKS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
Q = (2.5, 16, 50, 84, 97.5)


def title(ax, text, i):
    ax.set_title(text, loc='left')
    letter(ax, 'abcdefghijk'[i], x=-0.2, y=1.04)


def plain(ax, axis):
    """Log axis with plain numbers"""
    (ax.set_xscale if axis == 'x' else ax.set_yscale)('log')
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(TICKS, map(str, TICKS))
    ax.minorticks_off()


def scale(ax, axis, parameter, subs=(1, 2, 5)):
    """Linear, or logarithmic with plain numbers for the LOG parameters"""
    if parameter in sbi_model.LOG:
        (ax.set_xscale if axis == 'x' else ax.set_yscale)('log')
        a = ax.xaxis if axis == 'x' else ax.yaxis
        a.set_major_locator(plt.LogLocator(subs=subs)); a.set_major_formatter('{x:g}'); a.set_minor_formatter(plt.NullFormatter())


def second_half(chain):
    return chain[chain.step >= chain.groupby('run').step.transform('max') / 2]


def name(model, parameter):
    return f'{MODELS[model][0]}: {LABEL[parameter]}'


# ---- fits to the recordings

def convergence(chain, conv, n_bins=40):
    """Time constants and log-likelihood over the steps (median and 16-84% of the walkers, both runs; grey: discarded), and the test of convergence"""
    fig, ax = plt.subplots(2, 4, figsize=(10, 4.6), layout='constrained')
    for i, (a, (m, k)) in enumerate(zip(ax.flat, TAUS + [(m, 'log_prob') for m in MODELS])):
        for run, c in chain[m].groupby('run'):
            b = pd.cut(c.step, n_bins)
            q = c.groupby(b, observed=True)[k].quantile([0.16, 0.5, 0.84]).unstack()
            x, col = [v.mid for v in q.index], MODELS[m][1]
            a.fill_between(x, q[0.16], q[0.84], color=col, alpha=0.15, lw=0)
            a.plot(x, q[0.5], color=col, lw=1.2, ls=('-', ':')[run], label=f'run {run + 1}')
            a.axvline(c.step.max() / 2, color=GREY, lw=0.6, ls=('-', ':')[run])
        a.set_xlabel('step'); a.xaxis.set_major_locator(plt.MaxNLocator(3))
        if k == 'log_prob':
            a.set_ylim(chain[m].log_prob.quantile(0.02), None); a.set_ylabel('log-likelihood'); title(a, MODELS[m][0], i)
        else:
            plain(a, 'y'); a.set_ylim(*sbi_model.PRIOR[m][k]); a.set_ylabel('ms'); title(a, name(m, k), i)
    ax[0, 0].legend()
    a = ax[1, 3]
    for (m, run), c in conv[conv.fits == 'data'].groupby(['model', 'number']):
        a.plot(c.steps, c.length, color=MODELS[m][1], ls=('-', ':')[run], marker='o', ms=2)
    a.axhline(50, color=GREY, lw=0.6, ls='--'); a.set_xscale('log'); a.set_ylim(0, None)
    a.set_xlabel('steps'); a.set_ylabel('steps / autocorrelation time'); title(a, 'Test: at least 50', 7)
    return fig


def time_constants(chain):
    """Posterior of each time constant: both runs (filled), each run (lines), median and 95% interval"""
    fig, ax = plt.subplots(4, 1, figsize=(5, 5.2), sharex=True, layout='constrained')
    for a, (m, k) in zip(ax, TAUS):
        c, (lo, hi), col = second_half(chain[m]), sbi_model.PRIOR[m][k], MODELS[m][1]
        bins = np.geomspace(lo, hi, 1 + int(20 * np.log10(hi / lo)))
        fractions = lambda v: np.histogram(v, bins)[0] / len(v)
        a.stairs(fractions(c[k]), bins, fill=True, color=col, alpha=0.2)
        for run, r in c.groupby('run'):
            a.stairs(fractions(r[k]), bins, color=col, ls=('-', ':')[run], lw=1)
        q = np.percentile(c[k], (2.5, 50, 97.5))
        a.axvline(q[1], color=col, lw=1.4)
        a.plot(q[[0, 2]], [0, 0], color=col, lw=4, solid_capstyle='butt', clip_on=False)
        for out in ((1, lo), (hi, 1e4)):
            a.axvspan(*out, color=LIGHT, alpha=0.4, lw=0)
        a.set_title(f'{name(m, k)} = {q[1]:.0f} ms ({q[0]:.0f}-{q[2]:.0f})', loc='left'); a.set_yticks([]); a.spines.left.set_visible(False)
    plain(ax[-1], 'x'); ax[-1].set_xlim(1.8, 3500); ax[-1].set_xlabel('Time constant (ms); grey: outside the prior')
    return fig


def parameters(chain):
    """Posterior of every parameter and model; the axes span the widest prior"""
    names = list(dict.fromkeys(k for m in MODELS for k in sbi_model.PRIOR[m]))
    fig, ax = plt.subplots(2, 6, figsize=(10, 3.6), layout='constrained')
    for a, k in zip(ax.flat, names):
        prior = np.array([sbi_model.PRIOR[m][k] for m in MODELS if k in sbi_model.PRIOR[m]])
        bins = (np.geomspace if k in sbi_model.LOG else np.linspace)(prior.min(), prior.max(), 41)
        for m in MODELS:
            if k in sbi_model.PRIOR[m]:
                v = second_half(chain[m])[k]
                a.stairs(np.histogram(v, bins)[0] / len(v), bins, color=MODELS[m][1], lw=1, label=MODELS[m][0])
        scale(a, 'x', k, (1, 3)); a.set_yticks([]); a.set_xlabel(LABEL[k] + (' (ms)' if k[:3] in ('tau', 'dip') and k in sbi_model.LOG else ''))
    ax.flat[-1].axis('off'); ax.flat[-1].legend(*ax[0, 1].get_legend_handles_labels(), loc='center')
    return fig


def widths(chain):
    """Width of each posterior (16-84%) over that of the prior, in the space of the inference; bar: the two runs"""
    def width(m, c):
        return np.ptp(np.percentile(sbi_model.points(m, c), (16, 84), axis=0), axis=0) / (0.68 * np.ptp(sbi_model.limits(m), axis=0))
    w = {m: pd.DataFrame([width(m, c)] + [width(m, r) for _, r in c.groupby('run')], columns=list(sbi_model.PRIOR[m])) for m in MODELS for c in [second_half(chain[m])]}
    order = pd.concat(w).xs(0, level=1).mean().sort_values(ascending=False).index
    fig, a = plt.subplots(figsize=(4.2, 3.6), layout='constrained')
    for i, m in enumerate(MODELS):
        y = np.array([order.get_loc(k) for k in w[m]]) + 0.2 * (1 - i)
        a.hlines(y, w[m].loc[1], w[m].loc[2], color=MODELS[m][1], alpha=0.5, lw=1.5); a.plot(w[m].loc[0], y, 'o', ms=4, color=MODELS[m][1], label=MODELS[m][0])
    a.axvline(1, color=GREY, lw=0.6, ls='--'); a.set_xlim(0, None); a.set_yticks(range(len(order)), [LABEL[k] for k in order])
    a.set_xlabel('Width of the posterior / width of the prior'); a.legend()
    return fig


# ---- predicted errors

def monkeys(ax, y, band, bin_ms):
    ax.errorbar(bin_ms, 100 * y, 100 * np.maximum([y - band[0], band[1] - y], 0), fmt='o', ms=3.5, color=GREY, elinewidth=0.8, label='Monkeys')
    ax.set_xlabel('Longest Off period (ms)'); ax.set_ylabel('Error rate (%)')


def strip(ax, values, fmt='.2f', limits=(-np.inf, np.inf), seed=0):
    """One dot per posterior sample; median, 16-84% and 95%. Dots beyond the limits are drawn at them"""
    rng = np.random.default_rng(seed)
    for i, (m, v) in enumerate(values.items()):
        q, col = np.percentile(v, Q), MODELS[m][1]
        ax.scatter(i - 0.2 + rng.uniform(-0.13, 0.13, len(v)), np.clip(v, *limits), s=3, color=col, alpha=0.25, lw=0)
        ax.plot([i + 0.05] * 2, np.clip(q[[0, 4]], *limits), color=col, lw=1); ax.plot([i + 0.05] * 2, np.clip(q[[1, 3]], *limits), color=col, lw=4, alpha=0.5, solid_capstyle='butt')
        ax.plot(i + 0.05, q[2], 'o', ms=5, color=col, mec='w', mew=0.8); ax.text(i + 0.14, q[2], format(q[2], fmt).replace('-', '−'), va='center', fontsize=7)
    ax.set_xticks(range(len(values)), [MODELS[m][0] for m in values]); ax.set_xlim(-0.45, len(values) - 0.45)


def errors(P, scores, posterior, k, n, band, bin_ms, best):
    """a-c: predicted error rates of each model (95% and median of the samples; dashed: average prediction); d-f: R2, log-likelihood gain, On/Off misfit"""
    fig, ax = plt.subplots(2, 3, figsize=(8, 5), layout='constrained')
    for i, (a, m) in enumerate(zip(ax[0], MODELS)):
        q, col = 100 * np.percentile(P[m], (2.5, 50, 97.5), axis=0), MODELS[m][1]
        a.fill_between(bin_ms, q[0], q[2], color=col, alpha=0.18, lw=0); a.plot(bin_ms, q[1], color=col, lw=1.3, label='median'); a.plot(bin_ms, 100 * P[m].mean(0), color=col, ls='--', label='average')
        monkeys(a, 1 - k / n, band, bin_ms); a.set_ylim(0, 30); title(a, MODELS[m][0], i); a.legend(loc='upper left')
    strip(ax[1, 0], {m: scores[m].r2 for m in MODELS}, limits=(-1.5, 1)); ax[1, 0].axhline(0, color=GREY, lw=0.6); title(ax[1, 0], '$R^2$ of the errors (below −1.5 at −1.5)', 3)
    strip(ax[1, 1], {m: posterior[m].ll_gain for m in MODELS}, '.1f', (-30, 30)); ax[1, 1].axhline(best, color=GREY, lw=0.6, ls='--'); ax[1, 1].axhline(0, color=GREY, lw=0.6)
    title(ax[1, 1], 'Log-likelihood gain (dashed: best)', 4)
    strip(ax[1, 2], {m: posterior[m].misfit for m in MODELS}); title(ax[1, 2], 'On/Off misfit (fitted)', 5)
    return fig


def error_band(P, k, n, band, bin_ms, models=('nmda', 'stpd')):
    """Predicted error rates, median and 16-84% of the samples; monkeys: 16-84%, sessions resampled"""
    fig, a = plt.subplots(figsize=(3.4, 2.5), layout='constrained')
    for m in models:
        q, col = 100 * np.percentile(P[m], (16, 50, 84), axis=0), MODELS[m][1]
        a.fill_between(bin_ms, q[0], q[2], color=col, alpha=0.2, lw=0); a.plot(bin_ms, q[1], color=col, lw=1.5, label=MODELS[m][0])
    monkeys(a, 1 - k / n, band, bin_ms); a.set_ylim(0, 20); a.legend(loc='upper left')
    return fig


def score_distributions(scores):
    """R2: distribution and share of samples above each value; correlation, slope and the ratio of the increases with the Off period"""
    fig, ax = plt.subplots(1, 5, figsize=(13, 2.7), layout='constrained')
    bins = np.linspace(-1.5, 1, 26)
    for m in MODELS:
        r, col = np.maximum(scores[m].r2, bins[0]), MODELS[m][1]
        ax[0].stairs(100 * np.histogram(r, bins)[0] / len(r), bins, color=col, lw=1.2, label=MODELS[m][0]); ax[1].plot(bins, [100 * (r > b).mean() for b in bins], color=col, lw=1.2)
    for a in ax[:2]:
        a.axvline(0, color=GREY, lw=0.6); a.set_xlabel('$R^2$ of the predicted errors')
    ax[0].set_ylabel('% of samples'); ax[0].legend(loc='upper left'); ax[1].set_ylabel('% of samples above')
    title(ax[0], 'Distribution (first bin: all below)', 0); title(ax[1], 'Share that predicts at least this well', 1)
    for i, (a, s, t) in enumerate(zip(ax[2:], ('correlation', 'slope', 'off_ratio'), ('Correlation with the monkeys', 'Slope of predicted on observed', 'Increase with Off period / monkeys\''))):
        strip(a, {m: scores[m][s] for m in MODELS}, limits=(-np.inf, 1 if s == 'correlation' else 4)); a.axhline(0, color=GREY, lw=0.6); title(a, t, i + 2)
        if s != 'correlation':
            a.axhline(1, color=GREY, lw=0.6, ls='--')
    return fig


def fit_against_errors(scores, posterior):
    """R2 of the errors against the On/Off misfit, one dot per sample (below -1.5 at -1.5); black: medians in fifths of the misfit"""
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.6), sharex=True, sharey=True, layout='constrained')
    for i, (a, m) in enumerate(zip(ax, MODELS)):
        x, r = posterior[m].misfit, scores[m].r2
        a.scatter(x, np.maximum(r, -1.5), s=5, color=MODELS[m][1], alpha=0.35, lw=0)
        g = pd.qcut(x, 5)
        a.plot(x.groupby(g, observed=True).median(), r.groupby(g, observed=True).median(), 'o-', ms=4, color=INK, mec='w', mew=0.8)
        a.axhline(0, color=GREY, lw=0.6); a.set_xlabel('On/Off misfit'); title(a, f'{MODELS[m][0]}: Spearman {x.corr(r, "spearman"):.2f}'.replace('-', '−'), i)
    ax[0].set_ylabel('$R^2$ of the errors')
    return fig


def importance(table, explained, scores, posterior):
    """Top: importance of each parameter for the increase of the errors (red: more with a higher value, blue: fewer; grey: |rank correlation| < 0.1).
    Bottom: the two most important parameters; colour: increase of the errors"""
    fig, ax = plt.subplots(2, 3, figsize=(8.5, 5), layout='constrained')
    for i, m in enumerate(MODELS):
        t, a = table[m].sort_values('importance'), ax[0, i]
        a.barh([LABEL[k] for k in t.index], t.importance.clip(0), color=np.select([t.correlation > 0.1, t.correlation < -0.1], ['#d7301f', '#2b83ba'], LIGHT))
        a.set_xlabel('Loss of $R^2$ when shuffled'); title(a, f'{MODELS[m][0]}: all explain {100 * explained[m]:.0f}%', i)
        (y, x), a, rise = t.index[-2:], ax[1, i], 100 * scores[m].rise
        o = np.argsort(rise)
        s = a.scatter(posterior[m][x].iloc[o], posterior[m][y].iloc[o], c=rise.iloc[o], cmap='viridis', vmin=0, vmax=4, s=7, lw=0)
        scale(a, 'x', x); scale(a, 'y', y); a.set_xlabel(LABEL[x]); a.set_ylabel(LABEL[y])
        letter(a, 'def'[i], x=-0.2, y=1.04)
    fig.colorbar(s, ax=ax[1], label='Errors, long − short Off (points)', extend='both')
    return fig


def noise(ahead, scores, posterior):
    """Trials with the cued population ahead after 1,500 ms without dips, against the input noise. a: samples, b: median and 16-84%; dotted: median
    fitted noise; c: mean of the samples that predict the errors (R2 > 0) or not"""
    fig, ax = plt.subplots(1, 3, figsize=(8.5, 2.7), sharey=True, layout='constrained')
    for m, y in ahead.groupby(level=0):
        x, y, col, r = y.columns.astype(float), 100 * y.values, MODELS[m][1], scores[m].r2.values
        ax[0].plot(x, y.T, color=col, lw=0.3, alpha=0.08)
        lo, med, hi = np.percentile(y, (16, 50, 84), axis=0)
        ax[1].fill_between(x, lo, hi, color=col, alpha=0.2, lw=0); ax[1].plot(x, med, color=col, lw=1.3, label=MODELS[m][0]); ax[1].axvline(posterior[m].sigma.median(), color=col, lw=0.8, ls=':')
        ax[2].plot(x, y[r > 0].mean(0), color=col, lw=1.3, label=f'{MODELS[m][0]}, $R^2$ > 0 ({(r > 0).sum()})'); ax[2].plot(x, y[r <= 0].mean(0), color=col, lw=1.3, ls='--', label=f'$R^2$ ≤ 0 ({(r <= 0).sum()})')
    for i, a in enumerate(ax):
        a.axhline(50, color=GREY, lw=0.6, ls=':'); a.set_ylim(0, 103); a.set_xlabel('Input noise σ'); title(a, ('Parameter sets', 'Median, 16-84%', 'By prediction of the errors')[i], i)
    ax[0].set_ylabel('Cued population ahead\n(% of trials)'); ax[1].legend(loc='lower left'); ax[2].legend(loc='lower left', fontsize=6.5)
    return fig


# ---- recovery

def recovered(ax, m, k, r, held=None):
    """True and recovered time constant (r: rows of recovery.csv, with the column converged); triangle: the true parameters hold the memory in fewer than the 98% that the fit asks for"""
    (lo, hi), col = sbi_model.PRIOR[m][k], MODELS[m][1]
    for out in ((1, lo), (hi, 1e4)):
        ax.axhspan(*out, color=LIGHT, alpha=0.4, lw=0)
    ax.plot([1, 1e4], [1, 1e4], color=GREY, lw=0.7, ls='--')
    ax.vlines(r.true, r['q2.5'], r['q97.5'], color=col, lw=0.7, alpha=0.7); ax.vlines(r.true, r.q16, r.q84, color=col, lw=3, alpha=0.4)
    for ok, face in ((True, col), (False, 'w')):
        s = r[r.converged == ok]
        ax.plot(s.true, s.q50, 'o', ms=4.5, mfc=face, mec='w' if ok else col, mew=0.7 if ok else 1.1)
    if held is not None:
        s = r[r.number.map(held) < 0.98]
        ax.plot(s.true, s['q97.5'] * 1.15, 'v', ms=3.5, color=INK, clip_on=False)
    plain(ax, 'x'); plain(ax, 'y'); ax.set_xlim(r.true.min() / 1.35, r.true.max() * 1.35); ax.set_ylim(lo / 1.2, hi * 1.2); ax.set_xlabel('True (ms)')


def summary(r):
    """Of recovered against true time constants: rank correlation, slope in logarithms, typical error factor, bias, and truths inside the intervals"""
    x, y = np.log(r.true), np.log(r.q50)
    inside = lambda a, b: int(((r[a] <= r.true) & (r.true <= r[b])).sum())
    return dict(fits=len(r), converged=int(r.converged.sum()), rank_correlation=x.corr(y, 'spearman'), slope=np.polyfit(x, y, 1)[0], error_factor=np.exp((y - x).abs().median()),
                bias_factor=np.exp((y - x).median()), in_95=inside('q2.5', 'q97.5'), in_68=inside('q16', 'q84'))


def recovery(rows, held=None):
    """rows: {title: recovery table}, one row of panels each"""
    fig, ax = plt.subplots(len(rows), 4, figsize=(9.5, 2.5 * len(rows) + 0.1), layout='constrained', squeeze=False)
    for i, (row, (t, d)) in enumerate(zip(ax, rows.items())):
        for j, (a, (m, k)) in enumerate(zip(row, TAUS)):
            r = d[(d.model == m) & (d.parameter == k)]
            recovered(a, m, k, r, held[m] if held else None); s = summary(r)
            title(a, f'{name(m, k)}\nrank corr. {s["rank_correlation"]:.2f}, slope {s["slope"]:.2f}', 4 * i + j)
        row[0].set_ylabel(f'{t}\nRecovered (ms)')
    return fig


def two_runs(d):
    """Medians and 16-84% of two independent runs on the same data (d: rows of full and run2); open: not both converged"""
    fig, ax = plt.subplots(1, 4, figsize=(9.5, 2.5), layout='constrained')
    for i, (a, (m, k)) in enumerate(zip(ax, TAUS)):
        r, s = (d[(d.model == m) & (d.parameter == k) & (d.fits == f)].set_index('number') for f in ('full', 'run2'))
        col, ok = MODELS[m][1], r.converged & s.converged
        a.plot([1, 1e4], [1, 1e4], color=GREY, lw=0.7, ls='--'); a.hlines(s.q50, r.q16, r.q84, color=col, lw=0.7, alpha=0.5); a.vlines(r.q50, s.q16, s.q84, color=col, lw=0.7, alpha=0.5)
        a.plot(r.q50[ok], s.q50[ok], 'o', ms=4.5, color=col, mec='w', mew=0.7); a.plot(r.q50[~ok], s.q50[~ok], 'o', ms=4.5, mfc='w', mec=col)
        plain(a, 'x'); plain(a, 'y'); lim = np.array(sbi_model.PRIOR[m][k]) * (0.9, 1.1); a.set_xlim(*lim); a.set_ylim(*lim); a.set_xlabel('Run 1 (ms)'); title(a, name(m, k), i)
    ax[0].set_ylabel('Run 2 (ms)')
    return fig


def protocol(table):
    """Share of log tau explained by each set of measurements (cross-validated)"""
    fig, ax = plt.subplots(1, 4, figsize=(9.5, 2.2), sharey=True, layout='constrained')
    for i, (a, (m, k)) in enumerate(zip(ax, TAUS)):
        t = table[(table.model == m) & (table.parameter == k)][::-1]
        a.barh(t.measurements, t.r2.clip(0), color=MODELS[m][1], alpha=0.6)
        for y, v in enumerate(t.r2):
            a.text(max(v, 0) + 0.02, y, f'{v:.2f}', va='center', fontsize=7)
        a.set_xlim(0, 1.1); a.set_xlabel('$R^2$ of log τ'); title(a, name(m, k), i)
    return fig
