"""python sbi_plots.py [TAG]: NMDA and STP side by side, from the outputs of sbi_run.py in cache/sbi/. Writes
cache/sbi/tau[_TAG].png (time constant per session, monkey and pooled), ppc[_TAG].png (On/Off statistics) and errors[_TAG].png.
python sbi_plots.py group: the inference on the mean of the sessions (sbi_group.py), cache/sbi/group.png, and errors_group.png.
python sbi_plots.py more: errors predicted by the large reweighted batches (sbi_group.py more, errors), cache/sbi/errors_more.png."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sbi_model as S
from nmdaint import paths

tag = '_' + sys.argv[1] if len(sys.argv) > 1 else ''
PATH = lambda name, m, ext: paths.cache('sbi', f'{name}_{m}{tag}{ext}')
NAME = dict(nmda='NMDA', stp='STP')
COL = dict(A='#2a78d6', H='#1baf7a', J='#eb6834')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200, 'legend.frameon': False})


def models(name, ext):
    return [m for m in NAME if os.path.exists(PATH(name, m, ext))]


def tau():
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.5), height_ratios=(3, 1.2), squeeze=False)
    for j, m in enumerate(NAME):
        if m not in models('samples', '.npz'):
            ax[0, j].set_axis_off(), ax[1, j].set_axis_off()
            continue
        d, lim = np.load(PATH('samples', m, '.npz')), list(S.PRIOR[m].values())[0]
        lo, md, hi = np.exp(np.percentile(d['theta'][:, :, 0], (2.5, 50, 97.5), axis=1))
        for g in COL:
            i = np.flatnonzero(d['monkey'] == g)
            ax[0, j].errorbar(md[i], i, xerr=(md[i] - lo[i], hi[i] - md[i]), fmt='o', color=COL[g], ms=5, lw=1.3, label=f'monkey {g}')
        ax[0, j].set(title=f'{NAME[m]}: each session (median, 95%)', yticks=range(len(md)), yticklabels=d['session'], xscale='log', xlim=lim)
        ax[0, j].invert_yaxis()
        e = np.linspace(*np.log(lim), 41)
        for g, c in {**COL, 'all': '#333333'}.items():
            p = np.load(paths.cache('sbi', f'pooled_{g}_{m}{tag}.npy'))
            ax[1, j].plot(np.exp((e[1:] + e[:-1]) / 2), p / p.max(), color=c, lw=2, label=g)
        ax[1, j].set(title='one time constant shared by the sessions', xscale='log', xlim=lim, ylabel='posterior (max = 1)',
                     xlabel=('NMDA' if m == 'nmda' else 'facilitation') + ' time constant (ms)')
        for a in ax[:, j]:
            t = [t for t in (100, 200, 400, 800, 1500, 3000) if lim[0] <= t <= lim[1]]
            a.set_xticks(t, t), a.minorticks_off()
    ax[1, 0].legend(fontsize=8)
    fig.tight_layout(), fig.savefig(paths.cache('sbi', f'tau{tag}.png'))


def ppc():
    ms, lab = models('ppc', '.npz'), ('Off states per trial', 'mean Off length (ms)', 'fraction Off', 'On states per trial', 'mean On length (ms)', 'fraction On')
    fig, ax = plt.subplots(len(ms), 8, figsize=(18, 2.7 * len(ms)), squeeze=False)
    x = 20 * S.EDGES
    for r, m in zip(ax, ms):
        d = np.load(PATH('ppc', m, '.npz'))
        sim, xo, monkey = d['sim'], d['data'], S.observed()[2]
        for k in range(6):
            lo, md, hi = np.nanpercentile(sim[:, :, k], (2.5, 50, 97.5), axis=1)
            for g, c in COL.items():
                i = monkey == g
                r[k].errorbar(xo[i, k], md[i], yerr=(md[i] - lo[i], hi[i] - md[i]), fmt='o', ms=4, lw=1, color=c, label=f'monkey {g}')
            l = min(xo[:, k].min(), lo.min()), max(xo[:, k].max(), hi.max())
            r[k].plot(l, l, color='#999999', lw=1), r[k].set(title=lab[k], xlabel='data')
        r[0].set_ylabel(f'{NAME[m]} (median, 95%)')
        for k, st in enumerate(('On', 'Off')):
            i = slice(6 + 11 * k, 17 + 11 * k)
            q = np.nanmean(sim[:, :, i], 0)                            # posterior sample j of every session: mean over sessions
            r[6 + k].fill_between(x, *np.nanpercentile(q, (2.5, 97.5), axis=0), color='#2a78d6', alpha=.35, lw=0, label='model, 95%')
            r[6 + k].plot(x, xo[:, i].mean(0), 'o-', color='#333333', ms=3, lw=1, label='data')
            r[6 + k].set(title=f'{st} lengths', xlabel='length from (ms)', ylabel='sqrt(fraction)', xscale='log')
            r[6 + k].set_xticks((40, 100, 200, 600), (40, 100, 200, 600)), r[6 + k].minorticks_off()
    ax[0, 0].legend(fontsize=7), ax[0, 6].legend(fontsize=7)
    fig.tight_layout(), fig.savefig(paths.cache('sbi', f'ppc{tag}.png'))


def errors():
    ms = models('errors', '.csv')
    fig, ax = plt.subplots(1, len(ms), figsize=(4.4 * len(ms), 3.8), squeeze=False, sharey=True)
    for a, m in zip(ax[0], ms):
        d = pd.read_csv(PATH('errors', m, '.csv'))
        k = (d.error * d.trials).round()
        lo, hi = S.B.wilson(k, d.trials)
        a.fill_between(S.B.BIN_MS, d.lo, d.hi, color='#2a78d6', alpha=.3, lw=0, label='predicted, 95%')
        a.plot(S.B.BIN_MS, d.predicted, color='#2a78d6', lw=2)
        a.plot(S.B.BIN_MS, d.flat, color='#999999', lw=1, ls='--', label='flat within each session')
        a.errorbar(S.B.BIN_MS, d.error, yerr=(d.error - lo, hi - d.error), fmt='o', color='#333333', ms=4, lw=1, label='monkeys, 95%')
        a.set(title=NAME[m], xlabel='longest Off period (ms)', ylim=(0, 0.19))
    ax[0, 0].set_ylabel('error rate'), ax[0, 0].legend(fontsize=8)
    fig.tight_layout(), fig.savefig(paths.cache('sbi', f'errors{tag}.png'))


def group():
    import sbi_group as G
    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    x, se = 20 * S.EDGES, np.sqrt(np.diag(G.COV))
    for r, m, c, name in zip(ax, NAME, ('#2a78d6', '#eb6834'), ('NMDA', 'facilitation')):
        d, lim = np.load(paths.cache('sbi', f'groupfinal_{m}.npz')), list(S.PRIOR[m].values())[0]
        tau = d['samples'][:, 0]
        lo, md, hi = np.exp(np.percentile(tau, (2.5, 50, 97.5)))
        r[0].hist(np.exp(tau), np.exp(np.linspace(*np.log(lim), 36)), color=c, alpha=.6, density=False, weights=np.full(len(tau), 1 / len(tau)))
        r[0].axvline(md, color='#333333', lw=1.5), r[0].axvspan(lo, hi, color='#999999', alpha=.2, lw=0)
        r[0].set(title=f'{NAME[m]}: posterior, {md:.0f} ms ({lo:.0f}-{hi:.0f})', ylabel='fraction of samples')
        p = d['profile']
        r[1].plot(np.exp(d['direct'][:, 0]), G.misfit(d['directx']), 'o', color='#999999', ms=4, label='existing fits (I_0 fixed)')
        r[1].errorbar(d['taus'], p.mean(0), p.std(0, ddof=1) / 2 ** .5, fmt='o-', color=c, ms=5, label='best fit found here')
        r[1].set(title='best On/Off misfit at each time constant', ylabel='misfit (low: good)', ylim=(0, 6)), r[1].legend(fontsize=8)
        for a in r[:2]:
            t = [t for t in (20, 50, 100, 200, 400, 800, 1500, 3000) if lim[0] <= t <= lim[1]]
            a.set(xscale='log', xlim=(lim[0] * .93, lim[1] * 1.07), xlabel=f'{name} time constant (ms)'), a.set_xticks(t, t), a.minorticks_off()
        ok = np.isfinite(d['x']).all(1)
        q, b = d['x'][ok], d['bestx'].mean(0)[np.nanargmin(p.mean(0))]
        for k, st in enumerate(('On', 'Off')):
            i = slice(6 + 11 * k, 17 + 11 * k)
            r[2 + k].fill_between(x, *np.percentile(q[:, i], (2.5, 97.5), axis=0), color=c, alpha=.25, lw=0, label='posterior samples, 95%')
            r[2 + k].plot(x, b[i], color=c, lw=2, label=f'best fit ({d["taus"][np.nanargmin(p.mean(0))]:.0f} ms)')
            r[2 + k].errorbar(x, G.obs[i], 1.96 * se[i], fmt='o', color='#333333', ms=4, lw=1, label='data, 95%')
            r[2 + k].set(title=f'{st} lengths', xlabel='length from (ms)', ylabel='sqrt(fraction)', xscale='log', ylim=(0, None))
            r[2 + k].set_xticks((40, 100, 200, 600), (40, 100, 200, 600)), r[2 + k].minorticks_off()
        r[2].legend(fontsize=8)
    fig.tight_layout(), fig.savefig(paths.cache('sbi', 'group.png'))


def more():
    """errors from sbi_group.py errors; sessions whose decoding strength the read-out of a model cannot reach are left out for all models"""
    label = NAME | dict(stpd='STP + depression')
    files = {m: [f for f in (paths.cache('sbi', f'groupheld{t}_{m}.npz') for t in ('wide', '')) if os.path.exists(f)] for m in label}
    D = {m: np.load(f[0]) for m, f in files.items() if f}
    xo, names, _ = S.observed()
    t = S.B.select(pd.read_csv(paths.results('recordings', 'per_trial.csv'), dtype={'session': str}))
    b = S.B.bins(t.longest_off.values)
    N = np.array([np.bincount(b[t.session == s], minlength=S.B.NB) for s in names])
    K = np.array([np.bincount(b[t.session == s], weights=t.correct[t.session == s], minlength=S.B.NB) for s in names])
    use = np.all([np.isfinite(d['H']).all(2).mean(0) > .5 for d in D.values()], 0)
    N, K, p0 = N[use], K[use], np.linspace(.6, 1, 401)[:, None]
    n, y = N.sum(0), 100 * (1 - K.sum(0) / N.sum(0))
    lo, hi = [100 * q for q in S.B.wilson(np.round(y * n / 100), n)]
    R2 = lambda e: 1 - (n * (y - e) ** 2).sum(-1) / (n * (y - np.average(y, weights=n)) ** 2).sum()
    print('sessions left out', *names[~use])
    fig, ax = plt.subplots(1, len(D) + 1, figsize=(4.3 * (len(D) + 1), 4))
    for a, (m, d), c in zip(ax, D.items(), ('#2a78d6', '#eb6834', '#1baf7a')):
        ok = np.isfinite(d['H'][:, use]).all((1, 2))
        w = d['count'][ok] / d['count'][ok].sum()
        e = []
        for H in d['H'][ok][:, use]:                                   # baseline accuracy: the only thing set by the errors
            p = [np.clip(p0 * (h + (1 - h) / 8), 1e-9, 1 - 1e-9) for h in H]
            p = np.array([q[(k * np.log(q) + (l - k) * np.log(1 - q)).sum(1).argmax()] for q, k, l in zip(p, K, N)])
            e.append(100 * (1 - (p * N).sum(0) / n))
        e = np.array(e)
        i = np.random.default_rng(0).choice(len(e), 20000, p=w)
        mean, r = w @ e, R2(e)
        q = np.percentile(r[i], (50, 2.5, 97.5))
        L, U = np.percentile(e[i], (2.5, 97.5), axis=0)
        tau = np.exp(d['theta'][ok, 0])
        rise = np.average(e[:, 5:], axis=1, weights=n[5:]) - np.average(e[:, :2], axis=1, weights=n[:2])
        print(m, f'{len(e)} sets, effective {1 / (w ** 2).sum():.0f}, left out {(~ok).sum()} | R2 of the mean {R2(mean):.2f}, samples {q.round(2)}, above 0 {w[r > 0].sum():.2f}, above 0.5 {w[r > .5].sum():.2f} | bins outside the band {((y < L) | (y > U)).sum()}')
        print('   rise (450 ms and more, minus below 180 ms), points:', np.percentile(rise[i], (50, 2.5, 97.5)).round(1), 'observed', (np.average(y[5:], weights=n[5:]) - np.average(y[:2], weights=n[:2])).round(1), '| share with a rise above 1 point', w[rise > 1].sum().round(2))
        a.fill_between(S.B.BIN_MS, L, U, color=c, alpha=.25, lw=0, label='predicted, 95%')
        a.plot(S.B.BIN_MS, mean, color=c, lw=2, label='predicted, mean')
        a.axhline(np.average(y, weights=n), color='#999999', ls='--', lw=1, label='overall mean (R² = 0)')
        a.errorbar(S.B.BIN_MS, y, yerr=(y - lo, hi - y), fmt='o', color='#333333', ms=4, lw=1, label='monkeys, 95%')
        a.set(title=f'{label[m]}: R² = {R2(mean):.2f}'.replace('-', '−'), xlabel='longest Off period (ms)', ylabel='error rate (%)', ylim=(0, 21))
        a.legend(fontsize=7.5, loc='upper left')
        ax[-1].scatter(tau, np.maximum(r, -1.5), s=4 + 400 * w, color=c, alpha=.5, lw=0, label=label[m])
    ax[-1].axhline(0, color='#999999', ls='--', lw=1)
    ax[-1].set(title='Each posterior sample (size: weight)', xlabel='time constant (ms)', ylabel='R² of the error rate (−1.5: or lower)', xscale='log', ylim=(-1.6, 1.05), xlim=(80, 3200))
    ax[-1].set_xticks((100, 200, 500, 1000, 3000), (100, 200, 500, 1000, 3000)), ax[-1].minorticks_off()
    ax[-1].legend(fontsize=8, loc='upper right')
    fig.tight_layout(), fig.savefig(paths.cache('sbi', 'errors_more.png'))


if __name__ == '__main__':
    if tag == '_more': more()
    elif tag == '_group': group()
    elif models('samples', '.npz'): tau()
    if models('ppc', '.npz'): ppc()
    if models('errors', '.csv'): errors()
