"""Off states and errors in the recordings.

Per trial (all-units decoder; onoff.trial_stats): fraction of the delay Off, longest Off period, number of Off periods
and whether the delay ends Off; and whether the previous trial was not rewarded. Errors are wrong-target responses; trials that ended
otherwise (fixation or target breaks, stopped by the experimenter) are left out (select).

glmm: a logistic mixed model of errors on these four statistics together, all selected trials,
    error ~ z(longest_off) + z(n_off) + z(end_off) + z(prev_error) + cue + monkey + (1 + z(each statistic) || session),
with the statistics z-scored within each session (so only within-session variation is used), cue location and
monkey as fixed effects and uncorrelated random intercepts and slopes per session, fitted by maximum likelihood
with the Laplace approximation (lme4::glmer, called from R through rpy2). The weight beta of a statistic is its effect
on the log-odds of an error per within-session SD, the others held fixed. Tests: likelihood ratio (drop1: dropping
the weight, keeping its random slope) and Wald; 95% confidence intervals: Wald. Session weights: weight + the
session's random slope (conditional mode +- 1.96 conditional SD).

fit_tau: the NMDA time constant fitted to the pooled performance against the longest Off period. Model:
P(memory held | Off period) from simulations with each tau_N (memory.tau_sweep), in 10 bins of the Off period
(as a fraction of the delay), interpolated in log tau; P(correct) = p0 x [P(held) + G x (1 - P(held))], a lost memory being a guess
among the 8 cues (G = 1/8). Maximum likelihood over tau_N and p0; bootstrap over sessions, resampled within each
monkey. The fraction of the delay Off can take the place of the longest Off period (off='frac_off'; Fig. S6).
"""
import numpy as np
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
from scipy.stats import binomtest, zscore

from .onoff import DELAY

STATS = ('longest_off', 'n_off', 'end_off', 'prev_error')
GLMER = """
d[c("session", "cue", "monkey")] <- lapply(d[c("session", "cue", "monkey")], factor)
m <- glmer(error ~ {z} + cue + monkey + (1 + {z} || session), d, binomial,
           control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5)))
z <- c({names})
coef <- summary(m)$coefficients[z, ]
ci <- confint(m, parm = z, method = "Wald")
re <- subset(as.data.frame(ranef(m, condVar = TRUE)), term %in% z)
b <- fixef(m)[as.character(re$term)] + re$condval
list(fixed = data.frame(predictor = z, beta = coef[, 1], ci_lo = ci[, 1], ci_hi = ci[, 2],
                p_lrt = drop1(m, z, test = "Chisq")[z, "Pr(Chi)"], p_wald = coef[, 4]),
     weights = data.frame(predictor = re$term, session = re$grp, beta = b, ci_lo = b - 1.96 * re$condsd, ci_hi = b + 1.96 * re$condsd))
"""     # lme4::glmer (Bates et al. 2015): the model, Wald intervals, likelihood-ratio tests, session weights


def zscore_within(d, cols):
    """d with a column z_<col> for each col: its z score within the session (0 where a session has no variance)."""
    z = d.groupby('session')[list(cols)].transform(zscore, ddof=1).fillna(0)
    return d.assign(**{'z_' + c: z[c] for c in cols})


def select(trials):
    """The trials of the behavioural analysis: correct trials and wrong-target errors (stop condition 'incorrect').
    Fixation breaks, target breaks and trials stopped by the experimenter are left out, as they are not responses from
    memory. prev_error: the previous trial of the session, of any kind, was not rewarded (first trial: 0)."""
    d = trials.sort_values(['session', 'trial_index']).copy()
    d['prev_error'] = (1 - d.groupby('session').correct.shift(1)).fillna(0)
    return d[d.stop.isin(('correct', 'incorrect'))]


def glmm(trials, stats=STATS):
    """trials: one row per trial, from select (session, monkey, cue, correct, prev_error and the Off statistics). Returns the
    weight of each statistic (one row per statistic) and the session weights (one row per statistic and session)."""
    z = ['z_' + s for s in stats]
    d = zscore_within(trials.assign(error=1 - trials.correct), stats)[['error', 'session', 'cue', 'monkey'] + z]
    ro.r('suppressMessages(library(lme4))')
    with localconverter(ro.default_converter + pandas2ri.converter):
        ro.globalenv['d'] = d.astype({'session': str, 'cue': str}).reset_index(drop=True)
        out = ro.r(GLMER.format(z=' + '.join(z), names=', '.join(f'"{c}"' for c in z)))
    return [out[k].assign(predictor=out[k].predictor.astype(str).str[2:]).reset_index(drop=True) for k in ('fixed', 'weights')]


# ------------------------------------------------------------------------------------------------ tau fit
EDGES = np.r_[np.arange(0, 1.0, 0.1), 1.0001]     # bins of the fraction of the delay Off (or of the longest Off period)
NB = len(EDGES) - 1
BIN_MS = (DELAY[1] - DELAY[0]) * (EDGES[:-1] + np.minimum(EDGES[1:], 1)) / 2     # bin centres as time Off (ms)
P0 = np.linspace(0.3, 1.0, 701)
G = 1 / 8
N_BOOT = 10000


def bins(frac):
    return np.clip(np.digitize(frac, EDGES) - 1, 0, NB - 1)


def held_curves(sweep):
    """P(memory held | Off bin) of the simulations (sweep: memory.tau_tables; held of n trials per tau_N and bin,
    add-half smoothed), interpolated in log tau on a fine grid of 300 taus. Returns the grid and the curves (300, NB)."""
    taus = np.sort(sweep.tau_ms.unique())
    held, n = (sweep.pivot(index='tau_ms', columns='bin', values=c).loc[taus].values for c in ('held', 'n'))
    H = (held + 0.5) / (n + 1)
    fine = np.exp(np.linspace(np.log(taus[0]), np.log(taus[-1]), 300))
    return fine, np.array([np.interp(np.log(fine), np.log(taus), H[:, j]) for j in range(NB)]).T


def p_correct(held, p0, g=G):
    """P(correct) for P(memory held) `held`: p0 x [P(held) + g x (1 - P(held))]."""
    return p0 * (held + g * (1 - held))


def best_tau(k, n, Hf, g=G):
    """Indices of the best (tau, p0) for k correct of n trials per bin; k, n may be stacked (resamples x NB)."""
    p = np.clip(p_correct(Hf[:, None, :], P0[None, :, None], g), 1e-9, 1 - 1e-9)
    ll = np.tensordot(np.atleast_2d(k), np.log(p), (1, 2)) + np.tensordot(np.atleast_2d(n - k), np.log(1 - p), (1, 2))
    best = ll.reshape(len(ll), -1).argmax(1)
    i, j = np.unravel_index(best, ll.shape[1:])
    return (i, j) if np.ndim(k) > 1 else (i[0], j[0])


def fit_tau(trials, fine, Hf, seed=0, g=G, off='longest_off'):
    """Best tau_N and p0 for all trials pooled, the bootstrap distribution of tau_N (sessions resampled within each
    monkey, so that every resample keeps each monkey's number of sessions), and per Off bin (centres bin_ms): the
    data (correct k, trials n) and the best model (held, p_correct_model). fine, Hf: held_curves; off: the per-trial
    Off measure that is binned, as in the simulations behind Hf."""
    b, c, s = bins(trials[off].values), trials.correct.values, trials.session.values
    names = np.unique(s)
    ks = np.array([np.bincount(b[s == x], weights=c[s == x], minlength=NB) for x in names])
    ns = np.array([np.bincount(b[s == x], minlength=NB) for x in names])
    k, n = ks.sum(0), ns.sum(0)
    i, j = best_tau(k, n, Hf, g)
    monkey = trials.groupby('session').monkey.first()[names].values
    groups = [np.flatnonzero(monkey == m) for m in np.unique(monkey)]
    rng = np.random.default_rng(seed)
    idx = np.array([np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(N_BOOT)])
    boot = np.concatenate([fine[best_tau(ks[ix].sum(1), ns[ix].sum(1), Hf, g)[0]] for ix in np.array_split(idx, 20)])   # in chunks
    return dict(tau=fine[i], p0=P0[j], held=Hf[i], boot=boot, k=k, n=n, bin_ms=BIN_MS,
                p_correct_model=p_correct(Hf[i], P0[j], g))


def wilson(k, n):
    """Wilson 95% interval of each proportion k / n: (lower, upper)."""
    return np.array([binomtest(int(a), int(b)).proportion_ci(method='wilson') for a, b in zip(k, n)]).T
