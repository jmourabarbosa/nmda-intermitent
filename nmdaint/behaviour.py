"""Off states and errors in the recordings.

Per trial (all-units decoder; onoff.trial_stats): fraction of the delay Off, longest Off period, number of Off periods
and whether the delay ends Off; and whether the previous trial was not rewarded. Errors are wrong-target responses; trials that ended
otherwise (fixation or target breaks, stopped by the experimenter) are left out (select).

glmm: a logistic mixed model of errors on these four statistics together, all selected trials,
    error ~ z(frac_off) + z(n_off) + z(end_off) + z(prev_error) + cue + monkey + (1 + z(each statistic) || session),
with the statistics z-scored within each session (so only within-session variation is used), cue location and
monkey as fixed effects and uncorrelated random intercepts and slopes per session, fitted by maximum likelihood
with the Laplace approximation (GPBoost; Sigrist 2023), as lme4::glmer does. The weight beta of a statistic is its
effect on the log-odds of an error per within-session SD, the others held fixed. Tests: likelihood ratio (dropping
the weight, keeping its random slope) and Wald. 95% confidence intervals: profile likelihood (the weights b whose
likelihood-ratio statistic against the full model, with b held fixed and everything else refitted, is below the chi2
95th percentile), so they agree with the likelihood-ratio tests; Wald intervals are kept for comparison (ci_*_wald).
Every constrained fit is started both from GPBoost's default and from the full model's estimates and keeps the
higher likelihood, as a random-slope variance can stick at zero from the second start. Session weights: weight + the
session's random slope (conditional mode).

fit_tau: the NMDA time constant fitted to the pooled performance against the fraction of the delay Off. Model:
P(memory held | Off fraction) from simulations with each tau_N (memory.tau_sweep), in 10 bins of the Off
fraction, interpolated in log tau; P(correct) = p0 x [P(held) + G x (1 - P(held))], a lost memory being a guess
among the 8 cues (G = 1/8). Maximum likelihood over tau_N and p0; bootstrap over sessions, resampled within each
monkey. The longest Off period can take the place of the fraction of the delay Off (off='longest_off'; Fig. S6).
"""
import gpboost as gpb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import chi2, norm

from .onoff import DELAY

STATS = ('frac_off', 'n_off', 'end_off', 'prev_error')
REPORT = ['predictor', 'beta', 'ci_lo', 'ci_hi', 'p_lrt', 'p_wald']     # the columns of glmm's table to look at
GPB = dict(delta_rel_conv=1e-12, trace=False)     # optimiser tolerance: tight, for the likelihood-ratio tests


# ------------------------------------------------------------------------------------------------ mixed model
def mixed_logit(X, Z, y, groups, offset=None, init=None):
    """Logistic mixed model y ~ Bernoulli(sigmoid(offset + X beta + b0 + Z b)) with a random intercept b0 and
    uncorrelated random slopes b per group, fitted with GPBoost (maximum Laplace likelihood). init: (coefficients,
    covariance parameters) to start from."""
    m = gpb.GPModel(group_data=groups, group_rand_coef_data=Z, ind_effect_group_rand_coef=[1] * Z.shape[1],
                    likelihood='bernoulli_logit', num_parallel_threads=1)    # one thread: reproducible optimiser path
    params = GPB if init is None else {**GPB, 'init_coef': init[0], 'init_cov_pars': init[1]}
    m.fit(y=y, X=X, params=params, offset=offset)
    return m


def constrained_llf(X, Z, y, groups, k, b, init):
    """Maximum log-likelihood with the weight of column k of X held at b (b = 0: the model without this weight),
    the better of two starts: GPBoost's default and init (the full model's estimates without column k)."""
    return max(-mixed_logit(np.delete(X, k, 1), Z, y, groups, offset=b * X[:, k], init=i).get_current_neg_log_likelihood()
               for i in (None, init))


def profile_ci(X, Z, y, groups, k, llf, beta, se, cov_pars, level=0.95):
    """Profile-likelihood interval of the weight of column k: the two values of b, one on each side of the estimate,
    where 2 (llf - constrained llf) reaches the chi2 quantile. Brackets widen by one Wald SE until they cross it."""
    q, init = chi2.ppf(level, 1), (np.delete(beta, k), cov_pars)
    lr = lambda b: 2 * (llf - constrained_llf(X, Z, y, groups, k, b, init)) - q
    ends = []
    for side in (-1, 1):
        inner, outer = beta[k], beta[k] + side * 2 * se[k]
        while lr(outer) < 0:
            inner, outer = outer, outer + side * se[k]
        ends.append(brentq(lr, *sorted((inner, outer)), xtol=1e-4))
    return ends


def zscore_within(d, cols):
    d = d.copy()
    for c in cols:
        g = d.groupby('session')[c]
        d['z_' + c] = ((d[c] - g.transform('mean')) / g.transform('std').replace(0, np.nan)).fillna(0)
    return d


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
    d = trials.copy()
    d['error'] = 1 - d['correct']
    d['session'] = d['session'].astype(str)
    d = zscore_within(d, stats)
    covariates = np.column_stack([(d[col] == v).values.astype(float) for col in ('monkey', 'cue')
                                  for v in sorted(d[col].unique())[1:]])    # monkey and cue location
    Z = np.column_stack([d['z_' + s].values for s in stats])
    X = np.column_stack([np.ones(len(d)), Z, covariates])                   # intercept, the statistics, covariates
    y = d.error.values
    groups, sessions = pd.factorize(d.session, sort=True)
    m = mixed_logit(X, Z, y, groups)
    (beta, se), llf = m.get_coef(std_err=True).values, -m.get_current_neg_log_likelihood()
    cov_pars = m.get_cov_pars().values.ravel()
    re_sd = np.sqrt(cov_pars)                                               # intercept, then the slopes
    re = m.predict_training_data_random_effects(predict_var=True).groupby(groups).first().values
    effects, sd = re[:, :1 + len(stats)], np.sqrt(re[:, 1 + len(stats):])   # conditional modes and SDs per session
    fixed, weights = [], []
    for k, s in enumerate(stats, start=1):
        init = (np.delete(beta, k), cov_pars)
        b, lr = beta[k], 2 * (llf - constrained_llf(X, Z, y, groups, k, 0.0, init))   # without this weight, same slopes
        lo, hi = profile_ci(X, Z, y, groups, k, llf, beta, se, cov_pars)
        fixed.append(dict(predictor=s, n_trials=len(d), n_error=int(y.sum()), beta=b, se=se[k], ci_lo=lo, ci_hi=hi,
                          ci_lo_wald=b - 1.96 * se[k], ci_hi_wald=b + 1.96 * se[k], p_wald=2 * norm.sf(abs(b / se[k])),
                          lr_stat=lr, p_lrt=chi2.sf(max(lr, 0), 1), re_sd_slope=re_sd[k]))
        weights += [dict(predictor=s, session=ses, beta=b + effects[j, k], ci_lo=b + effects[j, k] - 1.96 * sd[j, k],
                         ci_hi=b + effects[j, k] + 1.96 * sd[j, k]) for j, ses in enumerate(sessions)]
    return pd.DataFrame(fixed), pd.DataFrame(weights)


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


def fit_tau(trials, fine, Hf, seed=0, g=G, off='frac_off'):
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


def wilson(k, n, z=1.96):
    p = k / np.maximum(n, 1)
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h
