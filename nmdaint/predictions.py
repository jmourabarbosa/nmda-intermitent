"""How well do posterior samples of the rate models (results/sbi/posterior_MODEL.csv, scripts/sbi_run.py) predict the monkeys' errors?

scores: one row per sample, its error rates P in the bins of the longest Off period against the monkeys' (y), the bins weighted by the monkeys' trials w:
    correlation  weighted correlation of P and y
    slope        slope of the weighted regression of P on y, cov(P, y) / var(y): 1 if the errors vary with the Off period as much as the monkeys'
    off_ratio    slope of P on the Off period over the slope of y on the Off period, the same question for the linear part of the increase
    r2           1 - weighted sum of (P - y)^2 over that of (y - mean y)^2; unlike the others also sensitive to the mean error rate
    rise         error rate at long minus short Off periods (halves of the monkeys' trials)
permutation: difference of the medians between two models, with a permutation test. block_permutation: the same for whole blocks of steps, as
    samples close in a chain are not independent.
session_band: percentiles of the monkeys' error rates, sessions resampled within each monkey as in behaviour.fit_tau.
importance: which parameters decide a score.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold, cross_validate

from . import behaviour


def errors(posterior):
    """Predicted error rates (samples x bins of the longest Off period)"""
    return 1 - posterior.filter(like='correct_').values


def scores(P, k, n):
    """k, n: correct trials and trials of the monkeys per bin"""
    y, w, t = 1 - k / n, n / n.sum(), behaviour.BIN_MS
    cov = lambda a, b: ((a - (a @ w)[..., None]) * (b - b @ w)) @ w
    long = np.cumsum(n) > n.sum() / 2
    return pd.DataFrame(dict(correlation=cov(P, y) / np.sqrt(((P - (P @ w)[:, None]) ** 2 @ w) * cov(y, y)), slope=cov(P, y) / cov(y, y),
                             off_ratio=cov(P, t) / cov(y, t), r2=1 - (P - y) ** 2 @ w / cov(y, y),
                             rise=np.average(P[:, long], axis=1, weights=w[long]) - np.average(P[:, ~long], axis=1, weights=w[~long])))


def blocks(posterior, n=5):
    """Block of steps of each sample: n per run"""
    return posterior.groupby('run').step.transform(lambda s: pd.cut(s, n, labels=False)).values + n * posterior.run.values


def permutation(a, b, n=10000, seed=0):
    """Difference of the medians of a and b, and its two-sided p from n permutations of the samples"""
    rng, v = np.random.default_rng(seed), np.r_[a, b]
    difference = lambda v: np.median(v[..., :len(a)], -1) - np.median(v[..., len(a):], -1)
    shuffled = np.concatenate([difference(rng.permuted(np.tile(v, (1000, 1)), axis=1)) for _ in range(n // 1000)])
    return difference(v), ((abs(shuffled) >= abs(difference(v)) - 1e-12).sum() + 1) / (n + 1)


def block_permutation(a, b, blocks_a, blocks_b):
    """Two-sided p of the difference of the mean ranks of a and b, from all ways to divide the blocks between them"""
    r = pd.Series(rankdata(np.r_[a, b])).groupby(np.r_[blocks_a, blocks_b + blocks_a.max() + 1])
    total, count, size = r.sum().values, r.size().values, len(np.unique(blocks_a))
    i = np.array(list(combinations(range(len(total)), size)))                 # the first one: the blocks as they are
    s, c = total[i].sum(1), count[i].sum(1)
    d = abs(s / c - (total.sum() - s) / (count.sum() - c))
    return (d >= d[0] - 1e-9).mean()


def session_band(trials, q=(16, 84), n_boot=4000, seed=0):
    """Percentiles q of the monkeys' error rate per bin (trials: behaviour.select)"""
    rng, b = np.random.default_rng(seed), behaviour.bins(trials.longest_off.values)
    count = lambda w: pd.crosstab([trials.monkey, trials.session], b, w, aggfunc='sum').reindex(columns=range(behaviour.NB)).fillna(0)
    wrong, n = count(1 - trials.correct), count(1 + 0 * trials.correct)
    groups = [np.flatnonzero(n.index.get_level_values(0) == m) for m in n.index.levels[0]]
    i = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(n_boot)]
    return np.percentile([wrong.values[j].sum(0) / np.maximum(n.values[j].sum(0), 1) for j in i], q, axis=0)


def importance(x, score, block, seed=0):
    """Random forest from the parameters x (a table) to a score, both as ranks, cross-validated over blocks of steps: R2, and per parameter its
    importance (loss of R2 when it is shuffled) and its rank correlation with the score"""
    X, y = x.rank().values, rankdata(score)
    cv = GroupKFold(5, shuffle=True, random_state=seed)
    fit = cross_validate(RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5, random_state=seed), X, y, groups=block, cv=cv, n_jobs=5,
                         return_estimator=True, return_indices=True)
    loss = [permutation_importance(f, X[i], y[i], n_repeats=10, random_state=seed).importances_mean for f, i in zip(fit['estimator'], fit['indices']['test'])]
    return fit['test_score'].mean(), pd.DataFrame(dict(importance=np.mean(loss, 0), correlation=x.corrwith(pd.Series(y, x.index), method='spearman').values), x.columns)
