"""Decoder of the cued location against the opposite location, one per time point.

A ridge classifier (scikit-learn): the label, coded +2 for one cue and -2 for the other, is regressed on the units'
activity with an L2 penalty 4 lam; the intercept enters as a constant feature 1 that is penalised like a unit weight.
These are the weights after the first Newton step, from zero, of the L2 logistic regression with penalty lam
(objective sum_i logloss_i + (lam / 2) ||w||^2), so the prediction is on the scale of a logit and the confidence in a
label is its logistic function. Leave-one-trial-out predictions are exact (RidgeCV's closed form), and the true labels
and their shuffles are fitted in one call. Used for the recordings, the spiking network and the synthetic neurons alike.
"""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler

LAM, N_SHUFF = 1000.0, 30    # L2 penalty and number of label shuffles, for the recordings and the network alike
LAMS = 10.0 ** (np.arange(-9, 16) / 3)    # penalties compared in Fig. S2 (0.001 to 100,000, three per decade)


def shuffled_labels(y, rng):
    """The labels y (trials) and N_SHUFF shuffles of them: (1 + N_SHUFF, trials)."""
    return np.stack([y] + [rng.permutation(y) for _ in range(N_SHUFF)]).astype(float)


def confidence(X, Y, lam=LAM, new=None):
    """Confidence of the decoders in each trial's true label, with the true labels (Y[0]) and with each shuffle (the
    other rows of Y, in {0, 1}): (len(Y), trials, times). X: (trials, times, units). Leave-one-trial-out for the
    trials of X; or, with new = (activity, true labels) of other trials, for these, by decoders fitted on all of X."""
    intercept = lambda A: np.concatenate([A, np.ones(A.shape[:2] + (1,))], 2)
    Xa, T = intercept(X), 4 * Y.T - 2
    if new is None:      # with a scoring, cv_results_ holds the leave-one-out predictions (trials, label sets, penalties)
        fit = RidgeCV(alphas=[4 * lam], fit_intercept=False, scoring='neg_mean_squared_error', store_cv_results=True)
        eta, y = [fit.fit(Xa[:, t], T).cv_results_[..., 0] for t in range(X.shape[1])], Y[0]
    else:
        Xn, y = intercept(new[0]), new[1]
        eta = [Ridge(alpha=4 * lam, fit_intercept=False).fit(Xa[:, t], T).predict(Xn[:, t]) for t in range(X.shape[1])]
    p = expit(np.stack(eta, 2)).transpose(1, 0, 2)
    return np.where(np.asarray(y)[None, :, None] == 1, p, 1 - p)


def zscore(R, ref=None):
    """z-score R (trials, ...) across trials with the mean and SD of ref (default R itself); an SD of 0 counts as 1."""
    flat = lambda A: A.reshape(len(A), -1)
    return StandardScaler().fit(flat(R if ref is None else ref)).transform(flat(R)).reshape(R.shape)
