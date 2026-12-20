"""Decoders of the cued location against the opposite location, one per time point.

ridge_logistic_loo: the recordings' decoder. L2 logistic regression, objective
    sum_i logloss_i + (lam / 2) ||w||^2,
with the intercept entering as a constant feature 1 that is penalised like a unit weight. Fitted by Newton's
method to max |gradient| < GRAD_TOL (in unit space or in trial space, whichever is cheaper; same objective). Leave-one-trial-out predictions by the approximate leave-one-out correction for ridge GLMs
(Rad & Maleki 2018):  eta_-i = eta_i + (p_i - y_i) h_i / (1 - v_i h_i),  h_i = x_i' (X' V X + lam I)^-1 x_i.
Several label vectors (the true labels and label shuffles) are fitted at once (shuffled_labels, confidence). Used
for the recordings, the spiking network and the synthetic neurons alike.
"""
import numpy as np
from scipy.special import expit

LAM, N_SHUFF = 1000.0, 30    # L2 penalty and number of label shuffles, for the recordings and the network alike
LAMS = 10.0 ** (np.arange(-9, 16) / 3)    # penalties compared in Fig. S2 (0.001 to 100,000, three per decade)
C_INT = 1.0        # intercept feature
MAX_NEWTON = 50
GRAD_TOL = 1e-9


def add_intercept(X):
    """X with the constant feature of the intercept appended (last axis)."""
    return np.concatenate([X, np.full(X.shape[:-1] + (1,), C_INT)], -1)


def _newton_units(X, Y, lam):
    """Newton's method on the weights w of the label sets Y (S, n) at each time point of X (times, n, D). Returns the
    logits, p, v = p (1 - p), the leverages h and the largest final |gradient|."""
    tc, n, D = X.shape
    Yb = np.broadcast_to(Y[None], (tc, len(Y), n))
    Xs = np.broadcast_to(X[:, None], (tc, len(Y), n, D))
    XT = Xs.transpose(0, 1, 3, 2)
    w = np.zeros((tc, len(Y), D, 1))
    I = lam * np.eye(D)
    for it in range(MAX_NEWTON + 1):
        eta = (Xs @ w)[..., 0]
        p = expit(eta)
        v = p * (1 - p)
        H = XT @ (Xs * v[..., None]) + I
        g = XT @ (p - Yb)[..., None] + lam * w
        gm = np.abs(g).max()
        if gm < GRAD_TOL or it == MAX_NEWTON:
            break
        w -= np.linalg.solve(H, g)
    return eta, p, v, np.sum(XT * np.linalg.solve(H, XT), 2), gm              # h = diag(X H^-1 X')


def _newton_trials(X, Y, lam, leverage=True):
    """The same fit in trial space, w = X' a. Returns the logits, p, v, the leverages h (if asked), the largest final
    |gradient| and a."""
    tc, n, _ = X.shape
    Yb = np.broadcast_to(Y[None], (tc, len(Y), n))
    XT = X.transpose(0, 2, 1)[:, None]
    K = np.broadcast_to((X @ X.transpose(0, 2, 1))[:, None], (tc, len(Y), n, n))
    a = np.zeros((tc, len(Y), n, 1))
    I = lam * np.eye(n)
    for it in range(MAX_NEWTON + 1):
        eta = (K @ a)[..., 0]
        p = expit(eta)
        v = p * (1 - p)
        M = v[..., None] * K + I                                               # V K + lam I
        r = (p - Yb)[..., None] + lam * a
        gm = np.abs(XT @ r).max()                                              # gradient w.r.t. w = X' r
        if gm < GRAD_TOL or it == MAX_NEWTON:
            break
        a -= np.linalg.solve(M, r)
    h = np.sum(K * np.linalg.inv(M).transpose(0, 1, 3, 2), 3) if leverage else None      # diag(K M^-1)
    return eta, p, v, h, gm, a


def ridge_logistic_loo(X, Y, lam, chunk=16):
    """X: (T, n, d) features, Y: (S, n) label sets in {0, 1}. Returns leave-one-out logits (S, T, n) and the largest
    final |gradient|."""
    T, n, d = X.shape
    Xa = add_intercept(X)
    newton = _newton_units if n * (d + 1) ** 2 + (d + 1) ** 3 < n ** 3 else _newton_trials     # the cheaper space
    out = np.zeros((len(Y), T, n))
    gmax = 0.0
    for t0 in range(0, T, chunk):
        eta, p, v, h, gm = newton(Xa[t0:t0 + chunk], Y, lam)[:5]
        gmax = max(gmax, gm)
        out[:, t0:t0 + chunk] = (eta + (p - Y[None]) * h / (1 - v * h)).transpose(1, 0, 2)
    return out, gmax


def ridge_logistic_weights(X, Y, lam, chunk=16):
    """Weights (T, S, d + 1) of the same decoder fitted on all trials, intercept last."""
    Xa = add_intercept(X)
    return np.concatenate([(Xa[t0:t0 + chunk].transpose(0, 2, 1)[:, None]
                            @ _newton_trials(Xa[t0:t0 + chunk], Y, lam, leverage=False)[5])[..., 0]
                           for t0 in range(0, len(Xa), chunk)])


def shuffled_labels(y, rng):
    """The labels y (trials) and N_SHUFF shuffles of them: (1 + N_SHUFF, trials)."""
    return np.stack([y] + [rng.permutation(y) for _ in range(N_SHUFF)]).astype(float)


def confidence(X, Y, lam=LAM):
    """Leave-one-out confidence of the decoder in each trial's true label (Y[0]), with the true labels and with each
    shuffle: (len(Y), trials, times). X: (trials, times, units)."""
    p = expit(ridge_logistic_loo(X.transpose(1, 0, 2), Y, lam)[0])
    return np.where(Y[0][None, None] == 1, p, 1 - p).transpose(0, 2, 1)


def zscore(R, ref=None):
    """z-score R across trials with the mean and SD of ref (default R itself); an SD of 0 is replaced by 1."""
    ref = R if ref is None else ref
    sd = ref.std(0)
    sd[sd == 0] = 1
    return (R - ref.mean(0)) / sd
