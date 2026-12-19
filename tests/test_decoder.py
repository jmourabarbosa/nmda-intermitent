"""The decoder against scikit-learn: same weights as LogisticRegression (C = 1 / lambda, the intercept as a penalised
constant feature), and approximate leave-one-out logits close to exact leave-one-out refits.

usage: pytest tests/
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from nmdaint import decoder


def data(n=80, d=30, seed=0):
    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(float)
    X = rng.standard_normal((n, d)) + 0.5 * y[:, None] * rng.standard_normal(d)
    return X, y, np.column_stack([X, np.full(n, decoder.C_INT)])


def sklearn_decoder(lam):
    return LogisticRegression(C=1 / lam, fit_intercept=False, solver='newton-cholesky', tol=1e-12, max_iter=1000)


def test_weights():
    for lam in (1.0, 100.0, decoder.LAM):
        X, y, Xa = data()
        w = decoder.ridge_logistic_weights(X[None], y[None], lam)[0, 0]
        assert np.allclose(w, sklearn_decoder(lam).fit(Xa, y).coef_[0], atol=1e-8)


def test_leave_one_out():
    X, y, Xa = data()
    eta = decoder.ridge_logistic_loo(X[None], y[None], decoder.LAM)[0][0, 0]
    exact = cross_val_predict(sklearn_decoder(decoder.LAM), Xa, y, cv=LeaveOneOut(), method='decision_function')
    assert np.abs(eta - exact).max() < 1e-3 * np.abs(exact).max()
