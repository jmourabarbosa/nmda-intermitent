"""The MCMC of scripts/sbi_gpu.py (nmdaint/mcmc.py, gpumodel.py) and the scores of the predicted errors (predictions.py).

usage: pytest tests/        (the comparison of GPU and CPU is skipped without an NVIDIA GPU)
"""
import numpy as np
import pytest

from nmdaint import behaviour, fastmodel, fit, mcmc, predictions, ratemodel, sbi_model


def test_misfit():
    """The same misfit as fastmodel.evaluate"""
    r = fastmodel.evaluate(ratemodel.params('nmda', dt=0.2, **fit.FIXED['nmda']), fit.N_TRIALS, 3)
    v = mcmc.vectors(np.array([[r['stats'][k] for k in mcmc.STATS]]), np.array([r['hist']]))
    assert np.isclose(mcmc.misfit(v, mcmc.recordings())[0], r['misfit'])


def test_convergence():
    rng = np.random.default_rng(0)
    x, L = rng.normal(size=(2000, 24, 3)), rng.normal(size=(2000, 24))
    assert mcmc.convergence(x, L)['converged']                                       # independent samples
    assert not mcmc.convergence(x + np.linspace(0, 5, 2000)[:, None, None], L)['converged']       # drift
    assert not mcmc.convergence(np.cumsum(x, 0), L)['converged']                     # random walk


def test_points():
    for model in sbi_model.PRIOR:
        x = np.random.default_rng(0).uniform(*sbi_model.limits(model), (5, len(sbi_model.PRIOR[model])))
        assert np.allclose(sbi_model.points(model, sbi_model.values(model, x)), x)


def test_scores():
    n, y = np.arange(1000, 0, -100), np.linspace(0.04, 0.1, behaviour.NB)
    s = predictions.scores(np.array([y, 2 * y, y + 0.01, 0.1 - y]), (1 - y) * n, n)
    assert np.allclose(s.slope, [1, 2, 1, -1]) and np.allclose(s.off_ratio, s.slope) and np.allclose(s.correlation, [1, 1, 1, -1])
    assert np.isclose(s.r2[0], 1) and s.r2[2] < 1


def test_permutation():
    rng, block = np.random.default_rng(0), np.repeat(np.arange(5), 20)
    a, b, c = rng.normal(size=(3, 100)) + [[0], [0], [5]]
    assert predictions.permutation(a, b, 2000)[1] > 0.01 and predictions.permutation(a, c, 2000)[1] < 0.001
    assert predictions.block_permutation(a, b, block, block) > 0.01 and np.isclose(predictions.block_permutation(a, c, block, block), 2 / 252)


@pytest.mark.parametrize('model', list(sbi_model.PRIOR))
def test_gpu(model):
    """GPU and CPU: the same statistics within the noise of the simulations"""
    pytest.importorskip('numba.cuda')
    from nmdaint import gpumodel
    if not gpumodel.cuda.is_available():
        pytest.skip('no NVIDIA GPU')
    m, n, t = sbi_model.RATE_MODEL[model], 5000, fastmodel.target()
    p = {**ratemodel.params(m, dt=0.2, **fit.FIXED[m]), 'tau_d': 20.0}
    x = sbi_model.points(model, {k: np.array([p[k]]) for k in sbi_model.PRIOR[model]})
    stats, hist, held, spont, _ = gpumodel.Evaluator(n, t['rho'], 1, 1)(model, gpumodel.rows(model, x), t['mu_on'])
    r = fastmodel.evaluate(sbi_model.params(model, sbi_model.values(model, x[0])), n, 2)
    assert (abs(stats[0] - [r['stats'][k] for k in mcmc.STATS]) < 0.3 * mcmc.SCALE).all()
    assert abs(held[0] - r['held'].mean()) < 0.02 and abs(spont[0] - r['spont']) < 0.02
