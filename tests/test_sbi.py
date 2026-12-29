"""The simulator of the simulation-based inference (nmdaint/sbi_model.py) against the fit loss it is built on.

usage: pytest tests/
"""
import numpy as np

from nmdaint import fastmodel, fit, ratemodel, sbi_model


def theta(model, **over):
    """The published fit as a sample within the prior limits, with a negligible model error."""
    p = {**ratemodel.params(model), 'error': 1e-12, **over}
    return np.array([np.log(float(p[k])) if k in sbi_model.LOG else float(p[k]) for k in sbi_model.PRIOR[model]])


def test_distance_is_the_misfit():
    for model in sbi_model.PRIOR:
        p = sbi_model.params(model, sbi_model.values(model, theta(model)))
        fitted = ratemodel.params(model, dt=0.2, **fit.FIXED[model])                  # the published fit
        assert all(p[k] == v if isinstance(v, str) else np.isclose(p[k], v) for k, v in fitted.items())
        x = sbi_model.simulate(model, theta(model), seed=3)
        misfit = fastmodel.evaluate(p, fit.N_TRIALS, 3)['misfit']
        assert np.isclose(((x - sbi_model.observed())[:-1] ** 2).sum(), misfit, rtol=1e-6)


def test_model_error():
    x, y = (sbi_model.simulate('nmda', theta('nmda', error=e), seed=3) for e in (1e-12, 2.0))
    assert 1.0 < ((y - x) ** 2).sum() < 3.5                                           # 2 on average, 64 terms


def test_constraint():
    held, lost = (sbi_model.simulate('nmda', theta('nmda', w_s=w), seed=3) for w in (ratemodel.params('nmda')['w_s'], 0.6))
    assert held[-1] == sbi_model.observed()[-1] == 1 and lost[-1] == 0 and np.isfinite(lost).all()


def test_values():
    lo, hi = sbi_model.limits('stp')
    table = sbi_model.values('stp', np.array([lo, hi]))
    assert all(np.allclose(table[k], v) for k, v in sbi_model.PRIOR['stp'].items())
