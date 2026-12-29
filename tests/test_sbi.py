"""The parameters of the simulation-based inference (nmdaint/sbi_model.py) and the synaptic depression of fastmodel.py.

usage: pytest tests/
"""
import numpy as np

from nmdaint import fastmodel, fit, ratemodel, sbi_model


def test_parameters():
    for model in ('nmda', 'stp'):
        fitted = ratemodel.params(model, dt=0.2, **fit.FIXED[model])                  # the published fit
        x = np.array([np.log(fitted[k]) if k in sbi_model.LOG else fitted[k] for k in sbi_model.PRIOR[model]])
        lo, hi = sbi_model.limits(model)
        assert (lo < x).all() and (x < hi).all()
        p = sbi_model.params(model, sbi_model.values(model, x))
        assert all(p[k] == v if isinstance(v, str) else np.isclose(p[k], v) for k, v in fitted.items())


def test_depression():
    p = ratemodel.params('stp', dt=0.2, **fit.FIXED['stp'])
    none, off, slow = (fastmodel.simulate(q, fit.N_TRIALS, 3) for q in (p, {**p, 'tau_d': 0.0}, {**p, 'tau_d': 200.0}))
    assert none['stats'] == off['stats'] and (none['held'] == off['held']).all()      # tau_d = 0: no depression
    assert slow['held'].mean() < none['held'].mean()                                  # depression weakens the memory
