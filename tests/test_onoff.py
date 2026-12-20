"""The On/Off rule on hand-made traces.

usage: pytest tests/
"""
import numpy as np

from nmdaint import onoff


def trace():
    z = np.full(40, 1.5)                 # neither On nor Off
    z[2:8] = 3.0                         # a run above 1.96 with cluster mass 18
    z[10:12] = 2.5                       # a run with cluster mass 5
    z[15:20] = 0.0                       # 5 points below 0.8416: Off
    z[25:29] = 0.0                       # 4 points: too short
    return z[None]


def test_label():
    st = onoff.label(trace(), 10.0)[0]
    assert onoff.runs(st == 1) == [(2, 8)] and onoff.runs(st == -1) == [(15, 20)]
    assert onoff.runs(onoff.label(trace(), 4.0)[0] == 1) == [(2, 8), (10, 12)]
    valid = np.arange(40) >= 5           # runs are cut at the labelled window: the cluster mass is now 9
    assert onoff.runs(onoff.label(trace(), 10.0, valid)[0] == 1) == []
    assert onoff.runs(onoff.label(trace(), 8.0, valid)[0] == 1) == [(5, 8)]


def test_stats():
    s = onoff.stats(onoff.label(trace(), 10.0), np.arange(40) >= 10)
    assert (s['n_on'], s['n_off'], s['on_mean'], s['off_median']) == (1, 1, 60, 50)
    assert s['frac_on'] == 0 and s['frac_off'] == 5 / 30
    assert s['h_on'][3] == 1 and s['h_off'][2] == 1 and s['h_on'].sum() == 1


def test_null_threshold_and_z():
    rng = np.random.default_rng(0)
    C = 0.5 + 0.1 * rng.standard_normal((31, 4, 50))
    z = onoff.decoder_z(C)
    assert np.allclose(z, (C[0] - C[1:].mean(0)) / C[1:].std(0, ddof=1))
    k = 3                                # the threshold against a direct computation for one trial
    largest = []
    for s in range(1, 31):
        others = np.delete(C[:, k], s, 0)
        zs = (C[s, k] - others.mean(0)) / others.std(0, ddof=1)
        largest.append(max([zs[a:b].sum() for a, b in onoff.runs(zs > onoff.ON_Z)], default=0.0))
    assert np.isclose(onoff.null_threshold(C)[k], np.percentile(largest, 95))
