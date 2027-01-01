"""Carry the river's effect on gravel across repeated weather years."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import plain_river
from plain_river import Arm, Rivers, heads, plain_gate


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("transmits", [60, 300, 1500])
def test_repeating_weather_matches_continuous_river(seed, transmits, monkeypatch):
    # Isolate river stage from recharge and the hill.
    def no_recharge(p, g, d, *args):
        return np.zeros_like(d), np.zeros_like(d)

    monkeypatch.setattr(plain_river, "waters", no_recharge)
    # Three strips, 50, 200 and 450 m from the river to the hill.
    p = SimpleNamespace(habitats=["floodplain"], area=np.array([[0.1], [0.4], [0.9]]))
    net = Rivers.__new__(Rivers)
    net.best = np.arange(3)[None]
    net.chalk = np.zeros(3)
    flow = np.random.default_rng(seed).uniform(0.8, 1.2, (3, 12))
    flow[:, plain_gate.WINTER] *= 3
    net.net = SimpleNamespace(flow=flow, mean=np.full(3, 5.0), slope=np.full(3, 0.001))
    rows, cols = np.zeros(3, int), np.arange(3)
    years = [{}] * plain_gate.YEARS
    got, _ = heads(Arm(gravel="all", mound=transmits), net, rows, cols, p, {}, years, "simple")
    expected, _ = net.under(rows, cols, 1000 * p.area[:, 0], np.ones((len(years), 3)), transmits)
    np.testing.assert_allclose(got, expected)
    # The former run replayed the first year, even after spin-up.
    delta = (got[-1] - got[0])[:, plain_gate.WINTER].mean(axis=1)
    print(seed, transmits, delta)
    assert abs(delta[-1]) > 0.001
    np.testing.assert_allclose(got[-1], got[-2], atol=1e-4)
