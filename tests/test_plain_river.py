"""Carry the river's effect on gravel across repeated weather years."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import lfilter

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
    # Independently filter the entire monthly record, starting at mean stage.
    power = plain_river.rivers.P["station_depth_exp"]
    depth = plain_river.rivers.depth(net.net.mean, net.net.mean, net.net.slope)
    ratio = plain_river.bankfull_ratio(net.chalk)
    stage = depth[:, None] * (ratio[:, None] ** power - (flow / flow.mean(1, keepdims=True)) ** power)
    delay = plain_river.lag(500 * p.area[:, 0], transmits=transmits)
    expected = np.empty_like(got)
    for i, months in enumerate(stage):
        keep = np.exp(-plain_river.DAYS / delay[i])
        series, _ = lfilter([1 - keep], [1, -keep], np.tile(months, len(years)), zi=[keep * months.mean()])
        expected[:, i] = series.reshape(-1, 12)
    np.testing.assert_allclose(got, expected)
    # The former run replayed the first year, even after spin-up.
    delta = (got[-1] - got[0])[:, plain_gate.WINTER].mean(axis=1)
    print(seed, transmits, delta)
    assert abs(delta[-1]) > 0.001
    np.testing.assert_allclose(got[-1], got[-2], atol=1e-4)


def test_reports_use_last_year_and_recharge_sees_every_year(monkeypatch, capsys):
    # Only the final year is within half a metre of the surface.
    depths = np.ones((plain_gate.YEARS, 1, 12))
    depths[-1] = 0.25

    def under(rows, cols, width, scale):
        np.testing.assert_array_equal(scale, np.ones((plain_gate.YEARS, 1)))
        return depths, np.array([True])

    def recharge(p, g, d, river, years):
        np.testing.assert_array_equal(d, depths)
        return np.zeros_like(d[-1:]), np.zeros_like(d[-1:])

    square = np.ones((1, 1))
    p = SimpleNamespace(habitats=["floodplain"], area=square, soil_depth=square, height=square,
                        texture=np.array([[next(iter(plain_river.TEXTURES))]]))
    g = {key: np.ones((1, 12)) for key in ("pr", "tas", "pet")}
    g.update(rock=[""], cover=[""])
    ground = SimpleNamespace(places=p, fields=g, at=np.array([[0, 0]]), km2=np.ones(1), rain=np.array([550]))
    monkeypatch.setattr(plain_gate, "ground", lambda *args: ground)
    monkeypatch.setattr(plain_gate, "BANDS", [(500, 600)])
    monkeypatch.setattr(plain_river, "Rivers", lambda *args: SimpleNamespace(under=under))
    monkeypatch.setattr(plain_river, "waters", recharge)
    monkeypatch.setattr(plain_river, "STRIPS", {})
    for report in (plain_river.paper, plain_river.heights):
        report(None, None, None, None)
        row = capsys.readouterr().out.splitlines()[1]
        assert row.split("|")[-1].split() == ["100%"] * (1 if report is plain_river.paper else len(plain_river.GRAVELS))
