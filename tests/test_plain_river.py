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


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_unserved_squares_choose_nearest_pixel_centre(seed):
    # A 20 km box with 200 scattered river pixels. Check distances in metres
    # against Network's own coordinates, allowing ties at the same distance.
    rng = np.random.default_rng(seed)
    net = Rivers.__new__(Rivers)
    cells = rng.choice(400**2, 200, replace=False)
    net.net = n = plain_river.rivers.Network(
        cell=cells, bounds=(0, 0, 20000, 20000), flow=rng.uniform(0.1, 10, (200, 12)),
        slope=np.full(200, 0.001), down=-np.ones(200, int), area_km2=np.ones(200),
        z=np.zeros(200), floor=np.zeros(200), reach=np.arange(200),
    )
    net.best = np.full((20, 20), -1)
    net.best[cells // 400 // 20, cells % 400 // 20] = np.arange(200)
    rows, cols = np.where(net.best < 0)
    x, y = 1000 * cols + 500, 19500 - 1000 * rows
    distance = np.hypot(x[:, None] - n.x, y[:, None] - n.y)
    chosen = net.nearest(rows, cols)
    actual = distance[np.arange(len(rows)), chosen]
    np.testing.assert_array_equal(actual, distance.min(1))


def test_fallback_stage_uses_closer_river_and_keeps_local_river():
    # Middle square centred at (29.5, 29.5). West pixel (29, 19) is
    # closer than east (31, 40). From (30, 30) the east pixel wins.
    net = Rivers.__new__(Rivers)
    net.net = SimpleNamespace(
        cell=np.array([29 * 60 + 19, 31 * 60 + 40]), shape=(60, 60),
        flow=np.ones((2, 12)), mean=np.array([0.1, 10.0]), slope=np.full(2, 0.001),
    )
    net.best = np.full((3, 3), -1)
    net.best[1] = [0, -1, 1]
    net.chalk = np.zeros(2)
    args = (np.ones(3, int), np.arange(3), np.full(3, 500), np.ones((1, 3)))
    local, _ = net.under(*args)
    served, on = net.under(*args, served=True)
    assert on.all() and np.isinf(local[:, 1]).all()
    assert (local[:, 0] < local[:, 2]).all()
    np.testing.assert_array_equal(served, local[:, [0, 0, 2]])
