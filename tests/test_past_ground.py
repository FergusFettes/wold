import re
from pathlib import Path

import numpy as np
import pytest

from wold.engine import Places
from wold.history import guard
from wold.history.peat import bogs
from wold.sources.ground import SUPERFICIAL

HERE = Path(__file__).parents[1]

SHUT = ("soil_depth", "soil_depth[class]", "texture_first", "texture_coarsest", "clay_named", "site_fraction[class]", "height_over_stream[class]",
        "wetness[class]", "wetness_rescaled[class]", "base_status", "base_status[class]", "elevation", "open_water_fraction")  # fmt: skip


def test_history_cannot_open_what_it_should_arrive_at():
    f = guard.Before({k: np.zeros((2, 2)) for k in (*SHUT, "pr")})
    assert f["pr"].shape == (2, 2)
    for k in SHUT:
        for read in (f.__getitem__, f.get):
            with pytest.raises(KeyError, match="may not read"):
                read(k)


def test_what_was_laid_since_the_ice_is_off_the_map():
    f = guard.Before({"superficial_class": np.arange(len(SUPERFICIAL), dtype=float)[None]})
    kept = {SUPERFICIAL[i] for i in f["superficial_class"].ravel()}
    assert not kept & {"peat", "alluvium", "marine_estuarine"} and "till" in kept


def test_history_runs_take_their_ground_by_that_door():
    for script, functions in (("src/wold/history/start.py", ["places"]), ("src/wold/history/peat.py", ["bogs", "fens"]), ("experiments/bog_history.py", ["soils", "grow"])):
        text = (HERE / script).read_text()
        for name in functions:
            body = re.search(rf"^def {name}\(.*?(?=^\S|\Z)", text, re.S | re.M).group()
            assert "fetch(" not in body and "read(" not in body and "np.load(" not in body, f"{script}: {name} opens layers of its own"


def test_history_runs_open_no_soil_survey():
    """The soil map, the pits and the borings of LandIS show today's soil, clay washed down since the ice among it."""
    for script in (*(f"src/wold/history/{k}.py" for k in ("guard", "start", "climate", "peat")), "experiments/bog_start.py", "experiments/bog_history.py", "experiments/bog_spread.py"):
        text = (HERE / script).read_text().lower()
        assert not [w for w in ("landis", "nationalsoilmap", "natmap", "auger", "nsisite", "nsiprofile", "nsifeatures", "soilseries", "horizon") if w in text], script


def test_peat_grows_in_the_rain_and_not_in_the_dry():
    n = 3
    one = np.ones((n, 1))
    p = Places(["dry", "wet", "wet again"], ["lower_slope"], one, one * 0.5, one * 5.0, one * 0, np.full((n, 1), "clay"), bog=np.zeros(n, bool), to_channel=np.full(n, 200.0),
               slope=one * 0.02, tight=np.array([[False], [True], [True]]))
    k = {"tas": np.full((n, 12), 8.0), "pr": np.array([40.0, 150.0, 150.0])[:, None] * np.ones(12), "pet": np.full((n, 12), 45.0)}
    grown, lost = bogs(p, lambda age: k, every=1300, years=2)
    assert grown.shape[1:] == (1, n) and lost < 1e-6
    assert grown[-1, 0, 0] < 0.05 and grown[-1, 0, 1] > 0.5 and grown[-1, 0, 1] == grown[-1, 0, 2]


def test_a_boxs_climate_is_the_same_at_any_cell_size_and_between_ages(monkeypatch):
    from types import SimpleNamespace

    from wold.grid import Grid
    from wold.history import climate as C

    def store(bounds, profile, root):
        g = Grid("EPSG:27700", root, *map(float, bounds))
        return SimpleNamespace(grid=g, fields={k: np.full((*g.shape, 12), 5.0) for k in ("tas", "pr", "pet", "pet_sun")})

    def lattice(bounds, raw=None, model="hadcm3"):
        east = np.arange(bounds[0], bounds[2] + C.COARSE_M, C.COARSE_M) / 1e5
        north = np.arange(bounds[1], bounds[3] + C.COARSE_M, C.COARSE_M) / 1e5
        return np.broadcast_to((np.arange(13)[:, None, None, None] + east + north[:, None])[:, :1], (13, 12, len(north), len(east))) * np.ones((3, 1, 1, 1, 1))

    monkeypatch.setattr(C, "fetch", store)
    monkeypatch.setattr(C, "lattice", lattice)
    fine, coarse = (C.box(r, (330000, 510000, 334000, 512000))(2500) for r in (100, 1000))
    assert coarse["tas"].shape == (2, 4, 12)
    assert np.allclose(fine["tas"].reshape(2, 10, 4, 10, 12).mean((1, 3)), coarse["tas"])
    assert np.allclose(coarse["tas"][0, 0], 5 + 2.5 + 3.305 + 5.115) and np.allclose(coarse["pr"][0, 0], 5 * (2.5 + 3.305 + 5.115))


def test_roots_rot_from_where_they_are_put():
    from wold.history import peat as P

    x = np.linspace(0, 6, 600_001) + 5e-6
    way = lambda z: np.where(x < z, z - x + 0.09, 0.09 * np.exp(-(x - z) / 0.3))  # noqa: E731
    for rate in (5.0, 24.0, 40.0):
        for z in (0.0, 0.05, 0.3):
            left, deep = np.exp(-rate * way(z)), max(z, P.ROOTS_M)
            assert np.isclose(P._roots(rate, np.array(z), True), (left * np.exp(-x / P.ROOTS_E)).mean() * 6 / P.ROOTS_E, rtol=2e-3)
            assert np.isclose(P._roots(rate, np.array(z), False), left[x < deep].mean(), rtol=2e-3)


def test_the_sea_backs_up_rivers_whose_beds_lie_below_it_all_the_way(tmp_path, monkeypatch):
    """Four river pixels a kilometre apart, west to east, out to sea in the west. The third is a sill."""
    from wold.history import sea

    at = np.array([[1229, 0], [1229, 1], [1229, 2], [1229, 3], [1228, 3]])
    np.savez(tmp_path / "lines.npz", cell=24_599 * 13_200 + np.arange(4) * 20, down=np.array([-1, 0, 1, 2]), z=np.array([-3.0, -1, 2, 1], "f4"))
    monkeypatch.setattr(sea, "levels", lambda raw, x, y: (x == 25).all() and (y == 25).all() and np.repeat(np.arange(14.0)[:, None], len(x), 1))
    b = sea.behind(tmp_path / "lines.npz", None, at)
    assert b.sill.tolist() == [-3, -1, 2, 2, 2]
    assert b.far.tolist() == [0, 1000, 2000, 3000, 3000] and np.allclose(b.silt(), 0.005 * np.exp(-b.far / 25_000))
    dug = np.zeros((1230, 660))
    dug[1229, 2] = 3
    assert sea.behind(tmp_path / "lines.npz", None, at, lower=dug).sill.tolist() == [-3, -1, -1, 1, 1]
    assert np.allclose(b(0), [3, 1, 0, 0, 0]) and np.allclose(b(1500), [4.5, 2.5, 0, 0, 0]) and np.allclose(b(2500), [5.5, 3.5, 0.5, 1.5, 1.5])


def test_fens_follow_the_rivers_level():
    """In a dry country a floodplain lays no peat over a low river, lays it where the river stands a little over it, and none under deep water."""
    from wold.history.peat import fens

    one = np.ones((3, 1))
    p = Places(list("abc"), ["floodplain"], one, one * 0.5, one * 0, one * 0.4, np.full((3, 1), "silt_loam"), to_channel=np.full(3, 250.0), plain_m=np.full(3, 300.0))
    warm = np.array([4, 4, 6, 9, 12, 15, 17, 16, 14, 11, 7, 4], float)
    pet = np.array([10, 15, 35, 55, 85, 100, 105, 90, 60, 35, 15, 10], float)
    year = {k: np.broadcast_to(v, (1, 3, 12)) for k, v in {"tas": warm, "pr": np.full(12, 48.0), "pet": pet}.items()}
    d = fens(p, lambda age: year, every=500, years=2, told=False, drowned=True, roots=True, height=2.0, river=lambda age: np.array([0.0, 2.2, 9.0]), steps={"simple": 10, "detailed": 10}, level="mean")[-1, 0]
    assert d[0] < 0.05 and d[1] > 0.3 and d[2] == 0


def test_silt_that_keeps_up_with_the_river_lays_marsh_and_no_peat():
    from wold.history.peat import fens

    one = np.ones((2, 1))
    p = Places(list("ab"), ["floodplain"], one, one * 0.5, one * 0, one * 0.4, np.full((2, 1), "silt_loam"), to_channel=np.full(2, 250.0), plain_m=np.full(2, 300.0))
    year = {"tas": np.full((1, 2, 12), 9.0), "pr": np.full((1, 2, 12), 48.0), "pet": np.full((1, 2, 12), 50.0)}
    rises = lambda age: np.full(2, 2.5 - age / 10_000)  # noqa: E731
    d = fens(p, lambda age: year, every=500, years=1, told=False, drowned=True, roots=True, height=0.5, river=rises, silt=np.array([0.0, 0.01]), steps={"simple": 5, "detailed": 5}, level="mean", silted=True)
    peat, silt = d[:, -1, 0]
    assert peat[0] > 0.3 and peat[1] < 0.1 and silt[0] == 0 and abs(silt[1] - 2.0) < 0.35  # a river 2.5 m up, less 0.5 of bank


def test_silt_under_a_fen_holds_it_up_and_ground_and_peat_must_be_of_one_kind(tmp_path):
    from wold.history.grown import Grown

    n, at = 2, np.array([[5, 5], [5, 6]])
    ground = {f"p_{k}": np.ones((n, 1)) for k in ("area", "soil_depth", "height", "wetness", "slope", "tight")} | {"p_texture": np.full((n, 1), "loam"), "p_to_channel": np.ones(n)}
    sea = {"s_z": np.full(n, -4.0), "s_sill": np.full(n, -4.0), "s_far": np.ones(n), "s_levels": np.ones((14, n)), "s_height": np.ones(n)}
    np.savez(tmp_path / "before.npz", at=at, s_lower=np.array([5.0, 0]), **ground, **sea)
    np.savez(tmp_path / "today.npz", at=at, s_lower=np.zeros(n), **ground, **sea)
    some, silt = np.full((1, 1, n), 50, "u2"), np.array([[[300, 0]]], "u2")
    np.savez(tmp_path / "on_silt.npz", at=at, age=[0], bog=some * 0, fen_on_silt=some, silt=silt)
    np.savez(tmp_path / "old.npz", at=at, age=[0], bog=some * 0, fen=some)
    g = Grown.read(tmp_path / "before.npz", tmp_path / "on_silt.npz", *at.T, 100)
    assert np.allclose(g.at(0)[2], [-0.5, -3.5])  # a river 5 m up; 1 m of bank, 0.5 of peat, and 3 of silt on the first
    assert np.allclose(Grown.read(tmp_path / "today.npz", tmp_path / "old.npz", *at.T, 100).at(0)[2], -3.5)
    for a, b in (("before", "old"), ("today", "on_silt")):
        with pytest.raises(ValueError, match="before peat and silt"):
            Grown.read(tmp_path / f"{a}.npz", tmp_path / f"{b}.npz", *at.T, 100)


def test_what_was_laid_since_comes_off_low_ground_only():
    from wold.history.sea import laid_since

    drift, high = np.array(["peat", "peat", "till", "alluvium"]), np.array([3.0, 300, 3, 3])
    assert laid_since(drift, high).tolist() == [1, 0, 0, 6] and laid_since(drift, high + 5).tolist() == [1, 0, 0, 1]
    assert laid_since(drift, high, np.array([5, np.nan, -1, np.nan])).tolist() == [5, 0, 0, 6]


def test_the_sea_takes_only_ground_it_can_reach():
    from wold.history.coast import Coast

    h = np.full((6, 7), 20.0)
    h[:, 0], h[2, 1], h[4, 4] = -30, -5, -5  # sea, a bay, and a hollow inland
    level = np.repeat(np.array([0.0, -10.0])[:, None, None], 1, 1) * np.ones((1, 6, 7))
    c = Coast(h, np.concatenate([level, np.repeat(level[1:], 12, 0)]), np.ones((6, 7), bool))
    assert c.sea(0).sum() == 7 and c.sea(0)[2, 1] and not c.sea(0)[4, 4]
    assert c.sea(1000).sum() == 6 and c.sea(400)[2, 1] and not c.sea(600)[2, 1]


def test_drowned_land_borrows_its_slopes_and_moves_nothing_else():
    from wold.history.drowned import BORROWED, fill

    rng, shape = np.random.default_rng(2), (12, 20)
    f = {k: rng.random((*shape, 3) if "[class]" in k else shape) for k in BORROWED}
    f |= {k: rng.random((*shape, 12)) for k in ("tas", "pr", "pet", "pet_hargreaves", "dtr", "rsds")}
    f |= {"elevation": np.full(shape, 20.0), "land_fraction": np.ones(shape), "open_water_fraction": np.zeros(shape), "superficial_class": np.ones(shape)}
    gone = np.zeros(shape, bool)
    gone[:, :4] = True
    for v in f.values():
        v[gone] = np.nan
    slope, drift = rng.random(shape), np.ones(shape)
    out = fill(f, gone, np.full(shape, -9.0), drift, slope, np.arange(240).reshape(shape))
    assert all(np.array_equal(out[k][~gone], f[k][~gone]) and np.isfinite(out[k][gone]).all() for k in f)
    assert (out["elevation"][gone] == -9).all() and np.isin(out["slope"][gone], f["slope"][~gone]).all()
    again = fill(f, gone & (np.arange(12) < 6)[:, None], np.full(shape, -9.0), drift, slope, np.arange(240).reshape(shape))
    assert np.array_equal(again["tas"][:6], out["tas"][:6])


def test_peat_waits_through_years_too_cold_to_rot():
    from wold.history.peat import thicken

    water = np.full((5, 3), 0.1)
    now = thicken(np.array([0.0, 0.4, 2.0]), water, np.array([-4.5, -6.0, -20.0]), 100)
    assert np.array_equal(now, [0.0, 0.4, 2.0])
    edge = thicken(np.full(3, 0.4), water, np.array([-4.0001, -4.0, -3.9999]), 100)
    assert np.isfinite(edge).all() and np.ptp(edge) < 1e-3
