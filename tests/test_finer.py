import types
from dataclasses import replace

import numpy as np
import pytest

from wold import exchange, finer
from wold.engine import Places
from wold.finer import FineGround, shares
from wold.history.coast import Coast
from wold.history.grown import CellBog, Grown

NAMES = ("water", "floodplain", "mid_slope")
KINDS = [{"name": n, "wetness": w, "treeless": n == "water", "flood_days": 0.0, "scour": 0.0} for n, w in zip(NAMES, (1.0, 0.8, 0.2), strict=True)]
BOX, N = (0, 0, 2000, 1000), 10  # two squares side by side, cells of 100 m


def store(ny, nx, share, high):
    full = lambda v: np.full((ny, nx, 12), v)  # noqa: E731
    return {"site_fraction[class]": share, "pr": full(90.0), "pet": full(40.0), "pet_sun": full(40.0), "tas": full(9.0), "elevation": high, "soil_depth[class]": np.ones((ny, nx, 3)), "base_status[class]": np.full((ny, nx, 3), 0.4),
            "hill_lift[class]": np.zeros((ny, nx, 3)), "rsds": full(5.0)}  # fmt: skip


@pytest.fixture
def made(monkeypatch):
    """The left square has a floodplain on its west side; the right one is slope, and its last column of cells is sea. Slopes steepen to the east."""
    fine = np.zeros((N, 2 * N, 3))
    fine[:, :3, 1], fine[:, 3:, 2] = 1, 1
    fine[:, -1] = [1, 0, 0]
    high = np.tile(np.arange(2.0 * N), (N, 1))
    coarse = np.array([[[0, 0.3, 0.7], [0.1, 0, 0.9]]])
    f = {"squares": store(1, 2, coarse, np.array([[4.5, 14.0]])), "cells": store(N, 2 * N, fine, high) | {"part_slope": np.tile(np.arange(2.0 * N)[None, :, None] + 1, (N, 1, 5))}}

    def read(path, bounds, r, c, **how):
        one = np.ones((len(r), 3))
        return Places([f"{i}_{j}" for i, j in zip(r, c, strict=True)], list(NAMES), f["squares"]["site_fraction[class]"][r, c], one * 0.6, one * [0, 0.5, 9], one * 0.2, np.full(one.shape, "loam"), elevation=f["squares"]["elevation"][r, c], hill_lift=f["squares"]["hill_lift[class]"][r, c]), {k: v[r, c] for k, v in f["squares"].items()}

    manifest = lambda path, *_: {"bounds": [0, 0, 2000, 1000], "res": 1000 if path == "squares" else 100, "classes": KINDS}  # noqa: E731
    for m in (exchange, finer):
        monkeypatch.setattr(m, "load_manifest", manifest)
        monkeypatch.setattr(m, "fetch", lambda bounds, profile, path: types.SimpleNamespace(fields=f[path]))
    monkeypatch.setattr(exchange, "read_cells", read)
    monkeypatch.setattr(finer, "mark", lambda v: "x")
    monkeypatch.setattr(exchange, "mark", lambda v: "x")
    one = np.ones((2, 1))
    peat = np.zeros((4, 2, 5))
    peat[1:, 0, :2], peat[2:, 1, 0] = 0.5, 0.5  # two parts of the left square from 300 years ago, one of the right from 200
    open_ = Places(["a", "b"], ["lower_slope"], one, one * 0.5, one * 5.0, one * 0, np.full((2, 1), "loam"), bog=np.zeros((2, 1), bool), to_channel=np.array([100.0, 100]), slope=one * 0.05, tight=np.ones((2, 1), bool))
    grown = Grown(400, np.array([400, 300, 200, 100]), peat, np.zeros((4, 2)), open_, way=np.full((2, 5), 100.0), tan=np.full((2, 5), 0.05), label="made up")
    return f, lambda with_peat=True, **more: exchange.MapGround("squares", BOX, water_steps=1, grown=grown if with_peat else None, **({"evaporation": "warmth"} if with_peat and "weather" not in more else {}), **more)


def test_parts_of_a_square_go_to_its_cells_in_the_order_they_drain():
    free, of = np.array([1.0, 1, 0.5, 0.5, 1]), np.array([0, 0, 0, 0, 1])
    got = shares(np.array([[4.0], [1], [2], [3], [np.nan]]), free, of, 2, 3)
    assert np.allclose(got, [[0, 0, 1], [1, 0, 0], [0, 0.5, 0], [0, 0.5, 0], [1 / 3] * 3])
    slow = np.random.default_rng(0).random((60, 5))
    free, of = np.random.default_rng(1).random(60), np.repeat([0, 1, 2], 20)
    got = shares(slow, free, of, 3, 5)
    assert np.allclose(got.sum(1), free) and np.allclose([got[of == k].sum(0) for k in range(3)], np.array([free[of == k].sum() for k in range(3)])[:, None] / 5)


def test_cells_take_the_water_of_their_kind_of_ground_in_their_square(made):
    f, squares = made
    s = squares(False)
    g = FineGround(s, "cells", BOX)
    out, theirs = g.forcing(range(1)), s.forcing(range(1))
    assert out["water_depth"].shape == (1, N, 2 * N, 3, 12) and all(v.dtype == np.float32 for v in out.values())
    assert np.array_equal(out["water_depth"][0, 4, 5, 2], theirs["water_depth"][0, 0, 0, 2]) and np.array_equal(out["wetness"][0, 0, 12, 2], theirs["wetness"][0, 0, 1, 2])
    own = FineGround(squares(False, yearly_level=True), "cells", BOX).forcing(range(1))
    assert "water_depth_years" not in out and np.array_equal(own["water_depth_years"][0], g.grid.land)
    assert g.grid.shape == (N, 2 * N) and g.grid.cell_m == 100 and g.grid.land.sum() == N * (2 * N - 1) and out["site_fraction"][0, 0, -1].tolist() == [1, 0, 0]
    assert np.array_equal(g.kind[g.of == 1][0], [0, 2, 2])  # the right square has no floodplain, so one there would take the slope's water


@pytest.mark.parametrize("bog_soil", [True, False])
def test_mapped_bog_keeps_its_acidity_on_fine_cells(made, monkeypatch, bog_soil):
    fields, squares = made
    fields["cells"]["base_status[class]"].fill(0.6)
    fields["squares"]["gleyed_share"] = np.array([[0.4, 0.2]])
    fields["cells"]["gleyed_share"] = np.full((N, 2 * N), 0.75)
    fields["cells"]["gleyed_share"][:, N] = np.nan
    read = exchange.read_cells

    def mapped(*args):
        places, f = read(*args)
        return replace(places, bog=np.array([True, False])), f

    monkeypatch.setattr(exchange, "read_cells", mapped)
    g = FineGround(squares(False, bog_soil=bog_soil), "cells", BOX)
    expected = np.full((N, 2 * N), 0.6, "f4")
    expected[:, -1] = 0  # sea
    if bog_soil:
        expected[:, 3:N] = 0.1  # slopes of the left square
    out = g.forcing(range(1))
    assert out["gleyed"].shape == out["site_fraction"].shape
    np.testing.assert_allclose(out["gleyed"][0, :, N, 2], 0.2)
    np.testing.assert_allclose(out["gleyed"][0, :, :3, 1], 0.75)
    np.testing.assert_allclose(out["gleyed"][0, :, 3:N, 2], 0 if bog_soil else 0.75)
    if bog_soil:
        assert out["creg_soil"].shape == out["site_fraction"].shape
        np.testing.assert_allclose(out["creg_soil"][0, :, 3:N, 2], 156.7 / 162)
        np.testing.assert_allclose(out["creg_soil"][0, :, :3, 1], 1)
    else:
        assert "creg_soil" not in out
    base = out["base_status"][0]
    np.testing.assert_array_equal(base[:, :3, 1], expected[:, :3])
    np.testing.assert_array_equal(base[:, 3:, 2], expected[:, 3:])
    np.testing.assert_array_equal(g.static()["base_status"], expected)


def test_a_cell_over_its_square_is_colder(made):
    f, squares = made
    f["cells"]["elevation"] = np.zeros((N, 2 * N))
    f["cells"]["elevation"][0, 5] = 1000.0
    out = FineGround(squares(False), "cells", BOX).forcing(range(1))["tas"][0]
    assert np.allclose(out[0, 5] - 9.0, 990 * finer.LAPSE, atol=0.02) and np.allclose(out[5, 5] - 9.0, -10 * finer.LAPSE, atol=0.02)


def test_bog_lies_on_the_gentlest_cells_and_keeps_its_area(made):
    fields, squares = made
    fields["squares"]["gleyed_share"] = np.array([[0.4, 0.2]])
    s = squares()
    g = FineGround(s, "cells", BOX)
    assert g.classes[-1].name == "bog"
    assert not g.forcing(range(1))["site_fraction"][..., -1].any()
    for y in (100, 200):
        s.last, s.done = None, {}
        bog = g.forcing(range(y, y + 1))["site_fraction"][0, ..., -1]
        assert np.allclose([bog[:, :N].sum() / 100, bog[:, N:].sum() / 100], s.share[0, :, -1], atol=0.011)
    assert np.allclose(bog[:, 3:N].mean(0), [1, 1, 0.8, 0, 0, 0, 0], atol=1e-6) and not bog[:, :3].any()
    w = g.forcing(range(200, 201))
    assert w["gleyed"].shape == w["creg_soil"].shape == w["site_fraction"].shape
    np.testing.assert_allclose(w["gleyed"][0, 0, 5, 2:], [0.4, 0])
    np.testing.assert_allclose(w["creg_soil"][0, 0, 5, 2:], [1, 156.7 / 162])
    assert np.array_equal(w["water_depth"][0, 0, 3, -1], s.forcing(range(200, 201))["water_depth"][0, 0, 0, -1])


def test_bog_grown_on_cells_lies_where_it_grew(made):
    _, squares = made
    s = squares()
    x, y = (v.ravel() for v in np.meshgrid(np.arange(50.0, 2000, 100), np.arange(950.0, 0, -100)))
    peat = np.zeros((4, len(x)))
    peat[1:, x > 1500] = 0.7
    peat[2, x == 1550] = 0.05  # wasted, and a bog still
    mix = np.random.default_rng(0).permutation(len(x))
    s.grown.cells = CellBog(100, x[mix], y[mix], peat[:, mix])
    g = FineGround(s, "cells", BOX)
    out = {}
    for t in (0, 100, 200):
        s.last, s.done = None, {}
        out[t] = g.forcing(range(t, t + 1))
    assert not out[0]["site_fraction"][..., -1].any()
    for t in (100, 200):
        assert np.array_equal(out[t]["site_fraction"][0, :, :19, -1], np.tile(np.arange(19) > 14, (N, 1)))
    assert np.allclose(out[100]["soil_depth"][0, :, 16:19, -1], 0.7) and np.allclose(out[200]["soil_depth"][0, :, 15, -1], 0.6)
    s.grown.cells = CellBog(100, x[1:], y[1:], peat[:, 1:])
    with pytest.raises(ValueError, match="no bog was grown on 1 of"):
        FineGround(s, "cells", BOX)


def test_ground_from_the_sea_comes_whole_with_young_soil_and_waits_for_its_peat(made):
    _, squares = made
    height = np.full((N, 2 * N), 50.0)
    height[:, -1], height[0] = -5, -5
    height[0, [3, 10]] = 1.0
    level = np.full(14, 5.0)
    level[0] = -1 / 3  # the sea leaves the two low cells 250 years ago
    c = Coast(height, np.broadcast_to(level[:, None, None], (14, N, 2 * N)), np.ones((N, 2 * N), bool))
    s = squares()
    g = FineGround(s, "cells", BOX, coast=c)
    got = {}
    for y in (100, 200, 300):
        s.last, s.done = None, {}
        got[400 - y] = g.forcing(range(y, y + 1))
    crowns, given = np.full((N, 2 * N, 4), 0.5, "f4"), {}
    s.last, s.done = None, {}
    g.forcing(range(100, 101))
    crowns[c.sea(300)] = 0  # nothing grows under the sea, and it says nothing of the trees on the land beside it
    g.accept(100, {"crown_cover": crowns})
    s.accept = lambda y, d: given.update({y: d["crown_cover"]})
    g._hand_over()
    assert c.sea(300)[g.at].any() and np.allclose(given[100][0], 0.5)
    low, right = (lambda k, age: got[age][k][0, 0, 3]), (lambda k, age: got[age][k][0, 0, 10])
    assert low("site_fraction", 300).tolist() == [1, 0, 0, 0]
    assert low("soil_maturity", 200) == 100 and low("soil_maturity", 100) == 200 and got[200]["soil_maturity"][0, 5, 5] == 1000
    assert low("site_fraction", 200).tolist() == [0, 0, 0, 1]  # its square had bog a century from bare ground, and so has it
    assert right("site_fraction", 200)[-1] == 0 and right("site_fraction", 100)[-1] == 1 and got[200]["site_fraction"][0, 1, 10, -1] == 1  # two centuries


def test_crowns_go_back_by_kind_of_ground(made):
    _, squares = made
    s = squares(False)
    g = FineGround(s, "cells", BOX)
    g.forcing(range(1))
    v = np.zeros((N, 2 * N, 3), "f4")
    v[:, :3], v[:, 3:N], v[:, N:] = 0.2, 0.8, 0.5
    for part in (slice(0, 4), slice(4, N)):
        g.accept(0, {"crown_cover": v[part]}, (part,))
    given = {}
    s.accept = lambda y, d: given.update({y: d["crown_cover"]})
    g._hand_over()
    assert np.allclose(given[0][0, 0, 1:], [0.2, 0.8]) and np.allclose(given[0][0, 1, 1:], [0.5, 0.5])
    g.accept(1, {"crown_cover": v[:4]}, (slice(0, 4),))
    with pytest.raises(ValueError, match="land cells"):
        g.forcing(range(1, 2))


def test_a_shaped_50_year_gust_on_cells(made):
    fields, squares = made
    fields["cells"]["hill_lift[class]"][0, 0, 1] = -0.1
    plain = FineGround(squares(False), "cells", BOX, storms=1)
    shaped = FineGround(squares(False), "cells", BOX, storms=1, gust_rise=1.10, gust_shelter=0.15)
    p, s = plain.forcing(range(1)), shaped.forcing(range(1))
    for key in ("gust_50", "gust"):
        expected = p[key] * (1.10 / 1.04)
        expected[:, 0, 0, 1] *= 1 - 0.15 / 1.566
        assert p[key][0, 0, 0, 1] > 0
        assert np.allclose(s[key], expected)
    assert shaped.settings()["gust_rise"] == 1.10 and shaped.settings()["gust_shelter"] == 0.15 and "gust_rise" not in plain.settings()
    with pytest.raises(ValueError, match="give `storms`"):
        FineGround(squares(False), "cells", BOX, gust_rise=1.10)


def test_even_shake_reaches_the_gusts_of_cells(made):
    _, squares = made
    p, even = FineGround(squares(False), "cells", BOX, storms=1), FineGround(squares(False), "cells", BOX, storms=1, gust_shake_wind=24.0)
    a, b = (g.forcing(range(1))["gust_50"] for g in (p, even))
    assert np.abs(b - a)[a > 0].min() > 0
    assert even.settings()["gust_shake_wind"] == 24.0 and "gust_shake_wind" not in p.settings()
    with pytest.raises(ValueError, match="give `storms`"):
        FineGround(squares(False), "cells", BOX, gust_shake_wind=24.0)


def test_what_does_not_fit_is_refused(made):
    f, squares = made
    with pytest.raises(ValueError, match="whole square"):
        FineGround(squares(False), "cells", (0, 0, 1900, 1000))
    with pytest.raises(ValueError, match="without storms"):
        FineGround(squares(False, storms=1), "cells", BOX)
    s = squares()
    s.grown = replace(s.grown, way=None)
    s.parted = False
    with pytest.raises(ValueError, match="in parts"):
        FineGround(s, "cells", BOX)


def test_cells_taken_up_midway_go_on_to_the_bit(made, tmp_path):
    _, squares = made
    height = np.full((N, 2 * N), 50.0)
    height[0], height[0, [3, 10]] = -5, 1.0
    level = np.full(14, 5.0)
    level[0] = -1 / 3
    c = Coast(height, np.broadcast_to(level[:, None, None], (14, N, 2 * N)), np.ones((N, 2 * N), bool))
    make = lambda: FineGround(squares(), "cells", BOX, coast=c)  # noqa: E731

    def on(g, years):
        out = []
        for y in years:
            out.append(g.forcing(range(y, y + 1)))
            g.accept(y, {"crown_cover": np.random.default_rng(y).random((N, 2 * N, 4))})
        return out

    whole = make()
    for at in (195, 205):
        on(whole, range(0 if at == 195 else 205, at)) if at == 195 else None
        whole.save(tmp_path / "g", at)
        again = make()
        assert again.load(tmp_path / "g") == at
        a, b = on(whole, range(at, 205 if at == 195 else 310)), on(again, range(at, 205 if at == 195 else 310))
        assert len(a) > 5 and all(set(x) == set(y) and all(np.array_equal(x[k], y[k], equal_nan=True) for k in x) for x, y in zip(a, b, strict=True))


def test_cells_refuse_a_past_year_after_loading(made, tmp_path):
    make = lambda: FineGround(made[1](), "cells", BOX)  # noqa: E731
    whole, again = make(), make()
    for y in range(3):
        whole.forcing(range(y, y + 1))
        whole.accept(y, {"crown_cover": np.full((N, 2 * N, 4), 0.5)})
    whole.save(tmp_path / "g", 3)
    assert again.load(tmp_path / "g") == 3
    for start in (0, 2):
        with pytest.raises(ValueError, match=f"year {start} asked for after 2"):
            again.forcing(range(start, start + 1))
    a, b = whole.forcing(range(3, 4)), again.forcing(range(3, 4))
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


def test_cells_name_the_evaporation_of_their_squares(made):
    known = lambda by: type("Known", (), {"evaporation": by, "__call__": lambda self, y, r, c: None})()  # noqa: E731
    named = lambda climate=None, **w: FineGround(made[1](False, **w), "cells", BOX, climate=climate).pet_form  # noqa: E731
    assert named() == named(known("sun"), weather=known("sun")) == "sun" and named(evaporation="warmth") == named(known("warmth"), weather=known("warmth")) == "runs"


def test_cells_refuse_another_evaporation_than_their_squares(made):
    known = lambda by: type("Known", (), {"evaporation": by, "__call__": lambda self, y, r, c: None})()  # noqa: E731
    lay = lambda squares, cells: FineGround(made[1](False, weather=squares), "cells", BOX, climate=cells)  # noqa: E731
    for squares, cells in ((known("sun"), known("warmth")), (known("warmth"), known("sun")), (None, known("warmth"))):
        with pytest.raises(ValueError, match="evaporation by"):
            lay(squares, cells)
    for squares, cells in ((None, None), (None, known("sun")), (known("sun"), known("sun")), (known(None), None), (known("sun"), known(None))):  # of a caller's own weather nothing is known
        lay(squares, cells)


def test_a_window_through_time_takes_one_evaporation_for_squares_and_cells(monkeypatch):
    asked, laid = [], []
    bare = types.SimpleNamespace(squares=([0], [0]), at=([0], [0]), fields={"dtr": 0})
    monkeypatch.setattr(finer, "MapGround", lambda *a, **k: laid.append(k) or bare)
    monkeypatch.setattr(finer.Grown, "read", classmethod(lambda cls, *a, **k: types.SimpleNamespace(way=0, evaporation=None)))
    monkeypatch.setattr(finer, "aged", lambda store, *a, **k: asked.append((store, k)))
    monkeypatch.setattr(finer, "Dealt", lambda *a: "weather")
    monkeypatch.setattr(finer, "shore_of", lambda *a: "shore")
    monkeypatch.setattr(finer, "load_manifest", lambda *a: {"res": 100, "classes": KINDS})
    monkeypatch.setattr(finer, "fetch", lambda *a: types.SimpleNamespace(fields=store(1, 1, np.ones((1, 1, 3)), np.ones((1, 1))) | {"land_fraction": 1}))
    monkeypatch.setattr(FineGround, "__init__", lambda self, *a, **k: None)
    go = lambda **k: FineGround.through_time("squares", "cells", BOX, inputs="a", bogs="b", lines="c", start=100, raw=object(), **k)  # noqa: E731
    go(evaporation="warmth")
    go(peat_evaporation="own")
    assert asked == [("squares", {"evaporation": "warmth", "peat_evaporation": None}), ("cells", {"evaporation": "warmth"}),
                     ("squares", {"evaporation": "sun", "peat_evaporation": "warmth"}), ("cells", {"evaporation": "sun"})]  # fmt: skip
    assert [k["peat_evaporation"] for k in laid if "weather" in k] == [None, "own"] and [k["evaporation"] for k in laid if "weather" not in k] == ["warmth", "sun"]


def test_cells_are_ground_to_live_on_and_say_where_they_lie(made):
    from wold import LivingGround, datasets

    g = FineGround(made[1](), "cells", BOX)
    assert isinstance(g, LivingGround)
    d = datasets.of_run(g, g.forcing(range(1)), range(1))
    assert (float(d.x[0]), float(d.y[0])) == (50, 950) and d.attrs["res_m"] == 100


@pytest.mark.parametrize("with_peat", [False, True])
def test_cells_pass_through_daily_snow_forcing_when_enabled(made, with_peat):
    made[0]["squares"]["elevation"][:] = 400.0
    made[0]["squares"]["tas"][..., [0, 1, 10, 11]] = -2.0
    default = FineGround(made[1](with_peat), "cells", BOX).forcing(range(1))
    assert "snow_days" not in default and "snow_bare" not in default
    daily = FineGround(made[1](with_peat, snow="drifts"), "cells", BOX).forcing(range(1))
    assert daily["snow_days"].shape == daily["water_depth"].shape
    assert daily["snow_bare"].shape == daily["water_depth"].shape
    assert (daily["snow_days"] >= 0).all() and (daily["snow_bare"] >= 0).all() and daily["snow_days"].sum() > 0


def test_cells_take_the_stores_evaporation_that_their_squares_go_by(made):
    f, squares = made
    f["cells"]["pet_sun"], f["cells"]["pet"] = 0.7 * f["cells"]["pet"], np.full_like(f["cells"]["pet"], np.nan)
    known = type("Known", (), {"evaporation": "sun", "__call__": lambda self, y, r, c: None})()
    g = FineGround(squares(False, weather=known), "cells", BOX)
    np.testing.assert_array_equal(g.fields["pet"], f["cells"]["pet_sun"][g.at])
    del f["cells"]["pet_sun"]
    with pytest.raises(ValueError, match="no evaporation by the sun"):
        FineGround(squares(False, weather=known), "cells", BOX)


def test_grown_peat_stops_a_usual_run_until_it_is_told(made):
    grown = made[1]()._given["grown"]
    with pytest.raises(ValueError, match="peat_evaporation='own'.*evaporation='warmth'"):
        exchange.MapGround("squares", BOX, water_steps=1, grown=grown)
    exchange.MapGround("squares", BOX, water_steps=1, grown=grown, evaporation="warmth")
