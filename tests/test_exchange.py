import dataclasses
import types
from pathlib import Path

import numpy as np
import pytest

from wold import exchange
from wold.engine import Places
from wold.grid import Grid
from wold.settings import mark, read, save

NAMES = ("water", "floodplain", "mid_slope")


@pytest.fixture
def ground(monkeypatch):
    """Two rows of three squares; the last of the second row is sea."""
    share = np.tile([0.1, 0.3, 0.6], (2, 3, 1))
    share[1, 2] = [1, 0, 0]
    f = {"site_fraction[class]": share, "pr": np.full((2, 3, 12), 60.0), "pet": np.full((2, 3, 12), 55.0), "tas": np.full((2, 3, 12), 9.0), "elevation": np.arange(6.0).reshape(2, 3),
         "soil_depth[class]": np.ones((2, 3, 3)), "base_status[class]": np.full((2, 3, 3), 0.4), "hill_lift[class]": np.tile([0.0, 0.0, 0.1], (2, 3, 1)),
         "rsds": np.tile(np.arange(12.0), (2, 3, 1))}  # fmt: skip
    f["hill_lift[class]"][0, 0, 1] = -0.1
    f["pet_sun"] = f["pet"]

    def read(store, bounds, r, c, **how):
        one = np.ones((len(r), 3))
        p = Places([f"{i}_{j}" for i, j in zip(r, c, strict=True)], list(NAMES), one * [0, 1 / 3, 2 / 3], one * 0.6, one * [0, 0.5, 9], one * 0.2, np.full(one.shape, "loam"), elevation=f["elevation"][r, c])
        return p, {k: v[r, c] for k, v in f.items()}

    kinds = [{"name": n, "wetness": 0.2, "treeless": n == "water", "flood_days": 0.0, "scour": 0.0} for n in NAMES]
    monkeypatch.setattr(exchange, "load_manifest", lambda *a: {"bounds": [0, 0, 9000, 8000], "res": 1000, "classes": kinds})
    monkeypatch.setattr(exchange, "fetch", lambda *a: types.SimpleNamespace(fields=f))
    monkeypatch.setattr(exchange, "read_cells", read)
    wet = np.random.default_rng(3).lognormal(0, 0.5, (120, 12))
    return lambda block, **more: exchange.MapGround("store", (2000, 4000, 5000, 6000), block=block, weather=lambda y, r, c: {"tas": np.tile(f["tas"][0, 0], (len(r), 1)), "pr": 60 * np.tile(wet[y], (len(r), 1)), "pet": np.full((len(r), 12), 55.0)}, **more)


def crowns(v):
    return {"crown_cover": np.full((2, 3, 3), v)}


def test_a_window_keeps_its_place_on_the_map(ground):
    g = ground(1)
    assert g.grid.global_cells().tolist() == [[20, 21, 22], [29, 30, 31]] and g.grid.land.sum() == 5 and g.yearly and not ground(5).yearly
    f = g.forcing(range(1))
    assert np.allclose(f["site_fraction"].sum(-1), 1) and f["site_fraction"][0, 1, 2].tolist() == [1, 0, 0]
    assert all(v.dtype == np.float32 and v.shape[:3] == (1, 2, 3) for v in f.values())


def test_blocks_keep_every_years_weather_and_wait_only_for_crowns(ground):
    each, five = ground(1), ground(5)
    got = {}
    for g in (each, five):
        parts = []
        for y in range(0, 20, g.block):
            g.forcing(range(y, y + 1))  # a tree model may look at the first year before it asks for all
            parts.append(g.forcing(range(y, y + g.block)))
            g.accept(y + g.block - 1, crowns(0.0 if y < 10 else 0.9))
        got[g.block] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    a, b = got[1], got[5]
    assert np.array_equal(a["wetness"][:11], b["wetness"][:11]) and np.array_equal(a["aet_pet_tm"][:11], b["aet_pet_tm"][:11])
    assert len(np.unique(b["moisture"][:, 0, 0])) > 10
    assert not np.allclose(a["water_depth"][11:15], b["water_depth"][11:15]) and np.allclose(a["water_depth"][-1], b["water_depth"][-1], atol=0.05)


def test_a_country_may_be_worked_in_parts_a_year_at_a_time(ground):
    whole, cut = ground(5), ground(5)
    parts = [(slice(None), slice(0, 2)), (slice(None), slice(2, 3))]
    cover = np.random.default_rng(1).random((2, 3, 3))
    for block in range(3):
        for y in range(5 * block, 5 * block + 5):
            a = whole.forcing(range(y, y + 1))
            b = [cut.forcing(range(y, y + 1), p, slow=False) | {k: v[None] for k, v in cut.ground(y, p).items()} for p in parts]
            assert all(np.array_equal(v, np.concatenate([x[k] for x in b], 2)) for k, v in a.items()) and set(a) == set(b[0])
        whole.accept(y, {"crown_cover": cover})
        for p in parts:
            cut.accept(y, {"crown_cover": cover[p]}, p)
    cut.accept(15, {"crown_cover": cover[parts[1]]}, parts[1])
    with pytest.raises(ValueError, match="of 5 land cells"):
        cut.forcing(range(15, 16))


def test_no_more_years_than_the_block_and_none_left_out(ground):
    g = ground(5)
    with pytest.raises(ValueError, match="meet every 5"):
        g.forcing(range(6))
    g.forcing(range(2))
    with pytest.raises(ValueError, match="follow each other"):
        g.forcing(range(3, 5))


def test_dealt_years_are_whole_years_of_the_whole_country(monkeypatch):
    """Two squares far apart meet the same recorded year, each as it fell there, and the years' mean is the climate they are laid on."""
    n, rng = 40, np.random.default_rng(1)
    v = {k: rng.normal(size=(n, 2, 12)) if k == "tas" else rng.lognormal(0, 0.2, (n, 2, 12)) for k in ("tas", "pr", "pet")}
    monkeypatch.setattr(exchange, "haduk_years", lambda raw, x, y, dtr, first, last, reach: (np.array([1, 0, 1]), v))
    base = {"tas": np.full((3, 12), 8.0), "pr": np.full((3, 12), 70.0), "pet": np.full((3, 12), 40.0)}
    rows, columns = np.array([5, 900, 6]), np.array([100, 300, 100])
    w = exchange.Dealt(None, rows, columns, None, lambda year: base, 80, seed=2)
    years = [w(y, rows, columns) for y in range(40)]
    assert np.allclose(np.mean([y["pr"] for y in years], 0), 70) and np.allclose(np.mean([y["tas"] for y in years], 0), 8)
    assert np.array_equal(years[7]["pr"][0], years[7]["pr"][2]) and not np.allclose(years[7]["pr"][0], years[7]["pr"][1])
    with pytest.raises(ValueError, match="other cells"):
        w(0, rows + 1, columns)


def test_peat_and_sea_turn_with_the_century_and_the_trees_see_a_bog_grow(monkeypatch, ground):
    """The first square becomes a bog in the second century, the second is drowned by the sea in it; the rest stay as they were."""
    from wold.history.grown import Grown

    n, one = 5, np.ones((5, 1))
    open_ = Places([str(i) for i in range(n)], ["lower_slope"], one, 0.5 * one, 5 * one, 0 * one, np.full((n, 1), "loam"), to_channel=np.full(n, 400.0), slope=0.01 * one, tight=np.ones((n, 1), bool))
    bog, fen = np.zeros((2, n)), np.zeros((2, n))
    bog[1, 0], fen[1, 2] = 1.5, 0.8

    def sea(age):
        return np.where((np.arange(n) == 1) & (age <= 900), 2.0, 0.0)

    slow = Grown(1000, np.array([1000, 900]), bog, fen, open_, sea, np.full(n, 0.5))
    assert [slow.century(y) for y in (0, 99, 100, 199, 200)] == [1000, 1000, 900, 900, 800]
    exchange.fetch().fields["gleyed_share"] = np.full((2, 3), 0.35)
    plain, grown = ground(5), ground(5, grown=slow)
    a, b = ({} for _ in range(2))
    for g, got in ((plain, a), (grown, b)):
        for y in range(80, 120, 5):
            got[y] = g.forcing(range(y, y + 5))
            g.accept(y + 4, crowns(0.5))
    first, last = b[80], b[115]
    np.testing.assert_allclose(first["wetness"], a[80]["wetness"])
    assert first["soil_depth"][0, 0, 0, 2] < 1 and last["soil_depth"][0, 0, 0, 2] == 1.5 and last["soil_depth"][0, 0, 2, 1] == pytest.approx(0.8)
    assert last["water_depth"][-1, 0, 0, 2].mean() < 0.5 < a[115]["water_depth"][-1, 0, 0, 2].mean()
    assert (last["wetness"][:, 0, 1, 1] == 1).all()
    bog = (last["n_avail"][0] < 1e5) & grown.grid.land[..., None]
    assert (first["n_avail"][:, grown.grid.land] == 1e6).all() and np.argwhere(bog.any(-1)).tolist() == [[0, 0]] and bog[0, 0].tolist() == [bool(v) for v in grown.under_bog]
    assert (last["n_avail"][0][bog] == 10).all() and (last["base_status"][0][bog] == np.float32(0.1)).all()
    assert first["gleyed"].shape == first["creg_soil"].shape == first["site_fraction"].shape
    np.testing.assert_allclose(first["gleyed"][:, 0, 0, 2], 0.35)
    np.testing.assert_allclose(first["creg_soil"], 1)
    np.testing.assert_allclose(last["gleyed"][0][bog], 0)
    np.testing.assert_allclose(last["creg_soil"][0][bog], 156.7 / 162)
    rest = grown.grid.land[..., None] & ~bog
    np.testing.assert_array_equal(last["base_status"][0][rest], a[115]["base_status"][0][rest])
    assert "n_avail" not in a[115] and ground(5, grown=slow, nitrogen="high").bog_nitrogen == 30
    wet = ground(5, grown=slow, bog_soil=False)
    for y in range(80, 120, 5):
        f = wet.forcing(range(y, y + 5))
        wet.accept(y + 4, crowns(0.5))
    assert (f["n_avail"][:, wet.grid.land] == 1e6).all() and np.array_equal(f["base_status"][:, wet.grid.land], a[115]["base_status"][:, wet.grid.land]) and np.array_equal(f["water_depth"], last["water_depth"])
    with pytest.raises(ValueError, match="low, middle, high"):
        ground(5, grown=slow, nitrogen="some")
    np.testing.assert_allclose(last["wetness"][:, 1], a[115]["wetness"][:, 1])
    assert np.abs(grown.engine.residual()).max() < 1e-6 and np.abs(grown.mire.residual()).max() < 1e-6


def parted(bog, way=300.0):
    """Peat in five parts of five squares, (centuries, squares, parts), from 1,000 years ago."""
    from wold.history.grown import Grown

    n, one = 5, np.ones((5, 1))
    open_ = Places([str(i) for i in range(n)], ["lower_slope"], one, 0.5 * one, 5 * one, 0 * one, np.full((n, 1), "loam"), to_channel=np.full(n, 400.0), slope=0.01 * one, tight=np.ones((n, 1), bool))
    return Grown(1000, 1000 - 100 * np.arange(len(bog)), bog, np.zeros(bog.shape[:2]), open_, way=np.full((n, 5), way), tan=np.full((n, 5), 0.01))


@pytest.mark.parametrize("by_class", [False, True])
def test_mapped_bog_has_the_same_base_status_as_grown_bog(ground, monkeypatch, by_class):
    read = exchange.read_cells
    bog = np.arange(5) == 0
    marked = bog[:, None] & [False, False, True] if by_class else bog

    def mapped(*args, **kwargs):
        p, fields = read(*args, **kwargs)
        return dataclasses.replace(p, bog=marked, fen=np.arange(5) == 1), fields

    monkeypatch.setattr(exchange, "read_cells", mapped)
    history = dataclasses.replace(parted(np.zeros((1, 5, 5))), bog=bog[None].astype(float), way=None, tan=None)
    grown = ground(1, grown=history).forcing(range(1))["base_status"][0]
    today = ground(1)
    out = today.forcing(range(1))
    assert "gleyed" not in out
    np.testing.assert_allclose(out["creg_soil"][0, 0, 0], [1, 1, 156.7 / 162])
    base = out["base_status"][0]
    raw = ground(1, bog_soil=False).forcing(range(1))["base_status"][0]
    np.testing.assert_array_equal(raw, np.float32(0.4))
    assert base[0, 0, 2] == grown[0, 0, 2] == np.float32(0.1)
    expected = raw.copy()
    expected[0, 0, 2] = exchange.PEAT_BASE
    np.testing.assert_array_equal(base[0, 0], grown[0, 0])
    np.testing.assert_array_equal(base, expected)


def test_bog_takes_its_parts_of_the_slopes_and_no_other_ground(ground):
    bog = np.zeros((1, 5, 5))
    for n in range(5):
        bog[0, n, : n + 1] = 1.0 + np.arange(n + 1)[::-1] / 10
    plain, g = ground(1), ground(1, grown=parted(bog))
    was, f = plain.forcing(range(1))["site_fraction"][0], g.forcing(range(1))
    now = f["site_fraction"][0]
    assert g.classes[-1].name == "bog" and [c.name for c in g.classes[:-1]] == [c.name for c in plain.classes]
    np.testing.assert_allclose(now.sum(-1), 1, atol=1e-6)
    np.testing.assert_array_equal(now[..., :-1][..., ~g.under_bog], was[..., ~g.under_bog])
    y, x = g.at
    slopes = was[y, x][:, g.under_bog].sum(1)
    np.testing.assert_allclose(now[y, x, -1], slopes * np.arange(1, 6) / 5, atol=1e-6)
    np.testing.assert_allclose(now[y, x][:, :-1][:, g.under_bog], was[y, x][:, g.under_bog] * (1 - np.arange(1, 6) / 5)[:, None], atol=1e-6)
    np.testing.assert_allclose(f["soil_depth"][0][y, x, -1], [1.0, 1.0, 1.1, 1.1, 1.2])  # the middle wet part, the drier of two
    assert (f["n_avail"][0][y, x, -1] == 10).all() and (f["n_avail"][0][y, x, :-1] == 1e6).all()
    assert all(v.shape[-1 if v.ndim == 4 else 3] == len(g.classes) for k, v in f.items() if k in ("water_depth", "aet_pet_tm", "wetness", "flood_days", "scour", "base_status"))
    g.accept(0, {"crown_cover": np.full((*g.grid.shape, len(g.classes)), 0.5)})
    g.forcing(range(1, 2))


def test_no_peat_in_any_part_is_no_bog(ground):
    a, b = ground(1).forcing(range(1)), ground(1, grown=parted(np.zeros((1, 5, 5)))).forcing(range(1))
    assert (b["site_fraction"][..., -1] == 0).all()
    for k in ("site_fraction", "wetness", "water_depth", "moisture"):
        np.testing.assert_allclose(b[k] if k == "moisture" else np.delete(b[k], -1, 3 if k != "water_depth" else 3), a[k], rtol=1e-5)


@pytest.mark.parametrize(("tan", "peat"), [(0.01, 1.5), (0.1, 0.3), (0.3, 0.12)])
def test_the_class_has_the_water_a_whole_square_of_its_middle_part_would_have(ground, tan, peat):
    from dataclasses import replace

    ways = np.array([30.0, 60, 300, 700, 1500])
    new = replace(parted(np.full((1, 5, 5), peat)), way=np.tile(ways, (5, 1)), tan=np.full((5, 5), tan))
    level = {}
    for way in (30.0, 300.0):
        old = replace(new, bog=new.bog[..., 0], way=None, tan=None, open=replace(new.open, to_channel=np.full(5, way), slope=np.full((5, 1), tan)))
        a, b = ground(1, grown=old), ground(1, grown=new)
        for y in range(30):
            f, q = (g.forcing(range(y, y + 1)) for g in (a, b))
            for g in (a, b):
                g.accept(y, {"crown_cover": np.full((*g.grid.shape, len(g.classes)), 0.5)})
        r, c = np.nonzero(q["site_fraction"][0][..., -1] > 0)
        h = np.flatnonzero(f["n_avail"][0, r[0], c[0]] < 1e5)[0]
        level[way] = f["water_depth"][0, r, c, h]
        if way == 300:  # the third of five
            for k in ("water_depth", "wetness", "aet_pet_tm", "soil_depth", "base_status", "n_avail"):
                np.testing.assert_allclose(q[k][0, r, c, -1], f[k][0, r, c, h], rtol=1e-5)
    assert tan < 0.1 or not np.allclose(level[30.0], level[300.0], rtol=1e-2)


def test_peat_grown_in_parts_is_read_for_the_squares_it_covers(ground, tmp_path, monkeypatch):
    from dataclasses import replace

    from wold.history.grown import Grown

    n, one = 4, np.ones((4, 1))
    at = np.array([[1, 1], [1, 2], [2, 1], [2, 2]])
    p = {"p_area": one, "p_soil_depth": 0.5 * one, "p_height": 5 * one, "p_wetness": 0 * one, "p_texture": np.full((n, 1), "loam"), "p_to_channel": np.arange(n) * 100.0, "p_slope": 0.01 * one, "p_tight": one > 0}
    np.savez(tmp_path / "in.npz", at=at, **p)
    bog = np.random.default_rng(1).random((2, 2, 5))
    run = {"at": at[[3, 1]], "age": np.array([200, 100]), "bog": bog, "fen": np.array([[0, 50], [0, 80]]), "way": np.full((2, 5), [[3.0], [1.0]]), "tan": np.full((2, 5), 0.1)}
    for label in ({}, {"label": " "}):
        np.savez(tmp_path / "run.npz", **run, **label)
        with pytest.raises(ValueError, match="no label"):
            Grown.read(tmp_path / "in.npz", tmp_path / "run.npz", [2], [2], 200)
    np.savez(tmp_path / "run.npz", **run, label="too late, by far")
    with pytest.raises(ValueError, match="1 of 2 squares"):
        Grown.read(tmp_path / "in.npz", tmp_path / "run.npz", [1, 1], [2, 1], 200)
    g = Grown.read(tmp_path / "in.npz", tmp_path / "run.npz", [2, 1, 1], [2, 2, 1], 200, bare=True)
    np.testing.assert_array_equal(g.bog, np.stack([bog[:, 0], bog[:, 1], 0 * bog[:, 0]], 1))
    assert g.way[:2, 0].tolist() == [3, 1] and g.fen[1].tolist() == [0, 0.8, 0] and g.open.to_channel[:2].tolist() == [300, 100]
    whole = Grown(200, g.age, g.bog[..., 0], g.fen, g.open)
    assert whole.in_parts().bog.shape == (2, 3, 5) and whole.in_parts().way[0].tolist() == [300.0] * 5
    with pytest.raises(ValueError, match="already"):
        g.in_parts()
    its = Grown.read(tmp_path / "in.npz", tmp_path / "run.npz", [2, 1, 1, 1, 1], [2, 2, 1, 1, 1], 200, bare=True)
    monkeypatch.setattr(exchange, "mark", lambda x: "store" if isinstance(x, Path) else mark(x))
    save(tmp_path / "run.json", ground(1, grown=its).settings())
    assert read(tmp_path / "run.json")["given"]["grown"]["label"] == "too late, by far"
    assert "label" not in ground(1, grown=replace(its, label=None)).settings()["given"]["grown"]


def test_the_still_fields_are_there_before_the_first_year(ground):
    plain, g = ground(1).static(), ground(1, grown=parted(np.ones((1, 5, 5)))).static()
    assert all(np.array_equal(plain[k], g[k]) for k in plain)


def test_a_run_kept_before_bog_had_parts_knows_its_ground_again():
    from dataclasses import replace

    whole = replace(parted(np.ones((1, 5, 5))), bog=np.ones((1, 5)), way=None, tan=None)
    assert exchange.mark(whole) == "a7d745d3149acb55"
    assert exchange.mark(parted(np.ones((1, 5, 5)))) != "a7d745d3149acb55"


def test_a_part_of_bog_does_not_come_and_go():
    from wold.history.grown import lasting

    peat = np.array([0.0, 0.09, 0.11, 0.09, 0.02, 0.005, 0.05, 0.1])[:, None]
    assert lasting(peat, 0.1)[:, 0].tolist() == [False, False, True, True, True, False, False, True]


def test_the_years_not_worked_are_the_worked_ones_again(ground):
    g, whole = ground(10, worked=20), ground(10)
    a, b = ([x.forcing(range(y, y + 10)) for y in range(0, 120, 10)] for x in (g, whole))
    for k in a[0]:
        np.testing.assert_array_equal(a[1][k], b[1][k])
        np.testing.assert_array_equal(a[9][k], a[1][k])
        np.testing.assert_array_equal(a[8][k], a[0][k])
    assert g.kept_of == 1 and len(g.kept) == 20
    h = ground(10, held=2)
    c = [h.forcing(range(y, y + 10)) for y in range(0, 200, 10)]
    for k in c[0]:
        np.testing.assert_array_equal(c[3][k], b[3][k])
        np.testing.assert_array_equal(c[13][k], c[3][k])
    assert h.kept_of == 0 and len(h.kept) == 100
    with pytest.raises(ValueError, match="1 to 100"):
        ground(1, worked=0)


def test_a_square_turns_to_water_in_the_century_the_sea_takes_it(ground):
    from wold.history.coast import Coast
    from wold.history.grown import Grown

    one = np.ones((5, 1))
    open_ = Places(list("abcde"), ["lower_slope"], one, 0.5 * one, 5 * one, 0 * one, np.full((5, 1), "loam"), to_channel=np.full(5, 400.0), slope=0.01 * one, tight=np.ones((5, 1), bool))
    height = np.full((8, 9), 50.0)
    height[:, 0], height[2, :3], height[2, 4] = -90, -3, -3  # the last lies as low, but the sea cannot reach it
    level = np.repeat([[0.0], [-10.0]], 72, 1).reshape(2, 8, 9)[[0] + [1] * 13]
    grown = Grown(1000, np.array([1000]), np.zeros((1, 5)), np.zeros((1, 5)), open_)
    g = ground(1, grown=grown, coast=Coast(height, level, height > 0))
    water = []
    for year in (0, 800):
        g._turn(year)
        water.append(g.slow["site_fraction"][..., 0])
    assert water[0][0, 0] < 1 and water[1][0, 0] == 1
    assert np.array_equal(water[0].ravel()[1:], water[1].ravel()[1:])
    with pytest.raises(ValueError, match="needs `grown`"):
        ground(1, coast=Coast(height, level, height > 0))


def test_the_average_climate_moves_once_a_century(monkeypatch):
    asked = []
    monkeypatch.setattr(exchange, "box", lambda *a: lambda age: asked.append(age) or {"tas": np.full((2, 3, 12), age / 100)})
    base = exchange.aged("store", None, (np.array([0, 1]), np.array([2, 0])), 9000)
    assert [base(y)["tas"][0, 0] for y in (0, 99, 100, 101)] == [90, 90, 89, 89] and asked == [9000, 8900] and base(0)["tas"].shape == (2, 12)


def test_storms_differ_each_year_and_change_nothing_else(ground):
    calm, blown = ground(5), ground(5, storms=3, worked=2)
    b = blown.forcing(range(5))
    assert "gust" not in calm.forcing(range(5)) and b["gust"].shape == b["gust_50"].shape == (5, 2, 3, 3)
    assert len(np.unique(b["gust"][:, 0, 0, 1])) == 5 and (np.ptp(b["gust_50"], 0) == 0).all()  # though two years' water stand for all five
    assert (b["gust"][:, 0, :, 2] > b["gust"][:, 0, :, 1]).all() and b["gust"][:, 1, 2].max() == 0  # the hill blows harder; no gust at sea
    again = ground(1, storms=3)
    assert np.array_equal(np.concatenate([again.forcing(range(y, y + 1))["gust"] for y in range(5)]), b["gust"])
    still = ground(5, worked=2).forcing(range(5))
    assert all(np.array_equal(v, b[k]) for k, v in still.items())


def test_a_shaped_50_year_gust_comes_when_asked_for_and_changes_nothing_else(ground):
    plain, shaped = ground(1, storms=3), ground(1, storms=3, gust_rise=1.10, gust_shelter=0.15)
    p, s = plain.forcing(range(1)), shaped.forcing(range(1))
    for key in ("gust_50", "gust"):
        expected = p[key] * (1.10 / 1.04)
        expected[:, 0, 0, 1] *= 1 - 0.15 / 1.566  # capped loss of mean wind in the hollow
        assert p[key][0, 0, 0, 1] > 0
        assert np.allclose(s[key], expected)
    assert all(np.array_equal(v, s[k]) for k, v in p.items() if k not in ("gust", "gust_50"))
    assert shaped._how["gust_rise"] == 1.10 and shaped._how["gust_shelter"] == 0.15 and "gust_rise" not in plain._how and "gust_shelter" not in plain._how
    with pytest.raises(ValueError, match="give `storms`"):
        ground(1, gust_rise=1.10)
    with pytest.raises(ValueError, match="above none"):
        ground(1, storms=3, gust_rise=0.0)
    with pytest.raises(ValueError, match="a fraction"):
        ground(1, storms=3, gust_shelter=1.5)


def test_even_shake_reaches_the_gusts_of_a_ground(ground):
    plain, even = ground(1, storms=3), ground(1, storms=3, gust_shake_wind=24.0)
    p, s = plain.forcing(range(1)), even.forcing(range(1))
    land = p["gust_50"] > 0
    step = (s["gust_50"] - p["gust_50"])[land]  # the same for hill and valley of one square
    assert np.abs(step).min() > 0 and np.allclose(s["gust"][land] / p["gust"][land], s["gust_50"][land] / p["gust_50"][land])
    assert even._how["gust_shake_wind"] == 24.0 and "gust_shake_wind" not in plain._how
    with pytest.raises(ValueError, match="give `storms`"):
        ground(1, gust_shake_wind=24.0)


def test_sunshine_comes_when_asked_for_and_changes_nothing_else(ground):
    dull, sunny = ground(5).forcing(range(5)), ground(5, sunshine=True)
    f = sunny.forcing(range(5))
    assert "rsds" not in dull and f["rsds"].shape == (5, 2, 3) and f["rsds_month"].shape == (5, 2, 3, 12)
    assert np.allclose(f["rsds"][:, 0, 0], np.average(np.arange(12), weights=[31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])) and f["rsds"][:, 1, 2].max() == 0
    assert np.array_equal(f["rsds_month"][3, 1, 1], np.arange(12)) and all(np.array_equal(v, f[k]) for k, v in dull.items())
    assert sunny._how["sunshine"] and "sunshine" not in ground(5)._how  # a run kept before knows its ground again


def test_one_square_may_stand_for_its_neighbours(ground):
    whole, thin = ground(5), ground(5, every=2)
    assert thin.grid.shape == (1, 1) and thin.grid.cell_m == 2000 and [v.tolist() for v in thin.squares] == [[3], [3]] and thin.grid.global_cells().item() == 1 * 4 + 1
    a, b = whole.forcing(range(5)), thin.forcing(range(5))
    assert all(np.array_equal(a[k][:, 1:, 1:2], v) for k, v in b.items())  # the very square, and no mean
    assert thin._how["every"] == 2 and "every" not in whole._how
    with pytest.raises(ValueError, match="multiple"):
        ground(5, every=4)


def test_grown_bogs_use_the_rock_of_their_own_squares(ground, monkeypatch):
    read = exchange.read_cells

    def rocks(*args, **kwargs):
        places, fields = read(*args, **kwargs)
        return dataclasses.replace(places, rock=["chalk", "limestone", "chalk", "sandstone", "chalk"]), fields

    monkeypatch.setattr(exchange, "read_cells", rocks)
    monkeypatch.setattr(exchange, "manifest_mark", lambda store: "store")
    bog = np.zeros((1, 5, 5))
    bog[:, [1, 3]] = 1
    peat = parted(bog)
    run = ground(1, grown=peat, rock_table=True, bog=False)
    for g in (run, exchange.MapGround.again(run.settings(), weather=run.weather, grown=peat)):
        g.forcing(range(1))
        assert g.engine.rock_table and g.mire.rock_table
        assert not g.mire.bog
        assert g.mire.places.rock == ["limestone", "sandstone"]
        np.testing.assert_array_equal(g.mire._recession, g.engine._recession[..., [1, 3]])


def test_grown_bog_uses_the_runs_slope_and_snowmelt_even_after_restart(ground, tmp_path, monkeypatch):
    monkeypatch.setattr(exchange, "manifest_mark", lambda store: "store")
    peat = parted(np.ones((1, 5, 5)), way=200.0)
    peat.tan.fill(0.08)

    def weather(year, r, c):
        return {"tas": np.tile([-3, -2, -1, 2, 5, 9, 10, 10, 9, 8, 7, 6], (len(r), 1)), "pr": np.full((len(r), 12), 2200 / 12), "pet": np.full((len(r), 12), 55.0)}

    def make(**options):
        return exchange.MapGround("store", (2000, 4000, 5000, 6000), weather=weather, grown=peat, cover="forest", free_steps=2, **options)

    def bog_depth(g):
        return g.forcing(range(1))["water_depth"][0, 0, 0, -1, 3:9].mean()

    run = make(double_slope=True, melt="forclim")
    depth = bog_depth(run)
    assert depth != pytest.approx(bog_depth(make(melt="forclim")))
    assert depth != pytest.approx(bog_depth(make(double_slope=True)))
    run.accept(0, {"crown_cover": np.zeros((2, 3, 4))})
    run.save(tmp_path / "water", 1)
    resumed = exchange.MapGround.again(run.settings(), weather=weather, grown=peat)
    assert resumed.load(tmp_path / "water") == 1
    plain, arrays = run._remembered(1)
    del plain["mire_options"]
    exchange.write_memory(tmp_path / "old", run.settings(), 1, plain, arrays)
    with pytest.warns(UserWarning, match="older runs ignored engine options"):
        assert make(double_slope=True, melt="forclim").load(tmp_path / "old") == 1
    for g in (run, resumed):
        assert g.mire.double_slope and g.mire.melt == "forclim"
        assert g.mire.cover == "grass" and g.mire.free_steps == 1
    np.testing.assert_array_equal(run.forcing(range(1, 2))["water_depth"], resumed.forcing(range(1, 2))["water_depth"])
    # Dedicated slow bog store (bog_baseflow_days) round-trips bit-exact through save/load
    bf = make(side_passes=True, bog_baseflow=0.226, bog_baseflow_days=122.0)
    bf.forcing(range(1))
    bf.accept(0, {"crown_cover": np.zeros((2, 3, 4))})
    assert bf.mire.state["bog_slow"].max() > 0.0
    bf.save(tmp_path / "bf_water", 1)
    bf2 = exchange.MapGround.again(bf.settings(), weather=weather, grown=peat)
    assert bf2.load(tmp_path / "bf_water") == 1
    np.testing.assert_array_equal(bf.mire.state["bog_slow"], bf2.mire.state["bog_slow"])
    bf.forcing(range(1, 2))
    bf2.forcing(range(1, 2))
    np.testing.assert_array_equal(bf.mire.sent, bf2.mire.sent)
    assert np.abs(bf.mire.residual()).max() < 1e-7 and np.abs(bf2.mire.residual()).max() < 1e-7


def test_a_run_is_set_up_again_from_its_settings(ground, tmp_path, monkeypatch):
    monkeypatch.setattr(exchange, "mark", lambda x: "store" if isinstance(x, Path) else mark(x))
    a = ground(5, water_steps=2, storms=4, fen=False)
    save(tmp_path / "run.json", a.settings())
    kept = read(tmp_path / "run.json")
    b = exchange.MapGround.again(kept, weather=a.weather)
    assert b.settings() == a.settings() and kept["how"] == {"bounds": [2000, 4000, 5000, 6000], "block": 5, "water_steps": 2, "worked": 100, "held": 1, "storms": 4, "nitrogen": "middle", "fen": False}
    x, y = a.forcing(range(5)), b.forcing(range(5))
    assert all(np.array_equal(x[k], y[k]) for k in x)
    with pytest.raises(ValueError, match="see to weather"):
        exchange.MapGround.again(kept)
    monkeypatch.setattr(exchange, "mark", lambda x: "another")
    with pytest.raises(ValueError, match="not what the run had: store"):
        exchange.MapGround.again(kept, weather=a.weather)


def test_by_the_shore_the_sea_holds_water_up_and_follows_the_century(monkeypatch, ground, tmp_path):
    from dataclasses import replace

    from wold.history.grown import Grown
    from wold.rivernet import Net, lots

    n, read, down = 5, exchange.read_cells, np.full(5, -1)
    monkeypatch.setattr(exchange, "read_cells", lambda *a, **k: (lambda p, f: (replace(p, sea=np.where(np.arange(n) == 1, -0.2, np.nan)), f))(*read(*a, **k)))
    monkeypatch.setattr(exchange, "net", lambda *a: Net(down, *lots(down), np.zeros((n, 12)), np.zeros(n, bool)))
    lines = tmp_path / "lines.npz"
    np.savez(lines, cell=[0], down=[0], area_km2=[0], flow=[0])
    dry = lambda y, r, c: {"tas": np.full((len(r), 12), 9.0), "pr": np.full((len(r), 12), 10.0), "pet": np.full((len(r), 12), 90.0)}  # noqa: E731

    def level(year=0, **more):
        """The slope's depth to water at the end, by square, and the ground itself."""
        g = ground(5, rivers=lines, **more)
        g.weather = dry
        for y in range(year, year + 40, 5):
            g.forcing(range(y, y + 5))
            g.accept(y + 4, crowns(1.0))
        assert np.abs(g.engine.residual()).max() < 1e-6
        return g.levels[-1][:, 2, -1], g

    (free, _), (held, g) = level(shore=False), level()
    assert g._how["shore"]
    assert held[1] < 9.25 < free[1] - 0.2 and np.array_equal(np.delete(held, 1), np.delete(free, 1))
    one = np.ones((n, 1))
    open_ = Places([str(i) for i in range(n)], ["lower_slope"], one, 0.5 * one, 5 * one, 0 * one, np.full((n, 1), "loam"), to_channel=np.full(n, 400.0), slope=0.01 * one, tight=np.ones((n, 1), bool))
    monkeypatch.setattr(exchange, "read_cells", lambda *a, **k: (lambda p, f: (p, f | {"elevation": (p.area * p.height).sum(-1) + 0.1, "land_fraction": np.ones(n)}))(*read(*a, **k)))  # streams 0.1 m over the sea

    class Sea:
        def __call__(self, age):
            return np.where((np.arange(n) == 2) & (age <= 900), 0.9, 0.0)

        def rise(self, age):
            return 0.5 if age <= 900 else -3.0

    grown = Grown(1000, np.array([1000, 900]), np.zeros((2, n)), np.zeros((2, n)), open_, Sea(), np.full(n, 0.5))
    (early, _), (late, g) = level(grown=grown, shore=True), level(100, grown=grown, shore=True)
    np.testing.assert_allclose(early[1], free[1])
    assert late[2] < 8.7 < early[2] and np.nan_to_num(g.engine.places.sea) == pytest.approx([0, 0, 0.4, 0, 0])
    assert g._how["shore"] and "shore" not in level(shore=False)[1]._how and "shore" not in level(grown=grown)[1]._how
    with pytest.raises(ValueError, match="needs `rivers`"):
        ground(5, shore=True)


def test_a_map_run_may_ask_for_evaporation_by_the_sun(monkeypatch):
    """The past's changes multiply whichever evaporation today has; to squares that the sun's grids miss it is carried, and where it cannot be, the run says so."""
    from wold.history import climate

    grid = Grid("EPSG:27700", 1000.0, 0, 0, 2000, 1000)
    tile = types.SimpleNamespace(grid=grid, fields={"elevation": np.zeros((1, 2)), "tas": np.ones((1, 2, 12)), "pr": np.ones((1, 2, 12)), "pet": np.full((1, 2, 12), 50.0)})
    by_sun = np.full((1, 2, 12), 40.0)
    by_sun[0, 1] = np.nan
    monkeypatch.setattr(climate, "fetch", lambda *a: tile)
    full = by_sun.copy()
    full[0, 1] = 30.0
    monkeypatch.setattr(climate, "load_manifest", lambda *a: {"bounds": climate.BRITAIN})
    monkeypatch.setattr("wold.sources.climate.sunny", lambda raw, g, z, carry=None, want=None: (by_sun if carry is None else full).copy())
    monkeypatch.setattr(climate, "lattice", lambda *a: (0, 1, 2))
    monkeypatch.setattr(climate, "_between", lambda v, age: v)
    monkeypatch.setattr(climate, "_spread", lambda v, x, y, low: np.full((12, len(x)), [0.0, 1.0, 0.9][v]))
    at = lambda how: climate.box("a store", (0, 0, 2000, 1000), object(), evaporation=how)(3000)["pet"]  # noqa: E731
    assert np.allclose(at("warmth"), 45) and np.allclose(at("sun")[0, 0], 36) and np.allclose(at("sun")[0, 1], 27)
    with pytest.raises(ValueError, match="evaporation"):
        climate.box("a store", (0, 0, 2000, 1000), object(), evaporation="hargreaves")
    full[0, 1] = np.nan
    with pytest.raises(ValueError, match="1 of 2 land cells"):
        at("sun")


def test_sweet_ground_goes_with_the_century_and_a_bog_has_none(tmp_path, ground):
    share = np.zeros((2, 8, 9), "f4")
    share[0], share[1] = 0.2, 0.6
    np.savez(tmp_path / "sweet.npz", age=[0, 1000], sweet_share=share)
    today = ground(1, sweet=tmp_path / "sweet.npz").forcing(range(1))["sweet_share"][0]
    assert today[0, 0].tolist() == pytest.approx([0.0, 0.2, 0.2]) and (today[1, 2] == 0).all()
    assert "sweet_share" not in ground(1).forcing(range(1))
    bog = np.zeros((1, 5, 5))
    bog[0, 0] = 1.0
    old = ground(1, sweet=tmp_path / "sweet.npz", grown=parted(bog)).forcing(range(1))["sweet_share"][0]
    assert old[0, 0, -1] == 0 and 0.2 <= old[0, 0, 1] <= 0.6


def test_a_run_refuses_peat_grown_on_another_evaporation(ground, tmp_path):
    from dataclasses import replace

    from wold.history.grown import Grown

    peat = parted(np.ones((1, 5, 5)))
    ground(1, grown=replace(peat, evaporation="sun"))  # of a caller's own weather nothing is known
    known = lambda by: type("Known", (), {"evaporation": by, "__call__": lambda self, y, r, c: None})()  # noqa: E731
    exchange.MapGround("store", (2000, 4000, 5000, 6000), weather=known("sun"), grown=replace(peat, evaporation="sun"))
    for by, its in (("sun", None), ("warmth", "sun")):
        with pytest.raises(ValueError, match="evaporation"):
            exchange.MapGround("store", (2000, 4000, 5000, 6000), weather=known(by), grown=replace(peat, evaporation=its))
    at, one = np.array([[1, 1]]), np.ones((1, 1))
    p = {"p_area": one, "p_soil_depth": one, "p_height": one, "p_wetness": one, "p_texture": np.full((1, 1), "loam"), "p_to_channel": np.ones(1), "p_slope": one, "p_tight": one > 0}
    np.savez(tmp_path / "in.npz", at=at, **p)
    for more, by in (({}, None), ({"arms": ["warmth"]}, None), ({"arms": ["sun"]}, "sun"), ({"evaporation": "sun"}, "sun")):
        np.savez(tmp_path / "run.npz", at=at, age=[100], bog=np.zeros((1, 1, 1)), fen=np.zeros((1, 1, 1)), **more)
        assert Grown.read(tmp_path / "in.npz", tmp_path / "run.npz", [1], [1], 100).evaporation == by


def _by(ground, by, beside=None, beside_by="warmth", grown_by=None, **more):
    """A ground under weather that says which evaporation it has, and which it brings beside for peat."""
    from dataclasses import replace

    class Known:
        evaporation, peat_evaporation = by, beside and beside_by

        def __call__(self, y, r, c):
            w = plain.weather(y % 120, r, c)
            took = {"warmth": 1.0, "sun": 0.7}
            return w | {"pet": w["pet"] * took[by]} | ({"pet_peat": w["pet"] * took[beside_by]} if beside else {})

    plain = ground(1)
    peat = np.zeros((3, 5, 5))
    peat[:, 0, :2], peat[1:, 2], peat[:, 3, :4] = 0.6, 1.2, 0.3
    return exchange.MapGround("store", (2000, 4000, 5000, 6000), weather=Known(), grown=replace(parted(peat), evaporation=grown_by), **more)


def _years(g, years):
    got = []
    for y in years:
        got.append({k: v.copy() for k, v in g.forcing(range(y, y + 1)).items()})
        g.accept(y, {"crown_cover": np.random.default_rng(y).random((*g.grid.shape, len(g.classes)))})
    return got


def _alike(a, b, but=()):
    return all(np.array_equal(x[k], y[k], equal_nan=True) for x, y in zip(a, b, strict=True) for k in x.keys() | y.keys() if k not in but)


def test_peat_may_keep_its_own_evaporation_and_the_rest_take_the_weathers(ground):
    """The bog's class is to the bit that of a run by warmth, every other class that of a run by the sun."""
    years, how = range(130), {"yearly_level": True}  # else a new bog's level holds some of the slope's from before
    warm, mix = _years(_by(ground, "warmth", **how), years), _years(g := _by(ground, "sun", beside=True, peat_evaporation="own", **how), years)
    sun = _years(_by(ground, "sun", grown_by="sun", **how), years)
    assert g.pet_form == "sun" and g._how["peat_evaporation"] == "own"
    by_class = ("water_depth", "aet_pet_tm", "wetness")
    for w, m, s in zip(warm, mix, sun, strict=True):
        assert m.keys() == s.keys()
        bog = m["site_fraction"][0, ..., -1] > 0  # elsewhere the class has no ground
        for k in by_class:
            np.testing.assert_array_equal(m[k][0][bog][:, -1], w[k][0][bog][:, -1])
            np.testing.assert_array_equal(m[k][0][:, :, :-1], s[k][0][:, :, :-1])
        assert all(np.array_equal(m[k], s[k]) for k in m if k not in (*by_class, "moisture"))
    on = mix[-1]["site_fraction"][0, ..., -1] > 0
    assert np.abs(mix[-1]["water_depth"] - sun[-1]["water_depth"])[0][on][:, -1].max() > 1e-3
    for _, e in g._engines():
        assert np.abs(e.residual()).max() < 1e-7


def test_peat_that_keeps_its_own_is_as_before_where_both_are_one(ground):
    years = range(12)
    asked, plain, beside = (_by(ground, "warmth", **k) for k in ({"peat_evaporation": "own"}, {}, {"beside": True, "beside_by": "sun"}))
    a, b, c = (_years(g, years) for g in (asked, plain, beside))
    assert _alike(a, b) and _alike(b, c) and "peat_evaporation" not in plain._how  # what a weather brings beside is not used unasked


def test_peat_keeps_its_own_only_where_the_weather_brings_it(ground):
    with pytest.raises(ValueError, match="the peat was grown on evaporation by warmth, and the weather has it by sun.*own"):
        _by(ground, "sun", beside=True)
    for more in ({}, {"beside": True, "beside_by": "sun"}):
        with pytest.raises(ValueError, match="brings none by warmth"):
            _by(ground, "sun", peat_evaporation="own", **more)
    with pytest.raises(ValueError, match="brings none by sun"):
        ground(1, grown=dataclasses.replace(parted(np.ones((1, 5, 5))), evaporation="sun"), peat_evaporation="own")  # nothing is known of a caller's own weather
    with pytest.raises(ValueError, match="needs `grown`"):
        ground(1, peat_evaporation="own")
    with pytest.raises(ValueError, match="not 'sun'"):
        _by(ground, "sun", beside=True, peat_evaporation="sun")


def test_water_kept_with_peat_on_its_own_goes_on_and_is_refused_elsewhere(ground, tmp_path, monkeypatch):
    monkeypatch.setattr(exchange, "manifest_mark", lambda v: "x")
    make = lambda: _by(ground, "sun", beside=True, peat_evaporation="own")  # noqa: E731
    whole = make()
    _years(whole, range(5))
    whole.save(tmp_path / "own", 5)
    again = make()
    assert again.load(tmp_path / "own") == 5
    assert _alike(_years(whole, range(5, 12)), _years(again, range(5, 12)))
    plain = _by(ground, "warmth")
    with pytest.raises(ValueError, match="how.peat_evaporation"):
        plain.load(tmp_path / "own")
    _years(plain, range(5))
    plain.save(tmp_path / "plain", 5)
    with pytest.raises(ValueError, match="how.peat_evaporation"):
        make().load(tmp_path / "plain")


def test_weather_brings_evaporation_beside_for_the_peat(monkeypatch):
    """The past's changes and the years' swing move it as they move the weather's own."""
    level = {"warmth": 50.0, "sun": 40.0}
    monkeypatch.setattr(exchange, "box", lambda store, bounds, raw, model, by: lambda age: {k: np.full((1, 2, 12), v) for k, v in (("tas", 9.0), ("pr", 80.0), ("pet", level[by] * (1 + age / 10000)))})
    at = np.array([0, 0]), np.array([0, 1])
    base = exchange.aged("store", None, at, 1000, evaporation="sun", peat_evaporation="warmth")
    alone = {by: exchange.aged("store", None, at, 1000, evaporation=by) for by in level}
    assert (base.evaporation, base.peat_evaporation) == ("sun", "warmth") and alone["sun"].peat_evaporation is None
    assert "pet_peat" not in alone["sun"](0) and "pet_peat" not in exchange.aged("store", None, at, 1000, evaporation="sun", peat_evaporation="sun")(0)
    v = {k: np.random.default_rng(1).lognormal(0, 0.3, (40, 2, 12)) for k in ("tas", "pr", "pet")}
    monkeypatch.setattr(exchange, "haduk_years", lambda *a: (np.array([0, 1]), v))
    deal = lambda b: exchange.Dealt(None, *at, None, b, 200, seed=2)  # noqa: E731
    both, sun, warm = deal(base), deal(alone["sun"]), deal(alone["warmth"])
    assert both.peat_evaporation == "warmth"
    for year in (0, 150):
        w = both(year, *at)
        np.testing.assert_array_equal(w.pop("pet_peat"), warm(year, *at)["pet"])
        assert w.keys() == sun(year, *at).keys() and all(np.array_equal(w[k], x) for k, x in sun(year, *at).items())


def test_roots_draw_on_bare_chalk_and_on_nothing_else(ground, monkeypatch):
    whole, fetched = exchange.read_cells, exchange.fetch().fields
    fetched["superficial_class"] = np.array([[0, 1, 0], [0, 0, 0]])
    monkeypatch.setattr(exchange, "read_cells", lambda *a, **k: (lambda p, f: (exchange.replace(p, rock=["chalk", "chalk", "mudstone_shale", "chalk", "limestone"]), f))(*whole(*a, **k)))
    g = ground(1, deep=True)
    assert (g.engine._free > 0).tolist() == [[False, False, on] for on in (True, False, False, True, False)] and g._how["deep"] and "deep" not in ground(1)._how
    assert np.array_equal(ground(1).engine.cap[1], g.engine.cap[1]) and g.engine.cap[0, 2] == 370


def test_clay_and_sand_have_two_ends_and_two_covers(ground, monkeypatch):
    whole, fetched = exchange.read_cells, exchange.fetch().fields
    fetched["superficial_class"], fetched["drift_unit"] = np.array([[0, 0, 1], [0, 2, 0]]), np.array([[0, 0, exchange.DRIFT_UNITS.index("clayey_till")], [0, 2, 0]])
    fetched["rock_unit"] = np.full((2, 3), exchange.ROCK_UNITS.index("older_hard_rock"))
    fetched["rock_unit"][0, 1] = exchange.ROCK_UNITS.index("soft_clay")
    monkeypatch.setattr(exchange, "read_cells", lambda *a, **k: (lambda p, f: (exchange.replace(p, rock=["chalk"] + ["mudstone_shale"] * 4), f))(*whole(*a, **k)))
    g = ground(1, deep="high")
    assert g.engine.cap[:, 2].tolist() == [370, 290, 290, 90, 180]
    g.engine.accept(np.ones((1, 5, 3)))
    assert g.engine.cap[:, 2].tolist() == [370, 360, 360, 90, 270] and g._how["deep"] == "high"
    with pytest.raises(ValueError, match="low, high"):
        ground(1, deep="middle")


def test_the_yearly_level_is_the_one_the_mean_is_made_of(ground):
    mean, own = ground(12), ground(12, yearly_level=True)
    a, b = (g.forcing(range(12)) for g in (mean, own))
    land = own.grid.land
    np.testing.assert_allclose(a["water_depth"][11], b["water_depth"][2:12].mean(0), rtol=1e-4)
    assert np.ptp(b["water_depth"][:, land], 0).max() > np.ptp(a["water_depth"][:, land], 0).max()
    assert (b["water_depth_years"] == land).all() and set(b) - set(a) == {"water_depth_years"} and all(np.array_equal(a[k], b[k]) for k in a if k != "water_depth")
    assert own._how["yearly_level"] and "yearly_level" not in mean._how


def test_squares_may_be_named_one_by_one(ground, monkeypatch):
    """Two rows of land and an empty cell, in an order of the caller's: each cell is its very square of the map."""
    monkeypatch.setattr(exchange, "mark", lambda x: "store" if isinstance(x, Path) else mark(x))
    whole = ground(5)
    named = np.array([[[3, 4], [2, 2]], [[-1, -1], [2, 3]]])
    own = ground(5, squares=named, square_m=4000.0)
    a, b = whole.forcing(range(5)), own.forcing(range(5))
    assert own.grid.shape == (2, 2) and own.grid.cell_m == 4000 and own.grid.land.tolist() == [[False, True], [False, True]]  # (3, 4) is sea
    for k, v in b.items():
        assert np.array_equal(v[:, 0, 1], a[k][:, 0, 0]) and np.array_equal(v[:, 1, 1], a[k][:, 0, 1]), k
    assert b["site_fraction"][0, 1, 0].tolist() == [1, 0, 0] and np.stack(own.squares).T.tolist() == [[2, 2], [2, 3]]
    as_every = ground(5, squares=np.array([[[3, 3]]]), square_m=2000.0)
    thin = ground(5, every=2).forcing(range(5))
    assert all(np.array_equal(thin[k], v) for k, v in as_every.forcing(range(5)).items())
    assert own._how["square_m"] == 4000 and "square_m" not in whole._how and own.settings()["given"]["squares"]["mark"]
    for bad, says in ((np.array([[[2, 2], [2, 2]]]), "one cell only"), (np.array([[[0, 0]]]), "outside"), (np.array([[2, 2]]), "whole numbers")):
        with pytest.raises(ValueError, match=says):
            ground(5, squares=bad)
    with pytest.raises(ValueError, match="in place of"):
        ground(5, squares=named, every=2)


def test_thin_soil_lies_on_bare_chalk_and_limestone_alone(ground, monkeypatch):
    from wold.sources.ground import BEDROCK, DEPTH_CLASS, SUPERFICIAL

    f = exchange.fetch().fields
    with pytest.raises(ValueError, match="deep"):
        ground(1, thin=True)
    rock = [["chalk", "limestone", "sandstone"], ["chalk", "chalk", "chalk"]]
    f["bedrock_class"] = np.array([[BEDROCK.index(k) for k in r] for r in rock], float)
    f["superficial_class"] = np.full((2, 3), float(SUPERFICIAL.index("none_mapped")))
    f["superficial_class"][1, 0] = SUPERFICIAL.index("till")
    read = exchange.read_cells
    monkeypatch.setattr(exchange, "read_cells", lambda s, b, r, c, **k: (lambda p, g: (dataclasses.replace(p, rock=[rock[i][j] for i, j in zip(r, c, strict=True)]), g))(*read(s, b, r, c, **k)))
    with pytest.raises(ValueError, match="depth_class"):
        ground(1, thin=True, deep=True)
    f["depth_class"] = np.full((2, 3), float(DEPTH_CLASS.index("shallow")))
    f["depth_class"][1, 1] = 0
    thin, usual = (ground(1, thin=v, deep=True) for v in (True, False))
    by = 1 / 3
    assert np.allclose(thin.slow["soil_depth"][..., 2] / usual.slow["soil_depth"][..., 2], [[by, by, 1], [1, 1, 1]]) and np.array_equal(thin.slow["soil_depth"][..., :2], usual.slow["soil_depth"][..., :2])
    assert np.allclose(thin.engine.places.soil_depth[:, 2], 0.6 * np.array([by, by, 1, 1, 1])) and thin._how["thin"] and "thin" not in usual._how

    for bad in ("typo", 1, 0):
        with pytest.raises(ValueError, match="thin"):
            ground(1, thin=bad)
    f["superficial_class"][1, 2] = SUPERFICIAL.index("peat")
    mapped, base = (ground(1, thin=v, awc_structure="moderate") for v in ("mapped", False))
    assert mapped._how["thin"] == "mapped"
    # [0,0] chalk/shallow -> by; [0,1] limestone/shallow -> by; [0,2] sandstone/shallow -> by
    # [1,0] till/shallow -> by; [1,1] unknown -> 1; [1,2] peat/shallow -> 1
    assert np.allclose(mapped.slow["soil_depth"][..., 2] / base.slow["soil_depth"][..., 2], [[by, by, by], [by, 1, 1]])
    assert np.array_equal(mapped.slow["soil_depth"][..., :2], base.slow["soil_depth"][..., :2])
    assert (mapped.static()["awc"][0, 2] < base.static()["awc"][0, 2]) and mapped.static()["awc"][1, 2] == pytest.approx(base.static()["awc"][1, 2])
    monkeypatch.setattr(exchange, "manifest_mark", lambda _: "store")
    rebuilt = exchange.MapGround.again(mapped.settings(), weather=mapped.weather)
    assert rebuilt._how["thin"] == "mapped" and np.array_equal(rebuilt.slow["soil_depth"], mapped.slow["soil_depth"])


def _gone_on(make, at, end, block, path, cover):
    """A run in one piece, and the same taken up at year `at` by a ground made anew; what both give from there."""
    def on(g, years):
        out = []
        for y in range(years.start, years.stop, block):
            out.append(g.forcing(range(y, y + block)))
            for q in range(y, y + block):
                g.accept(q, {"crown_cover": cover(q)})
        return out

    whole, first, again = make(), make(), make()
    on(whole, range(at)), on(first, range(at))
    first.save(path, at)
    again.forcing(range(1))  # a tree model looks at the ground before it takes up its state
    assert again.load(path) == at
    for (_, p), (_, q) in zip(first._engines(), again._engines(), strict=True):
        assert p._snow_month == q._snow_month and p._snow_ar == q._snow_ar
        np.testing.assert_array_equal(p._snow_excess, q._snow_excess)
        np.testing.assert_array_equal(p._snow_liquid, q._snow_liquid)
    a, b = on(whole, range(at, end)), on(again, range(at, end))
    for (_, p), (_, q) in zip(whole._engines(), again._engines(), strict=True):
        np.testing.assert_array_equal(p.snow_days, q.snow_days)
        np.testing.assert_array_equal(p.snow_bare, q.snow_bare)
    assert all(set(x) == set(y) and all(np.array_equal(x[k], y[k], equal_nan=True) for k in x) for x, y in zip(a, b, strict=True))
    assert all(np.array_equal(p.books, q.books) and all(np.array_equal(v, q.state[k]) for k, v in p.state.items()) for (_, p), (_, q) in zip(whole._engines(), again._engines(), strict=True))
    return whole, again


@pytest.mark.parametrize("peat", [False, True])
@pytest.mark.parametrize("more", [{}, {"block": 5, "yearly_level": True}, {"worked": 7, "held": 2, "block": 2}, {"deep": "low"}])
@pytest.mark.parametrize("snow", ["month_mean", "drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined", "retained"])
def test_a_ground_taken_up_midway_goes_on_to_the_bit(ground, tmp_path, monkeypatch, peat, more, snow):
    from wold.sources.ground import ROCK_UNITS, SUPERFICIAL

    (tmp_path / "store/open").mkdir(parents=True)
    (tmp_path / "store/open/manifest.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    f = exchange.fetch().fields
    f |= {"rock_unit": np.full((2, 3), float(ROCK_UNITS.index("soft_clay"))), "drift_unit": np.zeros((2, 3)), "superficial_class": np.full((2, 3), float(SUPERFICIAL.index("none_mapped")))}
    read = exchange.read_cells
    monkeypatch.setattr(exchange, "read_cells", lambda s, b, r, c, **k: (lambda p, g: (dataclasses.replace(p, rock=["clay"] * len(r)), g))(*read(s, b, r, c, **k)))
    bog = np.zeros((10, 5, 5))
    bog[1:, 0, :2], bog[5:, 2] = 0.6, 1.2
    if snow != "month_mean":
        f["elevation"][:] = 500
        f["tas"][..., [0, 1, 10, 11]] = -3
    how = {"block": 1, "snow": snow} | more
    if snow == "retained":
        how.update(snow="drifts_wet", snow_retention=0.05)
    block = how.pop("block")
    make = lambda **k: ground(block, **how, **({"grown": parted(bog)} if peat else {}), **k)  # noqa: E731
    make_all = lambda: _long(make())  # noqa: E731
    classes = 4 if peat else 3
    cover = lambda y: np.random.default_rng(y).random((2, 3, classes))  # noqa: E731
    for at in (90, 110):
        whole, _ = _gone_on(make_all, at, 130, block, tmp_path / "water", cover)
        if peat and snow != "month_mean":
            assert np.all(whole.mire.places.elevation == 500)
            assert whole.mire._snow_excess.max() > 0
    assert (tmp_path / "water").stat().st_size < 200_000 and not (tmp_path / "water.tmp").exists()
    if snow != "month_mean":
        said, arrays = exchange.read_memory(tmp_path / "water", whole.settings())
        del arrays["water.snow_ar"]
        with pytest.raises(ValueError, match="daily snow memory"):
            make_all()._recall(said, arrays)
    if "deep" in more:
        assert (whole.engine._free > 0).any()
    with pytest.raises(ValueError, match="stands at the end of year 129"):
        whole.save(tmp_path / "water", 120)
    with pytest.raises(ValueError, match="another ground; not the same: how.nitrogen"):
        make(nitrogen="low").load(tmp_path / "water")
    (tmp_path / "store/open/manifest.json").write_text("{ }")
    with pytest.raises(ValueError, match="given.store.mark"):
        make().load(tmp_path / "water")
    (tmp_path / "store/open/manifest.json").write_text("{}")
    other = _long(make())
    other.weather = lambda y, r, c: {k: v + 1 for k, v in whole.weather(y, r, c).items()}
    with pytest.raises(ValueError, match="weather of year"):
        other.load(tmp_path / "water")


def _long(g):
    """Weather for more years than the made-up record has."""
    was = g.weather
    g.weather = lambda y, r, c: was(y % 120, r, c)
    return g


def test_a_past_year_is_refused_and_the_water_left_as_it_was(ground, tmp_path, monkeypatch):
    monkeypatch.setattr(exchange, "manifest_mark", lambda v: "x")
    whole, again = ground(5), ground(5)
    whole.forcing(range(5))
    whole.accept(4, crowns(0.5))
    whole.save(tmp_path / "water", 5)
    assert again.load(tmp_path / "water") == 5
    for start in (0, 4, 6):  # before, the year just before, and one too far
        with pytest.raises(ValueError, match=f"year {start} asked for after 4"):
            again.forcing(range(start, start + 1))
    assert again.last == 4
    a, b = whole.forcing(range(5, 10)), again.forcing(range(5, 10))
    assert all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)
    assert np.array_equal(again.forcing(range(7, 8))["wetness"][0], b["wetness"][2])  # a year at hand may be asked for again
    for start in (4, 6):  # worked before, but let go since
        with pytest.raises(ValueError, match="after 9"):
            again.forcing(range(start, start + 1))


def test_the_ground_names_its_evaporation_for_the_trees(ground):
    known = lambda by: type("Known", (), {"evaporation": by, "__call__": lambda self, y, r, c: None})()  # noqa: E731
    named = lambda w: exchange.MapGround("store", (2000, 4000, 5000, 6000), weather=w).pet_form  # noqa: E731
    assert named(known("warmth")) == "runs"
    assert named(None) == named(known("sun")) == "sun"  # FAO-56 evaporation has its own fitted slopes (experiments/drought_line_ends_sun.yaml)
    assert named(known(None)) is None and named(known("another")) is None and ground(1).pet_form is None  # of a caller's own weather nothing is known


def test_options_by_place_still_work_and_warn(ground, monkeypatch):
    monkeypatch.setattr(exchange, "manifest_mark", lambda v: "x")
    how = ("store", (2000, 4000, 5000, 6000))
    with pytest.warns(DeprecationWarning, match="block, weather by name"):
        old = exchange.MapGround(*how, 5, None)
    assert old.settings() == exchange.MapGround(*how, block=5).settings()
    with pytest.raises(TypeError, match="block twice"):
        exchange.MapGround(*how, 5, block=5)
    with pytest.raises(TypeError, match="arguments, not"):
        exchange.MapGround(*how, *range(30))


def test_todays_ground_without_rivers_says_once_what_it_lacks(ground):
    import warnings

    g = ground(1)
    with pytest.warns(UserWarning, match="too dry"):
        g.forcing(range(1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g.accept(0, crowns(0.5))
        g.forcing(range(1, 2))
        ground(1, shore=False).forcing(range(1))


def test_settings_from_before_the_shore_was_the_default_give_that_run(ground, monkeypatch, tmp_path):
    from wold.rivernet import Net, lots

    n, down = 5, np.full(5, -1)
    monkeypatch.setattr(exchange, "net", lambda *a: Net(down, *lots(down), np.zeros((n, 12)), np.zeros(n, bool)))
    monkeypatch.setattr(exchange, "manifest_mark", lambda v: "x")
    lines = tmp_path / "lines.npz"
    np.savez(lines, cell=[0], down=[0], area_km2=[0], flow=[0])
    make = lambda **more: exchange.MapGround("store", (2000, 4000, 5000, 6000), rivers=lines, **more)  # noqa: E731
    for g, on in ((make(), True), (make(shore=False), False)):
        assert ("shore" in g.settings()["how"]) == on == exchange.MapGround.again(g.settings()).shore


@pytest.mark.filterwarnings("ignore:today's ground")
def test_a_toy_model_lives_on_the_ground_by_the_contract_alone(ground):
    import runpy

    from wold import LivingGround, datasets

    live = runpy.run_path(str(Path(__file__).parents[1] / "scripts/toy_grass.py"))["live"]
    g = ground(3)
    assert isinstance(g, LivingGround) and not isinstance(object(), LivingGround)

    class Only:
        """Hides what the contract does not name."""

        def __getattr__(self, k):
            assert k in dir(LivingGround) or k in LivingGround.__annotations__, k
            return getattr(g, k)

    cover = live(Only(), 7)
    assert cover.shape == (7, 2, 3, 3) and (cover[:, 1, 2] == 0).all() and (cover[..., 0] == 0).all() and 0 < cover[-1, 0, 0, 2] <= 1
    assert g.engine.seen.max() > 0
    d = datasets.of_run(g, g.forcing(range(6, 7)), range(6, 7))
    assert d.water_depth.dims == ("year", "y", "x", "class", "month") and d.tas.dims == ("year", "y", "x", "month") and list(d.x.values) == [2500, 3500, 4500] and list(d.y.values) == [5500, 4500]
    assert datasets.of_run(g, g.static()).elevation.dims == ("y", "x")


def test_each_river_gives_its_own_flood_days(ground, monkeypatch, tmp_path):
    from wold.rivernet import Net, lots

    down = np.full(5, -1)
    monkeypatch.setattr(exchange, "net", lambda *a: Net(down, *lots(down), np.zeros((5, 12)), np.zeros(5, bool)))
    monkeypatch.setattr(exchange, "manifest_mark", lambda v: "x")
    f = exchange.fetch().fields
    names = ("water", "riverbank", "floodplain")
    f |= {"bedrock_class": np.ones((2, 3)), "superficial_class": np.zeros((2, 3))}
    monkeypatch.setattr(exchange, "fetch", lambda *a, **k: types.SimpleNamespace(fields=f))
    kinds = [{"name": n, "wetness": 0.2, "treeless": n == "water", "flood_days": d, "scour": 0.0} for n, d in zip(names, (365.0, 2.0, 2.2), strict=True)]
    monkeypatch.setattr(exchange, "load_manifest", lambda *a: {"bounds": [0, 0, 9000, 8000], "res": 1000, "classes": kinds})
    monkeypatch.setattr(exchange, "square_floods", lambda lines, r, c, bare, plain: np.array([30.0, np.nan, 5.0, 1.0, np.nan]))
    lines = tmp_path / "lines.npz"
    np.savez(lines, cell=[0], down=[-1], area_km2=[0], flow=np.zeros((1, 12)))
    off, on = (ground(1, rivers=lines, shore=False, **how) for how in ({}, {"river_floods": True}))
    assert "river_floods" not in off._how and (off.slow["flood_days"] == np.float32([365, 2, 2.2])).all()
    np.testing.assert_allclose(on.slow["flood_days"][on.at][:, 1:], [[30, 30], [2, 2.2], [5, 5], [1, 1], [2, 2.2]])
    assert (on.slow["flood_days"][..., 0] == 365).all()
    a, b = off.forcing(range(1)), on.forcing(range(1))
    assert [k for k in a if not np.array_equal(a[k], b[k])] == ["flood_days"]
    assert b.keys() - a.keys() == {"flood_days_apr_sep"}
    summer = b["flood_days_apr_sep"]
    assert (summer[..., 0] == 183).all()
    np.testing.assert_allclose(summer[..., 1:], b["flood_days"][..., 1:] * 0.11)
    np.testing.assert_array_equal(exchange.MapGround.again(on.settings(), weather=on.weather).slow["flood_days"], on.slow["flood_days"])
    with pytest.raises(ValueError, match="give `rivers`"):
        ground(1, river_floods=True)


def test_missing_soil_maps_leave_weald_its_stand_ins(ground):
    fields = exchange.fetch().fields
    for share in (None, np.full((2, 3), np.nan)):
        if share is not None:
            fields["gleyed_share"] = share
        assert {"gleyed", "creg_soil"}.isdisjoint(ground(1).slow)


@pytest.mark.parametrize("snow", ["drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined"])
def test_daily_snow_forcing_fields_and_omission_under_default(ground, snow):
    f = exchange.fetch().fields
    f["elevation"][:] = 400.0
    f["tas"][..., [0, 1, 10, 11]] = -2.0
    default = ground(1).forcing(range(1))
    assert "snow_days" not in default and "snow_bare" not in default
    daily = ground(1, snow=snow).forcing(range(1))
    assert daily["snow_days"].shape == (1, 2, 3, 3, 12)
    assert daily["snow_bare"].shape == (1, 2, 3, 3, 12)
    assert (daily["snow_days"] >= 0).all() and (daily["snow_days"] <= 31).all()
    assert (daily["snow_bare"] >= 0).all() and daily["snow_days"].sum() > 0


def test_weald_gales_on_the_same_grown_stands(ground, monkeypatch):
    """Optional coupled check with weald installed. Change only the roots in the storm year."""
    pytest.importorskip("weald")
    from weald.bench.common import runner
    from weald.run.runner import RAW

    exchange.fetch().fields["gleyed_share"] = np.ones((2, 3))
    read = exchange.read_cells

    def mapped(*args):
        places, fields = read(*args)
        return dataclasses.replace(places, bog=np.arange(5) < 2), fields

    monkeypatch.setattr(exchange, "read_cells", mapped)
    years = range(80)
    g = ground(80, storms=1, shore=False)
    r = runner("bins", g, seed_rain=1.0, disturbance="storm", storm_rule="gales", chunk=80)
    f = r.forcing(years)
    mineral = f | {"gleyed": np.zeros_like(f["gleyed"]), "creg_soil": np.ones_like(f["creg_soil"])}
    for seed in (1, 2, 3):
        for speed in (35, 65):
            gust = np.zeros_like(f["gust"])
            gust[-1] = speed
            falls = []
            for soil in (mineral, mineral | {"gleyed": f["gleyed"]}, mineral | {"creg_soil": f["creg_soil"]}, f):
                raw = r.run(years, seed=seed, fields=soil | {"gust": gust})[1]
                felled = float(raw[-1, ..., RAW.index("felled")].sum())
                stems = float(raw[-2, ..., RAW.index("stems")].sum())
                falls.append(100 * felled / stems)
            print(seed, speed, falls)  # mineral, gley only, peat only, both
            assert falls[3] >= falls[1]
            assert falls[1] > falls[0]
            if speed == 65:
                assert falls[2] > falls[0]


def test_texture_water_reaches_the_tree_grid(ground, monkeypatch):
    monkeypatch.setattr(exchange, "manifest_mark", lambda _: "store")
    g = ground(1, awc_structure="moderate")
    held = g.static()["awc"]
    np.testing.assert_allclose(held[g.at], 190 * 0.3 + 170 * 0.3)
    assert held[1, 2] == 0
    assert g.settings()["how"]["awc_structure"] == "moderate"
    again = exchange.MapGround.again(g.settings(), weather=g.weather)
    np.testing.assert_array_equal(again.static()["awc"], held)


def test_texture_capacity_with_a_separate_bog_class(ground):
    g = ground(1, grown=parted(np.ones((1, 5, 5))), awc_structure="moderate")
    g.forcing(range(1))
    assert np.all(np.isfinite(g.static()["awc"][g.at]))


def test_gley_rule_likely_reaches_weald_anchorage_and_survives_again(ground, monkeypatch, tmp_path):
    from wold.engine import gley
    from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS

    monkeypatch.setattr(exchange, "manifest_mark", lambda _: "store")
    f = exchange.fetch().fields
    f["drift_unit"] = np.array([
        [DRIFT_UNITS.index("clayey_till"), DRIFT_UNITS.index("none_mapped"), DRIFT_UNITS.index("peat")],
        [DRIFT_UNITS.index("till"), DRIFT_UNITS.index("none_mapped"), DRIFT_UNITS.index("none_mapped")],
    ], float)
    f["rock_unit"] = np.array([
        [ROCK_UNITS.index("mudstone_shale"), ROCK_UNITS.index("chalk"), ROCK_UNITS.index("mudstone_shale")],
        [ROCK_UNITS.index("mudstone_shale"), ROCK_UNITS.index("chalk"), ROCK_UNITS.index("chalk")],
    ], float)
    f["part_slope"] = np.full((2, 3, 5), 0.3)
    f["part_slope"][0, 0] = 0.005
    f["part_slope"][1, 0] = np.nan  # exercises slope fallback
    f["slope"] = np.full((2, 3), 15.0)
    f["slope"][1, 0] = 0.2
    f["land_fraction"] = np.ones((2, 3))
    f.pop("gleyed_share", None)
    monkeypatch.setattr(gley, "load_manifest", lambda *a: {"bounds": [0, 0, 9000, 8000], "groups": {"static": [], "climate": [], "parts": []}})
    monkeypatch.setattr(gley, "fetch", lambda *a, **k: exchange.fetch())

    off = ground(1)
    assert "gleyed" not in off.slow and "gley_rule" not in off.settings()["how"]
    on = ground(1, gley_rule="likely")
    assert on.settings()["how"]["gley_rule"] == "likely"
    assert "gleyed" in on.slow
    # Clayey till on flat ground is wet; steep chalk is dry; peat cell gets 0.
    assert on.slow["gleyed"][0, 0, 1] > on.slow["gleyed"][0, 1, 1]
    assert on.slow["gleyed"][0, 2, 1] == 0.0
    assert on.slow["gleyed"][1, 0, 1] > 0.0
    again = exchange.MapGround.again(on.settings(), weather=on.weather)
    np.testing.assert_array_equal(again.slow["gleyed"], on.slow["gleyed"])

    ranks_file = tmp_path / "ranks.npz"
    gley.GleyRanks.from_fields(f).save(ranks_file)
    with_file = ground(1, gley_rule="likely", gley_ranks=ranks_file)
    np.testing.assert_array_equal(with_file.slow["gleyed"], on.slow["gleyed"])
    again_file = exchange.MapGround.again(with_file.settings(), weather=with_file.weather)
    np.testing.assert_array_equal(again_file.slow["gleyed"], with_file.slow["gleyed"])

    with pytest.raises(ValueError, match="gley_rule"):
        ground(1, gley_rule="typo")
    with pytest.raises(ValueError, match="gley_ranks"):
        ground(1, gley_ranks=ranks_file)
