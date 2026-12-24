import types

import numpy as np
import pytest

from wold import exchange
from wold.engine import Places

NAMES = ("water", "floodplain", "mid_slope")


@pytest.fixture
def ground(monkeypatch):
    """Two rows of three squares; the last of the second row is sea."""
    share = np.tile([0.1, 0.3, 0.6], (2, 3, 1))
    share[1, 2] = [1, 0, 0]
    f = {"site_fraction[class]": share, "pr": np.full((2, 3, 12), 60.0), "pet": np.full((2, 3, 12), 55.0), "tas": np.full((2, 3, 12), 9.0), "elevation": np.arange(6.0).reshape(2, 3),
         "soil_depth[class]": np.ones((2, 3, 3)), "base_status[class]": np.full((2, 3, 3), 0.4)}  # fmt: skip

    def read(store, bounds, r, c):
        one = np.ones((len(r), 3))
        p = Places([f"{i}_{j}" for i, j in zip(r, c, strict=True)], list(NAMES), one * [0, 1 / 3, 2 / 3], one * 0.6, one * [0, 0.5, 9], one * 0.2, np.full(one.shape, "loam"))
        return p, {k: v[r, c] for k, v in f.items()}

    kinds = [{"name": n, "wetness": 0.2, "treeless": n == "water", "flood_days": 0.0, "scour": 0.0} for n in NAMES]
    monkeypatch.setattr(exchange, "load_manifest", lambda *a: {"bounds": [0, 0, 9000, 8000], "res": 1000, "classes": kinds})
    monkeypatch.setattr(exchange, "fetch", lambda *a: types.SimpleNamespace(fields=f))
    monkeypatch.setattr(exchange, "read_cells", read)
    wet = np.random.default_rng(3).lognormal(0, 0.5, (40, 12))
    return lambda block: exchange.MapGround("store", (2000, 4000, 5000, 6000), block, lambda y, r, c: {"tas": np.full((len(r), 12), 9.0), "pr": 60 * np.tile(wet[y], (len(r), 1)), "pet": np.full((len(r), 12), 55.0)})


def crowns(v):
    return {"crown_cover": np.full((2, 3, 3), v)}


def test_a_window_keeps_its_place_on_the_map(ground):
    g = ground(1)
    assert g.grid.global_cells().tolist() == [[20, 21, 22], [29, 30, 31]] and g.grid.land.sum() == 5 and g.yearly and not ground(5).yearly
    f = g.forcing(range(0, 1))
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


def test_no_more_years_than_the_block_and_none_left_out(ground):
    g = ground(5)
    with pytest.raises(ValueError, match="meet every 5"):
        g.forcing(range(0, 6))
    g.forcing(range(0, 2))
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
