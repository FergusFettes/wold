"""Where two parts of wold meet: each check fails when the two sides part (experiments/joints.yaml). Made-up ground. What is expected is worked by hand or comes from the other side, never from a run."""

from dataclasses import replace

import numpy as np
import pytest
from conftest import BOX
from test_bog_water import mapped, rivers  # noqa: F401  (fixtures)
from test_exchange import ground, parted  # noqa: F401
from test_finer import made  # noqa: F401

from wold import rivers as river_map
from wold.cut import climate_fields
from wold.engine import Engine, Places
from wold.finer import FineGround
from wold.history import nation, peat, start
from wold.rivernet import Net, lots, net
from wold.store import fetch

ACROSS, ROW = 13_200, 210  # pixels of 50 m from west to east; one row of them, in the national map's square row 10
MM = 365.2425 / 12 * 86_400 / 1000  # 1 m3/s for a month, as mm over 1 km2


def river(first, last):
    """One river flowing east through whole squares `first` to `last` of row 10, gaining water at every pixel, more in winter."""
    n = 20 * (last - first)
    flow = np.linspace(1, 9, n)[:, None] * (1 + 0.5 * np.cos(np.arange(12) / 6 * np.pi))
    return {"cell": ROW * ACROSS + 20 * first + np.arange(n), "down": np.r_[1:n, -1], "area_km2": np.linspace(10, 90, n), "flow": flow}


def test_what_enters_a_box_is_what_the_river_carries_there():
    """Rivers to water: m3/s on a line become mm a month over a square, and a river that leaves the box and comes back is counted once."""
    z = river(4, 10)
    at = lambda column: z["flow"][20 * (column - 4)]  # noqa: E731  (the first pixel in a square)
    before = lambda column: z["flow"][20 * (column - 4) - 1]  # noqa: E731
    one = net(z, [10, 10], [6, 7], [5.0, 4.0])
    np.testing.assert_allclose(one.enters, [before(6) * MM, np.zeros(12)], rtol=1e-6)
    assert one.down.tolist() == [1, -1]
    two = net(z, [10, 10], [6, 8], [5.0, 4.0])  # square 7 is not in the box
    left = z["flow"][20 * 3 - 1]
    np.testing.assert_allclose(two.enters, [before(6) * MM, (before(8) - left) * MM], rtol=1e-6)
    assert (at(8) > before(8)).all() and two.down.tolist() == [1, -1]


def test_a_square_draws_no_more_than_the_land_above_sends():
    """Water to water, down a river: mm over one square's land become mm over another's. A tenth of a km2 cannot fill a whole one."""
    down, land, one = np.array([1, -1]), np.array([0.1, 1.0]), np.ones((2, 1))
    p = Places(["hill", "plain"], ["floodplain"], one, one, 0.1 * one, 0 * one, np.full((2, 1), "loam"))
    e = Engine(p, ["simple"], ["limited"], ["off"], net=Net(down, *lots(down), np.zeros((2, 12))), net_land=land)
    year = {"tas": np.full((1, 2, 12), 14.0), "pr": np.repeat([[[150.0], [10.0]]], 12, 2), "pet": np.full((1, 2, 12), 90.0)}
    for _ in range(20):
        e.year(year)
    above, drawn = np.maximum(e.sent[0, 0], 0) * land[0], -e.sent[0, 1] * land[1]
    assert (above > 1).all()
    np.testing.assert_allclose(drawn, above, rtol=1e-6)  # so thirsty that it takes all there is


def test_crowns_handed_back_are_the_crowns_the_water_meets(ground):  # noqa: F811
    """Trees to water: the share under crowns, as given, on every kind of ground."""
    cover = np.random.default_rng(0).random((2, 3, 3))
    for g in (ground(1), ground(1, grown=parted(np.full((1, 5, 5), 0.6)))):
        shape = (*g.grid.shape, len(g.classes))
        given = np.resize(cover, shape)
        g.forcing(range(1))
        g.accept(0, {"crown_cover": given})
        g.forcing(range(1, 2))
        n = g.engine.seen.shape[-1]
        np.testing.assert_allclose(g.engine.seen[0], given[g.at][:, :n], atol=1e-6)


def test_the_way_to_a_stream_is_one_for_the_map_and_the_bog(tmp_path, mapped, rivers):  # noqa: F811
    """Ground to peat and water: a stream along a square's west side is half a kilometre off in the mean, and a mapped bog drains over the distance it is told."""
    rows = np.arange(180, 240)
    np.savez(tmp_path / "side.npz", cell=rows * ACROSS + 20 * 6)
    np.testing.assert_allclose(start.to_channel(tmp_path / "side.npz", np.array([[10, 6], [10, 7]])), [500, 1500], rtol=0.06)
    g = mapped(1, rivers=rivers, shore=False, bog_water=True)
    np.testing.assert_array_equal(g.mire.places.to_channel, 400.0)  # the fixture's


def test_a_bog_has_the_water_it_grew_on(ground, monkeypatch):  # noqa: F811
    """Peat to water and back: the engine that grew a bog and the one that today's run gives it, on the same peat, weather and steps."""
    grew = []
    monkeypatch.setattr(peat, "Engine", lambda *a, **k: grew.append(Engine(*a, **k)) or grew[-1])
    month = np.arange(12)
    air = {"tas": 8 - 6 * np.cos(month / 6 * np.pi), "pr": np.full(12, 60.0), "pet": 40 - 32 * np.cos(month / 6 * np.pi)}
    history = parted(np.ones((1, 5, 5)))
    open_ = history.open
    bog, _ = peat.bogs(open_, lambda age: {k: np.tile(v, (1, 5, 1)) if k == "pet" else np.tile(v, (5, 1)) for k, v in air.items()}, **nation.month(4))
    assert (bog[-1] > peat.BOG_M).all()
    now = replace(history, bog=bog[-1:, 0], way=None, tan=None)
    g = ground(1, grown=now, water_steps=4)
    g.weather = lambda y, r, c: {k: np.tile(v, (len(r), 1)) for k, v in air.items()}
    for y in range(20):
        g.forcing(range(y, y + 1))
        grown = grew[0].year({k: np.tile(v, (1, 5, 1)) for k, v in air.items()})
    now = g.mire.year({k: np.tile(v, (1, len(g.bogs), 1)) for k, v in air.items()})
    np.testing.assert_allclose(g.mire.ground.soil_depth[:, 0], bog[-1, 0], rtol=1e-6)
    assert np.ptp(grown["water_depth"][0, 0, 0]) > 0.05  # it dries in summer
    np.testing.assert_allclose(now["water_depth"][0, :, 0], grown["water_depth"][0, :, 0], atol=0.02)


def test_the_river_map_and_the_store_ask_for_one_evaporation(raw, store, monkeypatch):
    """Weather to rivers and to water: rivers are cut from the raw grids and the store has its own field. Heights differ a little between them, 1 % is let pass."""
    asked = {}

    def stop(tas, pr, pet, **how):
        asked.update(tas=tas, pr=pr, pet=pet)
        raise InterruptedError

    monkeypatch.setattr(river_map, "soil_runoff", stop)
    monkeypatch.setattr("wold.sources.records.haduk_years", lambda *a: None)
    bounds = (BOX.xmin, BOX.ymin, BOX.xmax, BOX.ymax)
    with pytest.raises(InterruptedError):
        river_map.cut(raw, bounds, log=lambda *a, **k: None, waits="recorded")
    f = fetch(bounds, "open", store[0]).fields
    # the two eastern columns are past the Met Office's grids: the store carries its air there and the river map does not
    for k, of in (("tas", "tas"), ("pr", "pr"), ("pet", "pet_sun")):
        np.testing.assert_allclose(asked[k], f[of][:, :10].reshape(-1, 12), rtol=0.01, err_msg=k)
    assert np.nanmax(np.abs(f["pet"] / f["pet_sun"] - 1)) > 0.05  # by warmth it would not pass


def test_past_the_end_of_the_grids_the_river_map_can_have_the_stores_weather(raw, store, monkeypatch):
    """Weather on the coast: the store's own maker, given the store's land, against what `coast="carried"` gives the rivers. Inland not a bit moves, and "flat" has no weather there."""
    asked, given = [], []
    bounds = (BOX.xmin, BOX.ymin, BOX.xmax, BOX.ymax)

    def stop(*air, **how):
        asked.append(air)
        raise InterruptedError

    monkeypatch.setattr(river_map, "soil_runoff", stop)
    monkeypatch.setattr("wold.sources.records.haduk_years", lambda raw, x, y, dtr, **how: given.append((x, y, dtr)))
    for coast in river_map.COASTS:
        with pytest.raises(InterruptedError):
            river_map.cut(raw, bounds, log=lambda *a, **k: None, waits="recorded", coast=coast)
    f = fetch(bounds, "open", store[0]).fields
    clim, _ = climate_fields(raw, BOX, {"climate": ["hadukgrid"]}, (np.ones(BOX.shape, bool), f["elevation"]))
    for old, new in zip(asked[0] + given[0], asked[1] + given[1], strict=True):
        assert len(old) == 120 and len(new) == 144 and np.isfinite(new).all()
        np.testing.assert_array_equal(old, new[:120])
    (x, y, _), has = given[1], np.isfinite(f["pet_sun"]).all(-1)
    r, c = ((BOX.ymax - y) // 1000).astype(int), ((x - BOX.xmin) // 1000).astype(int)
    assert set(c[120:]) == {10, 11}  # the two eastern columns, after all the others
    for mine, theirs in zip(asked[1], (clim["tas"], clim["pr"], f["pet_sun"]), strict=True):
        np.testing.assert_allclose(mine[has[r, c]], theirs[r, c][has[r, c]], rtol=1e-5)


def test_fine_cells_keep_their_own_air_and_take_the_squares_swing(made):  # noqa: F811
    """Weather to fine cells: a year half as wet as the square's mean is half as wet as the cell's."""
    f, squares = made
    f["cells"]["pr"] = f["cells"]["pr"] * 1.5
    f["cells"]["pet"] = f["cells"]["pet_sun"] = f["cells"]["pet"] * 0.8
    mean = {"tas": np.full((2, 12), 9.0), "pr": np.full((2, 12), 90.0), "pet": np.full((2, 12), 40.0)}
    dealt = lambda year, rows, columns: {"tas": mean["tas"] + 1, "pr": mean["pr"] * [[0.5], [2.0]], "pet": mean["pet"] * [[1.1], [0.9]]}  # noqa: E731
    dealt.base = lambda year: mean
    g = FineGround(squares(False, weather=dealt), "cells", (0, 0, 2000, 1000))
    air, left = g._weather(0), (g.of == 0)[:, None]
    np.testing.assert_allclose(air["pr"], np.broadcast_to(np.where(left, 0.5, 2.0) * 135.0, air["pr"].shape))
    np.testing.assert_allclose(air["pet"], np.broadcast_to(np.where(left, 1.1, 0.9) * 32.0, air["pet"].shape))
