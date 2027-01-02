"""One evaporation for all that asks for water: a run that names one has no drop of the other in it."""



import shutil
import sys

import numpy as np
import pytest
from conftest import BOX

from wold import datasets, exchange, finer
from wold.cut import cut, with_sun
from wold.engine import site
from wold.engine.gley import GleyRanks, store_gleyed
from wold.grid import Grid
from wold.history import climate
from wold.settings import PROFILES
from wold.sources import climate as air
from wold.store import fetch, load_manifest

READERS = (exchange, finer, datasets, site, climate)


@pytest.fixture
def lit(store, old_store, tmp_path, monkeypatch):
    """The made-up store with evaporation by the sun, 0.7 of its own by warmth."""
    root, raw = old_store, store[2]
    f = fetch(BOX.bounds, "open", root).fields
    monkeypatch.setattr(sys.modules["wold.cut"], "sunny_land", lambda raw, g, high, land, heights: (np.where(land[..., None], 0.7 * f["pet"], np.nan), land))
    return root, with_sun(root, tmp_path / "sun", raw), tmp_path / "sun"


@pytest.fixture(scope="module")
def lit_parts(store, tmp_path_factory):
    """A made-up store with the ground units and slope parts that likely gley asks for, the sun laid in it afterwards as `wold sun` does."""
    at = tmp_path_factory.mktemp("parts")
    cut(BOX, "open", at / "old", store[2], habitat_preset="mosaic", terrain="os_terrain50", more=("units", "parts"), block=5, sun=False)
    with_sun(at / "old", at / "sun", store[2])
    return at / "sun"


def test_a_store_gains_the_sun_and_keeps_all_else(lit, tmp_path, monkeypatch):
    root, m, out = lit
    a, b = (fetch(BOX.bounds, "open", v, verify=True).fields for v in (root, out))
    assert set(b) - set(a) == {"pet_sun"} and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)
    on = a["land_fraction"] > 0
    np.testing.assert_allclose(b["pet_sun"][on], 0.7 * a["pet"][on], rtol=1e-6)
    assert "pet_sun" not in load_manifest(root, "open")["fields"]
    assert m["fields"]["pet_sun"]["status"] == "present" and set(m["fields"]["pet_sun"]["sources"]) <= set(m["sources"])
    assert "pet_sun, " in (out / "open/LICENCE.md").read_text() and "`pet_sun`" in (out / "open/CARD.md").read_text()
    with pytest.raises(FileExistsError):
        with_sun(root, out)
    with pytest.raises(ValueError, match="already"):
        with_sun(out, tmp_path / "again")
    abroad = m | {"region": "global"}
    monkeypatch.setattr(sys.modules["wold.cut"].store, "load_manifest", lambda *a: abroad)
    with pytest.raises(ValueError, match="end at the United Kingdom"):
        with_sun(root, tmp_path / "abroad")


def test_a_store_kept_from_writing_can_still_gain_the_sun(old_store, store, tmp_path):
    shutil.copytree(old_store, tmp_path / "kept")
    held = [tmp_path / "kept/open", *(tmp_path / "kept/open").iterdir()]
    for p in held:
        p.chmod(p.stat().st_mode & ~0o222)
    try:
        assert with_sun(tmp_path / "kept", tmp_path / "sun", store[2])["fields"]["pet_sun"]["status"] == "present"
    finally:
        for p in held:
            p.chmod(p.stat().st_mode | 0o200)


def _spoil(monkeypatch, store, field):
    """Every reader meets a store whose `field` is no number."""

    def spoilt(bounds, profile="open", root=store, *more, **how):
        t = fetch(bounds, profile, root, *more, **how)
        t.fields[field] = np.full_like(t.fields[field], np.nan)
        return t

    for m in READERS:
        monkeypatch.setattr(m, "fetch", spoilt)


@pytest.mark.parametrize("asked, other", [("sun", "pet"), ("warmth", "pet_sun")])
def test_a_run_by_one_has_nothing_of_the_other(lit, monkeypatch, asked, other):
    store = lit[2]
    whole = (exchange.MapGround(store, BOX.bounds, evaporation=asked, shore=False).forcing(range(1)), datasets.average_water(store, evaporation=asked))
    _spoil(monkeypatch, store, other)
    g = exchange.MapGround(store, BOX.bounds, evaporation=asked, shore=False)
    f, w = g.forcing(range(1)), datasets.average_water(store, evaporation=asked)
    assert g.evaporation == asked and g.pet_form == {"warmth": "runs", "sun": "sun"}[asked]
    for k, v in whole[0].items():
        np.testing.assert_array_equal(f[k], v, err_msg=k)
    for k in ("water_depth", "wetness", "index"):
        np.testing.assert_array_equal(w[k], whole[1][k], err_msg=k)


@pytest.mark.parametrize("asked", ["sun", "warmth"])
def test_likely_gley_makes_its_own_ranks_by_the_evaporation_asked(lit_parts, asked):
    """No ranks given: the whole store is read for them, `pet_sun` with it, in a group of its own."""
    store = lit_parts
    assert "sun" in load_manifest(store, "open")["groups"]
    f = air.asked_by(fetch(BOX.bounds, "open", store).fields, asked)
    want = GleyRanks.from_fields(f)
    got = GleyRanks.from_store(store, evaporation=asked)
    np.testing.assert_array_equal(np.stack(got.sheds), np.stack(want.sheds))
    np.testing.assert_array_equal(np.stack(got.tight), np.stack(want.tight))
    share = store_gleyed(want, f)
    g = exchange.MapGround(store, BOX.bounds, evaporation=asked, shore=False, gley_rule="likely")
    np.testing.assert_array_equal(g.gley, np.nan_to_num(share[g.at]))
    r, c = (v[:3] for v in np.nonzero(np.isfinite(share) & (f["land_fraction"] >= 0.5)))
    cells, _ = site.read_cells(store, BOX.bounds, r, c, evaporation=asked, gley_rule="likely")
    np.testing.assert_allclose(cells.gleyed, share[r, c])
    x, y = BOX.xmin + 1000 * c[0] + 500, BOX.ymax - 1000 * r[0] - 500
    one = site.read([store], [("a", x, y)], evaporation=asked, gley_rule="likely")[0]
    np.testing.assert_allclose(one.gleyed, share[r[:1], c[:1]])


def test_the_two_are_told_apart(lit):
    store = lit[2]
    a, b = (exchange.MapGround(store, BOX.bounds, evaporation=e, shore=False) for e in ("warmth", "sun"))
    x, y = a.forcing(range(1))["pet"], b.forcing(range(1))["pet"]
    on = np.isfinite(x) & (x > 0)
    np.testing.assert_allclose(y[on], 0.7 * x[on], rtol=1e-5)
    assert "evaporation" not in a.settings()["how"] and b.settings()["how"]["evaporation"] == "sun"


def test_it_is_not_given_in_silence(old_store, lit):
    """A store without the sun does not fall back on warmth, nor does a ground take another than its weather's."""
    with pytest.raises(ValueError, match="no evaporation by the sun"):
        exchange.MapGround(old_store, BOX.bounds, evaporation="sun")
    with pytest.raises(ValueError, match="warmth, sun"):
        datasets.average_water(old_store, evaporation="hargreaves")
    by = lambda e: type("Known", (), {"evaporation": e, "__call__": lambda self, y, r, c: None})()  # noqa: E731
    for e in ("warmth", None):
        with pytest.raises(ValueError, match="its weather has it by"):
            exchange.MapGround(lit[2], BOX.bounds, weather=by(e), evaporation="sun")
    with pytest.warns(UserWarning, match="bog from fen by warmth"):
        exchange.MapGround(old_store, BOX.bounds, weather=by("sun"), shore=False)
    assert exchange.MapGround(lit[2], BOX.bounds, weather=by("sun"), shore=False).fields["pet"].sum() < exchange.MapGround(lit[2], BOX.bounds, evaporation="warmth", shore=False).fields["pet"].sum()


def test_the_past_takes_the_stores_sun(lit, monkeypatch):
    monkeypatch.setattr(climate, "lattice", lambda *a: (0, 1, 2))
    monkeypatch.setattr(climate, "_between", lambda v, age: v)
    monkeypatch.setattr(climate, "_spread", lambda v, x, y, low: np.full((12, len(x)), [0.0, 1.0, 0.9][v]))
    monkeypatch.setattr(climate, "sunny_land", None)  # the raw grids are not asked
    f = fetch(BOX.bounds, "open", lit[2]).fields
    np.testing.assert_allclose(climate.box(lit[2], BOX.bounds, evaporation="sun")(3000)["pet"], 0.9 * f["pet_sun"], rtol=1e-6)


def test_land_the_grids_miss_is_carried_or_the_run_stops(monkeypatch):
    grid, high = Grid("EPSG:27700", 1000.0, 0, 0, 3000, 1000), np.zeros((1, 3))
    bare, full = np.full((1, 3, 12), 40.0), np.full((1, 3, 12), 30.0)
    bare[0, 1:] = np.nan
    monkeypatch.setattr(air, "sunny", lambda raw, g, z, carry=None, want=None: (bare if carry is None else full).copy())
    out, off = air.sunny_land(None, grid, high, np.array([[True, True, False]]), high)
    assert out[0, :2, 0].tolist() == [40, 30] and np.isnan(out[0, 2]).all() and off.tolist() == [[False, True, False]]
    full[0, 1] = np.nan
    with pytest.raises(ValueError, match="1 of 2 land cells"):
        air.sunny_land(None, grid, high, np.array([[True, True, False]]), high)


def test_every_default_is_the_one_name():
    import inspect

    from wold import rivers
    from wold.finer import FineGround

    for f in (climate.box, exchange.aged, datasets.average_water, site.read, site.read_cells, inspect.unwrap(FineGround.through_time.__func__)):
        assert inspect.signature(f).parameters["evaporation"].default == air.USUAL, f
    assert inspect.signature(rivers.cut).parameters["waits"].default == {"warmth": "once", "sun": "recorded"}[air.USUAL]
    assert PROFILES["release"].evaporation == air.USUAL


@pytest.mark.parametrize("asked, of", [("sun", 0.7), ("warmth", 1.0)])
def test_streams_swing_by_the_one_asked_for(lit, tmp_path, monkeypatch, asked, of):
    from wold.engine import stream

    got = []
    monkeypatch.setattr(stream, "beside", lambda lines, raw, out: (np.full((240, 240), 25.0), np.ones((240, 240))))
    monkeypatch.setattr(stream, "flow_swing", lambda tas, pr, pet, record: got.append(pet) or np.ones((2, 12)))
    (tmp_path / "lines").touch()
    places, _ = site.read_cells(lit[2], BOX.bounds, np.array([3]), np.array([3]))
    stream.limits(places, BOX.bounds, 1000, [3], [3], None, tmp_path / "lines", lit[2], None, evaporation=asked)
    f = fetch(BOX.bounds, "open", lit[0]).fields
    pick = stream.some(np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1) & (f["land_fraction"] > 0.5))
    np.testing.assert_allclose(got[0], of * f["pet"][pick[:, 0], pick[:, 1]], rtol=1e-6)


def test_a_british_cut_has_the_sun_unasked_and_a_ground_goes_by_it(store, old_store):
    root, m, _ = store
    new, old = (fetch(BOX.bounds, "open", v).fields for v in (root, old_store))
    assert set(new) - set(old) == {"pet_sun"} and all(np.array_equal(new[k], old[k], equal_nan=True) for k in old)
    land = old["land_fraction"] > 0
    assert np.isfinite(new["pet_sun"][land]).all() and m["call"]["sun"] is True and m["fields"]["pet_sun"]["status"] == "present"
    g = exchange.MapGround(root, BOX.bounds, shore=False)
    assert g.evaporation == "sun" and np.array_equal(g.fields["pet"], new["pet_sun"][g.at])


def test_a_store_without_the_sun_stops_and_says_the_way_out(old_store):
    for run in (lambda **k: exchange.MapGround(old_store, BOX.bounds, shore=False, **k), lambda **k: datasets.average_water(old_store, **k)):
        with pytest.raises(ValueError, match="wold sun STORE --out OUT.*evaporation='warmth'"):
            run()
        run(evaporation="warmth")


def test_a_land_beyond_the_grids_has_no_sun(raw, davos_box, tmp_path):
    from wold.cut import cut

    assert cut(davos_box, "open", tmp_path, raw)["call"]["sun"] is False
    with pytest.raises(ValueError, match="end at the United Kingdom"):
        cut(davos_box, "open", tmp_path / "asked", raw, sun=True)


def test_a_run_kept_from_before_goes_on_by_warmth(lit):
    was = exchange.MapGround(lit[2], BOX.bounds, evaporation="warmth", shore=False)
    kept = was.settings()
    assert "evaporation" not in kept["how"]
    again = exchange.MapGround.again(kept)
    assert again.evaporation == "warmth" and np.array_equal(again.fields["pet"], was.fields["pet"])
    now = exchange.MapGround(lit[2], BOX.bounds, shore=False)
    assert exchange.MapGround.again(now.settings()).evaporation == now.evaporation == "sun"


@pytest.mark.parametrize("degrees", [0, 1, 2, 4])
def test_warmed_weather_sets_ground_forcing_and_pet_form(lit, degrees):
    def drivers(year, rows, columns):
        month = np.ones((len(rows), 12))
        return dict(tas=10 * month, pr=50 * month, sun=5 * month, wind=3 * month,
                    damp=month, dtr=8 * month, lat=rows * 0 + 52, elevation=columns * 0 + 100)

    weather = exchange.Warmed(drivers, degrees)
    ground = exchange.MapGround(lit[2], BOX.bounds, weather=weather, shore=False)
    assert ground.pet_form == "sun"
    v = drivers(0, *ground.squares)
    tas = v["tas"] + degrees
    pet = air.penman_monteith(tas, 8, 5, air.steam(tas) / air.steam(v["tas"]), 3, v["lat"], v["elevation"])
    out = ground.forcing(range(1))
    for field, want in (("pet", pet), ("tas", tas), ("pr", v["pr"])):
        np.testing.assert_allclose(out[field][0][ground.at], want, rtol=1e-6)
    fixed = exchange.Warmed(drivers, degrees, "vapour_pressure")
    other = fixed(0, *ground.squares)["pet"]
    if degrees:
        assert other.sum() > pet.sum()
    else:
        np.testing.assert_array_equal(other, pet)
    with pytest.raises(ValueError, match="humidity"):
        exchange.Warmed(drivers, degrees, "unknown")


def test_average_year_replays_the_sun_store(store, old_store):
    tile = fetch(BOX.bounds, "open", store[0])
    f = tile.fields
    land = f["land_fraction"] > 0
    raw = store[2]
    monthly = exchange.Warmed.monthly
    control = monthly(tile, raw, 0)
    for k in ("tas", "pr", "pet"):
        np.testing.assert_array_equal(control[k], f["pet_sun" if k == "pet" else k])
    for degrees in (0, 1, 2, 4):
        for rain in (0.8, 1, 1.2):
            out = monthly(tile, raw, degrees, rain=rain)
            np.testing.assert_array_equal(out["tas"], control["tas"] + degrees)
            np.testing.assert_array_equal(out["pr"], control["pr"] * rain)
            if rain == 0.8:
                demand = out["pet"]
            np.testing.assert_array_equal(out["pet"], demand)
        if degrees:
            assert demand[land].sum() > control["pet"][land].sum()
    with pytest.raises(ValueError, match="rain"):
        monthly(tile, raw, 0, rain=-1)
    with pytest.raises(ValueError, match="no evaporation"):
        monthly(fetch(BOX.bounds, "open", old_store), raw, 2)
    f["pet_sun"][land] += 1
    with pytest.raises(ValueError, match="reproduce"):
        monthly(tile, raw, 2)


def test_average_weather_replays_ground_and_checks_the_window(store, old_store):
    root, _, raw = store[:3]
    west, south, east, north = BOX.bounds
    bounds = west + 1000, south, east, north - 1000
    tile = fetch(bounds, "open", root)
    average = exchange.Warmed.average
    control = average(tile, raw, 0)
    with pytest.raises(ValueError, match="another store"):
        exchange.MapGround(old_store, bounds, weather=control, shore=False)
    plain = exchange.MapGround(root, bounds, block=2, shore=False)
    ground = exchange.MapGround(root, bounds, block=2, weather=control, shore=False)
    assert ground.pet_form == "sun"
    expected = plain.forcing(range(2))
    got = ground.forcing(range(2))
    for k in ("pr", "pet", "tas", "water_depth", "aet_pet_tm"):
        np.testing.assert_array_equal(got[k], expected[k])
    with pytest.raises(ValueError, match="outside"):
        control(0, np.array([0]), np.array([0]))
    saved = ground.settings()
    exchange.MapGround.again(saved, weather=average(tile, raw, 0))
    for scenario in (average(tile, raw, 2), average(tile, raw, 0, rain=0.8)):
        with pytest.raises(ValueError, match="weather"):
            exchange.MapGround.again(saved, weather=scenario)
