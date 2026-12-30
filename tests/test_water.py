"""Water modes, channel starts on chalk, wetness and potential evaporation."""

import numpy as np
import pandas as pd
import pytest
from shapely import LineString
from conftest import BOX, WATERS, X0, Y0

from wold import habitat
from wold.cut import cut
from wold.grid import Grid
from wold.sources.climate import (
    day_length,
    extraterrestrial,
    hargreaves,
    penman_monteith,
    thornthwaite,
)
from wold.sources.ground import dug, os_vmd, os_vmd_natural
from wold.store import fetch

F = Grid("EPSG:27700", 10, X0 + 4000, Y0 + 6000, X0 + 14_000, Y0 + 16_000)


def at(mask, name):
    p = WATERS[name].centroid
    return bool(mask[int((F.ymax - p.y) // F.res), int((p.x - F.xmin) // F.res)])


def test_river_leam_is_not_a_fen_drain():
    names = pd.Series(["River Leam", "RIVER LEAM", "Morton's Leam", "River Leam", ""])
    forms = pd.Series(["inlandRiver"] * 3 + ["canal", "inlandRiver"])
    lines = np.array([LineString([(0, 0), (100, 0)])] * len(names))
    assert dug(names, forms, lines).tolist() == [False, False, True, True, True]


def test_natural_water_drops_what_was_dug(raw):
    now, was = os_vmd(raw, F), os_vmd_natural(raw, F)
    assert all(at(now["inland"], n) for n in WATERS)
    assert {n for n in WATERS if at(was["inland"], n)} == {"mere", "river"}
    assert at(was["removed_reservoir"], "reservoir")
    assert at(was["removed_pool"], "pit")
    assert at(was["removed_drain"], "canal") and at(was["dug"], "canal")
    gone = sum(was[k] for k in was if k.startswith("removed_"))
    assert np.array_equal(was["inland"] + gone, now["inland"])


def test_manifest_records_the_water_mode(raw, tmp_path):
    m = cut(BOX, "open", tmp_path / "n", raw, water="natural", habitat_preset="mosaic")
    assert m["water"] == "natural"
    assert "os_open_names" in m["sources"]
    with pytest.raises(ValueError, match="water mode"):
        cut(BOX, "open", tmp_path / "x", raw, water="mixed")


def test_channels_start_later_on_chalk():
    y, x = np.mgrid[0:400, 0:400] * 25.0
    g = Grid("EPSG:27700", 25, 0, 0, 10_000, 10_000)
    z = 100 + (10_000 - y) * 0.01 + 0.02 * np.abs(x - 5000)
    dry = np.zeros(z.shape, bool)
    water = [habitat.classify(z, g, dry, 300.0, share=habitat.channel_share(np.full(z.shape, c))).water.any(1).argmax()
             for c in (False, True)]
    assert water[0] < water[1]


def test_flats_drain_along_mapped_rivers():
    """A basin with no outlet lower than its floor: water takes the mapped course across it."""
    g = Grid("EPSG:27700", 50, 0, 0, 10_000, 10_000)
    y, x = np.mgrid[0:200, 0:200]
    z = np.where(y < 60, 60.0 - y, -1.0) + np.where(y > 190, 5.0, 0)
    course = x == 120

    def on_course(**kw):
        x, y = (np.concatenate(v) for v in zip(*[p[:2] for p in habitat.context_rivers(z, g, **kw).paths], strict=True))
        flat = (y < 5000) & (y > 500)
        return (np.abs(x - 120.5 * 50)[flat] < 60).mean()

    # Streams still cross the flat to reach the course, so not all of them are on it.
    assert on_course(courses=course) > 0.8 and on_course() < 0.2


def test_wetness_does_not_depend_on_pixel_size():
    y, x = np.mgrid[0:200, 0:200] * 10.0 + 5
    z = 50 + 0.05 * (2000 - y) + 0.1 * np.abs(x - 1000)
    a = habitat.wetness(z, 10, 300.0, 5.0)
    b = habitat.wetness(z.reshape(40, 5, 40, 5).mean((1, 3)), 50, 300.0, 5.0)
    assert np.allclose(a[::5, ::5], b)
    assert 0 <= a.min() and a.max() <= 1
    assert habitat.wetness(z, 10, 300.0, 100.0).mean() < a.mean() < habitat.wetness(z, 10, 900.0, 5.0).mean()


def test_wetness_averaging_follows_the_cell_not_the_box():
    y, x = np.mgrid[0:330, 0:330] * 30.0
    z = 50 + 0.05 * (9900 - y) + 0.1 * np.abs(x - 5000)
    whole, part = habitat.wetness(z, 30, 300.0, 5.0, 33), habitat.wetness(z[:264], 30, 300.0, 5.0, 33)
    assert np.array_equal(whole[:200], part[:200])


def test_wetness_uses_each_cells_own_runoff():
    z = 50 + 0.05 * (2000 - np.mgrid[0:200, 0:200][0] * 10.0)
    wet = np.where(np.mgrid[0:200, 0:200][1] < 100, 300.0, 900.0)
    both = habitat.wetness(z, 10, wet, 50.0)
    assert np.array_equal(both[:, :95], habitat.wetness(z, 10, 300.0, 50.0)[:, :95])
    assert np.array_equal(both[:, 105:], habitat.wetness(z, 10, 900.0, 50.0)[:, 105:])


def test_wetness_varies_by_cell_and_keeps_fixed_classes(store):
    import wold

    root, *_ = store
    w = wold.fetch(BOX.bounds, "open", root).fields["wetness[class]"]
    assert np.all(w[..., 0] == 1) and np.allclose(w[..., 1], 0.3)
    assert np.ptp(w[..., 5]) > 0.01
    r = wold.fetch(BOX.bounds, "open", root).fields["wetness_rescaled[class]"]
    np.testing.assert_allclose(r[..., 2:], w[..., 2:] * habitat.P["wetness_rescale"], rtol=1e-6)
    np.testing.assert_array_equal(r[..., :2], w[..., :2])


def test_evaporation_matches_the_worked_examples_in_fao56():
    assert extraterrestrial(np.array(-20.0), np.array([246.0]))[0] == pytest.approx(32.2, abs=0.1)
    july = hargreaves(np.full(12, 20.7), np.full(12, 11.8), np.array(45.72))[6] / 31
    assert july == pytest.approx(5.0, abs=0.1)


def test_penman_monteith_gives_faos_worked_month():
    """FAO-56, example 17: Bangkok in April, 5.72 mm a day. Its heat into the ground comes from March alone: 0.14 for a rise of 1 degree."""
    tas = np.full(12, 30.2)
    tas[2], tas[4] = 29.2, 31.2
    ten = 2.0 / (4.87 / np.log(67.8 * 10 - 5.42))
    got = penman_monteith(tas, np.full(12, 9.2), np.full(12, 8.5), np.full(12, 2.85), np.full(12, ten), np.array(13 + 44 / 60), np.array(2.0))
    assert got[3] / 30 == pytest.approx(5.72, abs=0.03)
    assert penman_monteith(tas - 40, np.full(12, 5.0), np.zeros(12), np.full(12, 0.3), np.zeros(12), np.array(60.0), np.array(500.0)).min() >= 0


def test_thornthwaite():
    assert np.allclose(day_length(np.array(0.0)), 12)
    # Constant 10 C on the equator: I = 12 * 2^1.514, and PET follows by hand.
    i = 12 * 2**1.514
    a = 6.75e-7 * i**3 - 7.71e-5 * i**2 + 1.792e-2 * i + 0.49239
    assert thornthwaite(np.full(12, 10.0), np.array(0.0))[0] == pytest.approx(16 * (100 / i) ** a * 31 / 30)
    assert np.all(thornthwaite(np.full(12, -5.0), np.array(60.0)) == 0)
    hot = thornthwaite(np.stack([np.full(12, 26.499), np.full(12, 26.501)]), np.zeros(2))[:, 0]
    assert hot[0] == pytest.approx(hot[1], rel=0.03)


def test_climate_fields(store):
    import wold

    root, *_ = store
    f = wold.fetch(BOX.bounds, "open", root).fields
    assert np.allclose(f["dtr"], 8, atol=0.11)
    for k in ("pet", "pet_hargreaves"):
        assert 300 < f[k].sum(-1).mean() < 900
    assert f["rsds"][..., 6].mean() > f["rsds"][..., 0].mean()


def test_burning_does_not_depend_on_the_box():
    import geopandas as gpd
    from shapely.geometry import Polygon

    from wold.sources.ground import _burn

    rng = np.random.default_rng(0)
    p = rng.uniform(0, 4000, (300, 1, 2)) + rng.uniform(-900, 900, (300, 3, 2)) + [398_000, 298_000]
    g = gpd.GeoDataFrame(geometry=[Polygon(np.round(t / 25) * 25) for t in p], crs="EPSG:27700")
    whole = _burn(g, Grid("EPSG:27700", 50, 397_000, 297_000, 403_000, 303_000))
    part = _burn(g, Grid("EPSG:27700", 50, 398_350, 298_150, 401_350, 302_650))
    assert whole.any() and np.array_equal(part, whole[7:97, 27:87])


def test_height_over_the_stream_rises_from_the_valley_floor(store):
    import wold

    f = wold.fetch(BOX.bounds, "open", store[0]).fields
    h, share = f["height_over_stream[class]"], f["site_fraction[class]"]
    floor, lower, mid = ((h[..., k] * share[..., k]).sum() / share[..., k].sum() for k in (3, 4, 5))
    assert 0 <= floor < lower < mid


def test_named_textures_and_gley_reach_the_store(raw, tmp_path):
    from wold.sources.ground import SOIL_TEXTURE, named_textures

    assert [SOIL_TEXTURE[k] for k in named_textures("CLAYEY LOAM TO SANDY LOAM")] == ["clay_loam", "sandy_loam"]
    assert named_textures("PEAT") == named_textures("VARIED") == []
    m = cut(BOX, "open", tmp_path / "a", raw, habitat_preset="mosaic", block=5)
    assert m["fields"]["gleyed_share"]["status"] == "missing" and "Hutton" not in m["licence"]["name"]
    f = fetch(BOX.bounds, root=tmp_path / "a").fields
    west = [SOIL_TEXTURE[int(f[k][0, 0])] for k in ("texture_first", "texture_coarsest")]
    assert west == ["clay_loam", "sandy_loam"] and f["clay_named"][0, 0] == 1 and f["texture_first"][0, -1] == 0
    m = cut(BOX, "open", tmp_path / "b", raw, use={"soil": ["bgs_spmm", "hutton_soils250k"]})
    assert "Hutton" in m["licence"]["name"] and m["licence"]["restrictions"]
    assert fetch(BOX.bounds, root=tmp_path / "b").fields["gleyed_share"][0, 0] == pytest.approx(0.3)


def test_hill_lift_is_the_same_when_basins_are_cut_in_turn(raw, tmp_path):
    for name, scratch in (("whole", None), ("parts", tmp_path)):
        cut(BOX, "open", tmp_path / name, raw, habitat_preset="mosaic", block=5, scratch=scratch)
    a, b = (fetch(BOX.bounds, root=tmp_path / k).fields["hill_lift[class]"] for k in ("whole", "parts"))
    assert np.nanmax(np.abs(a)) > 0.01 and np.allclose(a, b, equal_nan=True)


def test_bands_give_the_same_as_the_whole(raw, tmp_path):
    y = BOX.ymax - 7 * BOX.res
    for name, bands in (("whole", ()), ("bands", (y,))):
        cut(BOX, "open", tmp_path / name, raw, habitat_preset="mosaic", block=5, scratch=tmp_path, bands=bands)
    a, b = (fetch(BOX.bounds, root=tmp_path / k).fields for k in ("whole", "bands"))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(a[k], b[k], err_msg=k)


def test_many_cells_read_as_one_by_one(store):
    from wold.engine.site import read, read_cells

    root = store[0]
    x0, _, _, y1 = BOX.bounds
    at = [(3, 7), (9, 10)]
    one, f = read([root] * 2, [(str(k), x0 + (j + 0.5) * BOX.res, y1 - (i + 0.5) * BOX.res) for k, (i, j) in enumerate(at)])
    many, g = read_cells(root, BOX.bounds, *zip(*at, strict=True))
    for k in ("area", "height", "soil_depth", "texture", "fen"):
        np.testing.assert_array_equal(getattr(one, k), getattr(many, k))
    np.testing.assert_array_equal(f["pr"], g["pr"])


def test_cells_of_a_land_without_geology_are_read(raw, tmp_path):
    from wold.engine.site import read_cells

    cut(BOX, "open", tmp_path, raw, habitat_preset="mosaic", block=5, use={"substrate": [], "soil": []})
    p, f = read_cells(tmp_path, BOX.bounds, [3, 9], [7, 10])
    assert p.rock == ["unknown"] * 2 and not p.bog.any() and not p.fen.any() and set(p.texture.ravel()) == {"loam", "silt_loam"}


def test_wild_water_is_natural_water_where_no_lake_was_dammed(raw):
    from wold.sources.ground import os_vmd_natural, os_vmd_wild

    g = BOX.refine(20)
    a, b = os_vmd_natural(raw, g), os_vmd_wild(raw, g)
    assert not b.pop("dammed_lake").any() and all(np.array_equal(a[k], b[k]) for k in a | b)


def test_a_dammed_lake_shrinks_to_its_heart():
    import shapely

    from wold.sources.ground import heart

    wide, narrow = shapely.box(0, 0, 4000, 2000), shapely.box(4000, 900, 9000, 1100)
    got = heart(shapely.union_all([wide, narrow]), 3.0)
    assert got.area / 1e6 == pytest.approx(3.0, rel=1e-3) and wide.contains(got)


def test_the_table_of_dammed_lakes_is_whole():
    from wold.sources.ground import _dammed

    lakes = _dammed()
    assert len(lakes) == 25 and [k for k, v in lakes.items() if v["km2"] is None] == ["Thirlmere"]
    assert all(0.3 < (v["km2"] or 1) < 40 and 180_000 < v["at"][0] < 360_000 and 500_000 < v["at"][1] < 930_000 for v in lakes.values())


def test_the_coast_takes_its_neighbours_rain_whatever_the_box(raw):
    from wold.cut import ground_block, plan_sources

    box = Grid("EPSG:27700", 1000, X0 + 10_000, Y0 + 6000, X0 + 18_000, Y0 + 12_000)
    part = Grid("EPSG:27700", 1000, X0 + 13_000, Y0 + 7000, X0 + 16_000, Y0 + 10_000)
    plan = plan_sources(box, "britain", None)[1]
    usual, by = ground_block(raw, box, plan)
    new, now = ground_block(raw, box, plan, coast="carried")
    left = ~by["pr"]["hadukgrid"] & (np.nan_to_num(usual["land_fraction"]) > 0)
    assert left.any() and (by["pr"]["hadukgrid"] | left).any()
    for k in new:
        same = np.array_equal(new[k][~left], usual[k][~left], equal_nan=True)
        assert same and (k in ("tas", "pr", "pet", "pet_hargreaves") or np.array_equal(new[k], usual[k], equal_nan=True)), k
    assert np.allclose(new["pr"][left], 84.09, atol=0.05) and np.allclose(usual["pr"][left], 90.0, atol=0.2)
    assert now["pr"]["hadukgrid"][left].all() and not now["pr"]["chelsa_v21"][left].any()
    assert np.allclose(ground_block(raw, part, plan, coast="carried")[0]["pr"], new["pr"][2:5, 3:6], atol=1e-6)
