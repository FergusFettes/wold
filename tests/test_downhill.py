"""Water that a slope sheds runs on to the ground below it."""

from dataclasses import replace

import numpy as np
import pytest
from test_engine import PET, PR, TAS

from wold.engine import Engine, Places

NAMES = ["riverbank", "floodplain", "lower_slope", "upper_slope"]
AREA = np.array([[0.05, 0.15, 0.4, 0.4], [0.05, 0.0, 0.35, 0.6], [0.05, 0.15, 0.0, 0.8]])
ONE = np.ones(AREA.shape)
SLOPE = Places(["whole", "no plain", "gap"], NAMES, AREA, 0.6 * ONE, np.tile([0.3, 0.6, 5.0, 30.0], (3, 1)), 0 * ONE, np.full(AREA.shape, "loam"),
               slope=0.1 * ONE, to_channel=np.full(3, 250.0), perch=0.6 * ONE, perch_leak=0.5 * ONE)


def run(p, soil="simple", table="simple", years=4, **how):
    e = Engine(p, [soil], [table], ["off"], cover="grass", **how)
    more = {"flow": np.full((1, 3, 12), 60.0)} if table == "limited" else {}
    for _ in range(years):
        y = e.year({"tas": TAS[None], "pr": PR[None], "pet": PET[None]} | more)
    return e, y


@pytest.mark.parametrize("soil", ["simple", "fine", "detailed"])
@pytest.mark.parametrize("table", ["simple", "river", "limited"])
@pytest.mark.parametrize("level", ["mean", "start"])
def test_no_water_is_made_or_lost(soil, table, level):
    e, _ = run(SLOPE, soil, table, downhill=True, level=level)
    assert np.abs(e.residual()).max() < 1e-6


def test_the_foot_is_wetter_and_the_top_no_wetter():
    off, on = run(SLOPE)[1]["water_depth"][0], run(SLOPE, downhill=True)[1]["water_depth"][0]
    foot, top = NAMES.index("lower_slope"), NAMES.index("upper_slope")
    assert (on[:2, foot] <= off[:2, foot] + 1e-9).all() and (on[:2, foot] < off[:2, foot] - 0.01).any()
    # over its own layer; the table far below is shared by the place, and stands a little higher
    np.testing.assert_allclose(np.minimum(on[:, top], 0.6), np.minimum(off[:, top], 0.6), atol=1e-9)


def test_water_passes_over_a_kind_of_ground_that_is_not_there():
    plain = NAMES.index("floodplain")
    off, on = run(SLOPE)[1]["water_depth"][0, 2, plain], run(SLOPE, downhill=True)[1]["water_depth"][0, 2, plain]
    assert (on <= off + 1e-9).all() and (on < off - 0.01).any()


def test_parts_of_a_kind_stand_side_by_side():
    halves = np.concatenate([AREA[:, :3], AREA[:, 3:] / 2, AREA[:, 3:] / 2], 1)
    wide = {k: np.concatenate([getattr(SLOPE, k), getattr(SLOPE, k)[:, 3:]], 1) for k in ("soil_depth", "height", "wetness", "texture", "slope", "perch", "perch_leak")}
    split = replace(SLOPE, habitats=[*NAMES, "upper_slope, tight 1"], area=halves, **wide)
    whole, parts = run(SLOPE, downhill=True)[1]["water_depth"][0], run(split, downhill=True)[1]["water_depth"][0]
    np.testing.assert_allclose(parts[:, :4], whole, atol=1e-9)
    np.testing.assert_allclose(parts[:, 4], whole[:, 3], atol=1e-9)


def test_the_order_of_habitats_does_not_matter():
    back = [3, 1, 0, 2]
    turned = replace(SLOPE, habitats=[NAMES[i] for i in back], **{k: getattr(SLOPE, k)[:, back] for k in ("area", "soil_depth", "height", "wetness", "texture", "slope", "perch", "perch_leak")})
    a, b = (run(p, downhill=True)[1]["water_depth"][0] for p in (SLOPE, turned))
    np.testing.assert_allclose(b, a[:, back], atol=1e-9)


def test_deep_flow_can_bypass_the_pan_while_shallow_flow_still_arrives():
    _, alone = run(SLOPE)
    both, y = run(SLOPE, downhill=True)
    shallow, z = run(SLOPE, downhill=True, bypass_perch=True)
    assert shallow.settings()["bypass_perch"]
    assert np.abs(shallow.residual()).max() < 1e-7
    foot = NAMES.index("lower_slope")
    depth = [out["water_depth"][0, 0, foot].mean() for out in (y, z, alone)]
    assert depth[0] < depth[1] < depth[2]
    assert shallow.sent[0, 0].sum() > both.sent[0, 0].sum()


def test_bypass_requires_downhill():
    with pytest.raises(ValueError, match="downhill"):
        run(SLOPE, bypass_perch=True)


@pytest.mark.parametrize("tight", [True, False])
def test_local_length_changes_only_the_selected_drainage_time(tight):
    p = replace(SLOPE, slope=0 * ONE)
    if tight:
        p = replace(p, tight=ONE.astype(bool), perch=None)
    length = np.full_like(ONE, np.nan)
    length[:, 2] = 250  # half the full length on flat ground gives a quarter of the time
    original, before = run(p, downhill=True)
    local, after = run(replace(p, slab_length=length), downhill=True)
    expected = original._seep.copy()
    expected[:2, 2] /= 4  # third place has no lower slope
    np.testing.assert_allclose(local._seep, expected)
    assert np.any(after["water_depth"] != before["water_depth"])
    assert np.abs(local.residual()).max() < 1e-7


@pytest.mark.parametrize("bad", [ONE * np.inf, -ONE, 0 * ONE, ONE[:, 0]])
def test_invalid_local_length(bad):
    with pytest.raises(ValueError, match="slab_length"):
        run(replace(SLOPE, slab_length=bad))


def merge_cells(p):
    from wold.engine.squares import squares

    return squares(p, [1, 1, 1], [0, 0, 2000, 1000], 100, [0, 0, 0], [0, 1, 10]).places


@pytest.mark.parametrize("field", ["slab_length", "slab_k"])
def test_sparse_drainage_in_squares(field):
    from wold.engine.params import TEXTURES

    p = replace(SLOPE, to_channel=np.array([100.0, 300.0, 250.0]))
    sparse = np.full_like(ONE, np.nan)
    sparse[0, 2] = 90 if field == "slab_length" else 0.9
    merged = merge_cells(replace(p, **{field: sparse}))
    fallback = 600 if field == "slab_length" else TEXTURES["loam"][2] / 1000
    values = getattr(merged, field)
    assert values[0, 2] == pytest.approx((0.4 * sparse[0, 2] + 0.35 * fallback) / 0.75)
    assert np.isnan(values[1]).all() and np.isnan(values[0, 3])
    e = Engine(merged, ["simple"], ["simple"], ["off"], cover="grass", downhill=True)
    explicit = sparse.copy()
    explicit[1, 2] = fallback
    reference = merge_cells(replace(p, **{field: explicit}))
    other = Engine(reference, ["simple"], ["simple"], ["off"], cover="grass", downhill=True)
    weather = {"tas": TAS[None, :2], "pr": PR[None, :2], "pet": PET[None, :2]}
    np.testing.assert_array_equal(e.year(weather)["water_depth"], other.year(weather)["water_depth"])
    assert np.abs(e.residual()).max() < 1e-7


@pytest.mark.parametrize("bad", [ONE * np.inf, -ONE, 0 * ONE, ONE[:, 0]])
def test_merging_cannot_mask_invalid_lengths(bad):
    with pytest.raises(ValueError, match="slab_length"):
        merge_cells(replace(SLOPE, slab_length=bad))


def test_missing_channel_distance_uses_other_cells_in_same_square():
    length = np.full_like(ONE, np.nan)
    length[0, 2] = 90
    p = replace(SLOPE, to_channel=np.array([100.0, np.nan, 250.0]), slab_length=length)
    assert merge_cells(p).slab_length[0, 2] == pytest.approx((0.4 * 90 + 0.35 * 200) / 0.75)


def test_slope_length_changes_only_downhill_drainage():
    p = replace(SLOPE, slab_length=100 * ONE)
    short = replace(p, slope_length=10 * ONE)
    flat = replace(short, slope=0 * ONE)

    def rate(site):
        return 1 / Engine._slab(site, site.soil_depth)["seep_days"]
    np.testing.assert_allclose(rate(short) - rate(flat), 10 * (rate(p) - rate(flat)))
    np.testing.assert_array_equal(rate(flat), rate(replace(flat, slope_length=None)))
    np.testing.assert_array_equal(rate(p), rate(replace(p, slope_length=ONE * np.nan)))
    with pytest.raises(ValueError, match="slope_length"):
        rate(replace(p, slope_length=-ONE))
    e, _ = run(short, downhill=True)
    assert np.abs(e.residual()).max() < 1e-7


def test_merged_lengths_use_each_cells_fallback():
    length = np.full_like(ONE, np.nan)
    length[0, 2] = 90
    slope = np.full_like(ONE, np.nan)
    slope[1, 2] = 30
    p = replace(SLOPE, to_channel=np.array([100., 0., 250.]), slab_length=length, slope_length=slope)
    merged = merge_cells(p)
    assert merged.slab_length[0, 2] == pytest.approx((0.4 * 90 + 0.35 * 2) / 0.75)
    assert merged.slope_length[0, 2] == pytest.approx((0.4 * 90 + 0.35 * 30) / 0.75)
    assert np.isnan(merged.slope_length[1]).all()


@pytest.mark.parametrize("bad", [np.arange(1., 5.), ONE[:, :1], ONE * np.inf, -ONE * np.inf])
def test_conductivity_cannot_broadcast_or_silently_revert_to_texture(bad):
    p = replace(SLOPE, slab_k=bad)
    for build in (run, merge_cells):
        with pytest.raises(ValueError, match="slab_k"):
            build(p)


def test_sparse_conductivity_changes_only_one_drainage_time():
    from wold.engine.params import TEXTURES

    sparse = np.full_like(ONE, np.nan)
    sparse[0, 2] = 2 * TEXTURES["loam"][2] / 1000
    original, _ = run(SLOPE)
    local, _ = run(replace(SLOPE, slab_k=sparse))
    expected = original._seep.copy()
    expected[0, 2] /= 2
    np.testing.assert_allclose(local._seep, expected)
    assert np.abs(local.residual()).max() < 1e-7


@pytest.mark.parametrize("field", ["slab_length", "slope_length", "slab_k"])
def test_local_drainage_survives_ground_per_run(field):
    local = np.full_like(ONE, np.nan)
    local[0, 2] = 0.9 if field == "slab_k" else 90
    p = replace(SLOPE, **{field: local})
    e = Engine(p, ["simple"] * 2, ["simple"] * 2, ["off"] * 2, cover="grass")
    before = e._seep.copy()
    e.reshape(soil_depth=np.stack([p.soil_depth, p.soil_depth / 2]))
    np.testing.assert_array_equal(e._seep[0], before)
    assert e._seep[1, 0, 2] > before[0, 2]
    assert np.abs(e.residual()).max() < 1e-7
