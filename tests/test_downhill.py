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
