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


def test_ground_that_can_carry_the_water_on_lets_none_up():
    even, none, all_ = (run(replace(SLOPE, under=u), downhill=True) for u in (None, 0 * ONE, 1e6 * ONE))
    foot = NAMES.index("lower_slope")
    assert (none[1]["water_depth"][0, :2, foot] <= all_[1]["water_depth"][0, :2, foot] + 1e-9).all()
    assert (none[0].state["held"] >= all_[0].state["held"] - 1e-9).all() and none[0].state["held"].sum() > all_[0].state["held"].sum()
    for e, _ in (even, none, all_):
        assert np.abs(e.residual()).max() < 1e-6
