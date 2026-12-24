"""Rock and drift units, and what they carry."""

import numpy as np
import pytest

from wold.sources.ground import (
    BEDROCK,
    DRIFT_UNITS,
    ROCK_FLOW,
    ROCK_UNITS,
    SUPERFICIAL,
    drift_unit,
    flows,
    part_till,
    rock_unit,
    transmissivity,
)


@pytest.mark.parametrize(
    ("name", "period", "cls", "unit"),
    [
        ("TRIASSIC ROCKS (UNDIFFERENTIATED)", "TRIASSIC", "sandstone", "permo_triassic_sandstone"),
        ("TRIASSIC ROCKS (UNDIFFERENTIATED)", "TRIASSIC", "mudstone_shale", "mercia_mudstone"),
        ("GALA GROUP", "SILURIAN", "sandstone", "older_hard_rock"),
        ("PRIDOLI ROCKS (UNDIFFERENTIATED)", "SILURIAN", "mudstone_shale", "old_red_wales"),
        ("STRATHMORE GROUP", "DEVONIAN", "sandstone", "old_red_scotland"),
        ("UPPER DEVONIAN ROCKS (UNDIFFERENTIATED)", "DEVONIAN", "mudstone_shale", "mudstone_shale"),
        ("MILLSTONE GRIT GROUP [SEE ALSO MIGR]", "CARBONIFEROUS", "mudstone_shale", "millstone_grit"),
        ("UNNAMED EXTRUSIVE ROCKS, ORDOVICIAN", "ORDOVICIAN", "mafic_igneous", "mafic_igneous"),
        ("THAMES GROUP", "PALAEOGENE", "unconsolidated_tertiary", "tertiary_clay"),
        ("LIAS GROUP", "JURASSIC", "mudstone_shale", "soft_clay"),
        ("LOWER GREENSAND GROUP", "CRETACEOUS", "sandstone", "sandstone"),
    ],
)
def test_rock_units(name, period, cls, unit):
    assert ROCK_UNITS[rock_unit(name, period, BEDROCK.index(cls))] == unit


def test_drift_units_mend_two_classes():
    assert DRIFT_UNITS[drift_unit("RIVER TERRACE DEPOSITS (UNDIFFERENTIATED)", SUPERFICIAL.index("glaciofluvial_sand_gravel"))] == "river_terrace"
    assert DRIFT_UNITS[drift_unit("BRICKEARTH", 0)] == "brickearth"
    assert DRIFT_UNITS[drift_unit("TILL", 1)] == "till"


def test_old_codes_keep_their_meaning():
    assert ROCK_UNITS[: len(BEDROCK)] == tuple(BEDROCK) and DRIFT_UNITS[: len(SUPERFICIAL)] == tuple(SUPERFICIAL) and set(ROCK_FLOW) == set(ROCK_UNITS)


def test_flows():
    rock, drift = np.array([[0, 3]]), np.array([[0, 1]])
    t_drift, t_rock, down = flows(rock, drift)
    assert t_drift.shape == t_rock.shape == down.shape == (1, 2)
    assert t_drift[0, 0] == 0 and np.isinf(down[0, 0])
    assert t_drift[0, 1] == pytest.approx(0.27) and t_rock[0, 1] == 20 and down[0, 1] == pytest.approx(0.027)
    low, _, high = (flows(rock, drift, v)[2][0, 1] for v in ("low", "middle", "high"))
    assert low < down[0, 1] < high
    with pytest.raises(ValueError):
        flows(rock, drift, "most")
    assert transmissivity({"bedrock_class": rock, "superficial_class": drift})[0, 1] == 5


def test_clayey_till_and_banded_clay():
    till, clayey, lake = (DRIFT_UNITS.index(n) for n in ("till", "clayey_till", "lacustrine"))
    assert part_till(np.array([till, till, till, lake]), np.array([0, 2, 3, 5])).tolist() == [till, till, clayey, lake]
    side, _, down = flows(np.zeros(3, int), np.array([till, clayey, lake]))
    assert down[2] < down[1] < down[0] and side[2] / 10 > 50 * down[2]


def test_solid_clay_is_shut_and_thin_drift_carries_little():
    clay, peat, gravel = ROCK_UNITS.index("soft_clay"), DRIFT_UNITS.index("peat"), DRIFT_UNITS.index("river_terrace")
    low, middle, high = (flows(np.array([clay]), np.array([peat]), v)[1][0] for v in ("low", "middle", "high"))
    assert low < middle < high < 0.1
    side = flows(np.zeros(2, int), np.array([peat, gravel]))[0]
    assert side[0] == pytest.approx(0.5 * 2) and side[1] == pytest.approx(3.4 * 10)
