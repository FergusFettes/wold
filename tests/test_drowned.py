import numpy as np
import pytest

from wold.history.drowned import ALSO, BORROWED, CLIMATE, SET, SINCE, fill, material
from wold.sources.ground import DRIFT_UNITS, SUPERFICIAL


@pytest.mark.parametrize(("text", "what"), [
    ("From Swallow Hole sheet: firm to stiff, gravelly, sandy and clay, matrix-supported diamictons", "till"),
    ("From Silver Well sheet: greyish-brown glaciomarine and glaciolacustrine clays and diamictons", "glaciolacustrine"),
    ("From Cardigan Bay sheet: Chaotic Facies - coarse sands and gravels with local provings of till", "glaciofluvial_sand_gravel"),
    ("From Indefatigable sheet: basal infill of gravelly coarse sands. Overlying sediments comprise glacio-lacustrine clays", "glaciolacustrine"),
    ("From Swallow Hole sheet: lower member - firm diamicton. Upper member - soft, slightly sandy and pebbly mud.", "glaciolacustrine"),
])  # fmt: skip
def test_a_unit_is_what_its_upper_part_is_called_first(text, what):
    assert SUPERFICIAL[material(text)] == what


def test_a_unit_with_no_description_says_nothing():
    assert material("Not applicable") == material(None) == -1


def country(n=40):
    """Till, alluvium and sand by turns in rows, the last four rows drowned; and what the sea floor is said to be, drawn on over the land as something else."""
    sup = np.tile(np.array([SUPERFICIAL.index(k) for k in ("till", "alluvium", "glaciofluvial_sand_gravel")]), n)[:n, None] * np.ones((1, n))
    gone = np.zeros((n, n), bool)
    gone[-4:] = True
    floor = np.full((n, n), SUPERFICIAL.index("till"))
    floor[-2:] = SUPERFICIAL.index("glaciolacustrine")
    return sup, gone, floor


def test_lenders_are_of_the_borrowers_own_drift():
    sup, gone, floor = country()
    n, rng = sup.shape[0], np.random.default_rng(3)
    many = {"site_fraction[class]": 8, "soil_depth[class]": 8, "wetness[class]": 8, "height_over_stream[class]": 8, "wetness_rescaled[class]": 8, "base_status[class]": 8, "hill_lift[class]": 8}
    f = {k: np.ones((n, n, many[k])) if k in many else np.ones((n, n)) for k in (*BORROWED, *SET)} | {k: np.ones((n, n, 12)) for k in CLIMATE}
    f["superficial_class"], f["open_water_fraction"], f["elevation"] = sup, np.zeros((n, n)), np.full((n, n), 20.0)
    f["bedrock_class"] = sup.copy()  # so that a lender shows its own drift
    got = fill(f, gone, np.full((n, n), 5.0), floor, rng.random((n, n)), np.arange(n * n).reshape(n, n))
    lent, clay = got["bedrock_class"][gone], floor[gone] == SUPERFICIAL.index("glaciolacustrine")
    assert (lent[~clay] == SUPERFICIAL.index("till")).all()
    assert not np.isin(lent[clay], SINCE).any() and len(np.unique(lent[clay])) == 2
    assert np.array_equal(got["superficial_class"][~gone], sup[~gone])
    with pytest.raises(ValueError, match="stream_flow"):
        fill(f | {"stream_flow": np.ones((n, n))}, gone, sup, floor, sup, sup)


def test_units_and_parts_come_with_the_slopes():
    sup, gone, floor = country()
    n, rng = sup.shape[0], np.random.default_rng(3)
    assert list(DRIFT_UNITS[: len(SUPERFICIAL)]) == list(SUPERFICIAL)
    f = {k: np.ones((n, n, 8) if "[class]" in k else (n, n)) for k in (*BORROWED, *SET)} | {k: np.ones((n, n, 12)) for k in CLIMATE}
    each = np.arange(n * n, dtype=float).reshape(n, n)  # every square's own number, to follow a lender by
    f |= {k: np.repeat(each[..., None], 5, -1) if k.startswith("part") else each.copy() for k in ALSO} | {"slope": each.copy()}
    f["superficial_class"], f["open_water_fraction"], f["elevation"] = sup, np.zeros((n, n)), np.full((n, n), 20.0)
    f["drift_unit"] = np.where(sup == SUPERFICIAL.index("till"), DRIFT_UNITS.index("clayey_till"), sup)
    f["dammed_lake"] = np.ones((n, n))
    got = fill(f, gone, np.full((n, n), 5.0), floor, rng.random((n, n)), each.astype(int))
    clay = floor[gone] == SUPERFICIAL.index("glaciolacustrine")
    assert (got["part_drain"][gone] == got["slope"][gone][:, None]).all() and (got["rock_unit"][gone] == got["slope"][gone]).all()
    assert (got["drift_unit"][gone][~clay] == DRIFT_UNITS.index("clayey_till")).all() and (got["drift_unit"][gone][clay] == DRIFT_UNITS.index("glaciolacustrine")).all()
    assert (got["dammed_lake"][gone] == 0).all() and (got["dammed_lake"][~gone] == 1).all()
