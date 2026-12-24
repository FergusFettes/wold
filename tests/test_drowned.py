import pytest

from wold.history.drowned import material
from wold.sources.ground import SUPERFICIAL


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
