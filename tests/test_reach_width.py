"""Synthetic reaches only."""

from pathlib import Path
from runpy import run_path

import pytest
import shapely
from shapely.affinity import rotate

measure = run_path(str(Path(__file__).parents[1] / "experiments/reach_width.py"))["measure"]


@pytest.mark.parametrize("angle", [0, 33, 90])
def test_median_ignores_a_short_pool(angle):
    channel = shapely.box(-500, -5, 500, 5)
    pool = shapely.box(-12, -20, 12, 20)
    tree = shapely.STRtree([rotate(channel.union(pool), angle)])
    distance, area, *widths = measure(tree, shapely.Point(0, 0))
    assert distance == 0
    assert area > 11
    assert widths == pytest.approx([10] * 3)


def test_crossings_do_not_span_dry_land():
    water = shapely.MultiPolygon([shapely.box(-500, -5, 500, 5), shapely.box(-500, 12, 500, 20)])
    tree = shapely.STRtree([water])
    assert measure(tree, shapely.Point(0, 0))[3] == pytest.approx(10)
    assert measure(tree, shapely.Point(0, 80)) == [None] * 5


def test_no_width_from_truncated_crossings():
    tree = shapely.STRtree([shapely.box(-500, -200, 500, 200)])
    assert measure(tree, shapely.Point(0, 0))[2:] == [None] * 3
