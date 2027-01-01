import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import peat_part
import rock_leak


@pytest.fixture(scope="module")
def part():
    with np.load(peat_part.CHECKS / "peat_map.npz") as m:
        return m["part"]


@pytest.mark.parametrize("other", [0, 2, 3])
def test_one_square_outside_the_building_part_stops_the_read(part, other, tmp_path):
    row, col = (v[:200] for v in np.nonzero(part == 1))
    good = peat_part.building(row, col)
    row, col = row[good], col[good]
    peat_part.only_building(row, col)
    r, c = (v[:1] for v in np.nonzero(part == other))
    with pytest.raises(PermissionError, match="1 squares"):
        rock_leak.soil_peat(
            tmp_path, np.append(row, r), np.append(col, c)
        )  # raises before it looks for the map, which is not there


def test_squares_with_sealed_probes_are_out(part):
    with np.load(peat_part.CHECKS / "peat_depth.npz") as d:
        east, north = map(int, d["square"][d["part"] == 3][0].split("_"))
    row, col = (
        v.ravel()
        for v in np.meshgrid(
            1229 - np.arange(north * 10, north * 10 + 10),
            np.arange(east * 10, east * 10 + 10),
        )
    )
    assert not peat_part.building(row, col).any()
