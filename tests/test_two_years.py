"""The guard on the year's water fails when the two years part, whichever way."""

import runpy
from pathlib import Path

import numpy as np
import pytest

CHECK = runpy.run_path(str(Path(__file__).parents[1] / "checks/two_years.py"))
RAIN = np.array([600.0, 700, 900, 1400, 1600, 2500])


@pytest.mark.parametrize(("off", "want"), [([100, 130, 0, 0, 0, 0], True), ([130, 130, 0, 0, 0, 0], False), ([-130, -130, 0, 0, 0, 0], False), ([0, 0, 0, 0, 25, 25], False), ([0] * 6, True)])
def test_it_fails_when_a_band_is_too_far_apart(off, want):
    engine = 0.5 * RAIN
    assert CHECK["held"](CHECK["apart"](engine + np.array(off), engine, RAIN)) is want


def test_a_band_with_no_square_does_not_pass():
    assert not CHECK["held"](CHECK["apart"](RAIN[:4], RAIN[:4], RAIN[:4]))
