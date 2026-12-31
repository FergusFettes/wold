import runpy
from pathlib import Path

import numpy as np

CHECK = runpy.run_path(str(Path(__file__).parents[1] / "checks/engine_rivers.py"))


def test_a_late_year_shows_in_the_months_and_not_in_winter_over_summer():
    year = 1 + 0.8 * np.cos(2 * np.pi * (np.arange(12) - 0.5) / 12)[None]
    late = np.roll(year, 1, 1)
    month, out, within = CHECK["miss"](late, year)
    assert month > 0.13
    assert out < 1.25
    assert within == 1


def test_a_river_dry_in_summer_is_far_out():
    real = np.ones((1, 12))
    made = real.copy()
    made[:, 5:8] = 0
    assert CHECK["miss"](made, real)[1] > 1e6
