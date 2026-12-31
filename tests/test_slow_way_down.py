"""The slow way down on small made-up inflows."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import slow_way_down as sw

RAIN = np.maximum(np.sin(np.arange(3 * 365) / 365 * 2 * np.pi), 0) * 2


@pytest.mark.parametrize("texture", ["sand", "silt_loam"])
def test_no_water_is_lost_and_steady_flow_stays_steady(texture):
    assert sw.column(np.full(400, 0.5), texture, 2.0) == pytest.approx(0.5, abs=1e-6)
    out = sw.column(RAIN, texture, 2.0, turns=12)
    assert out.sum() == pytest.approx(RAIN.sum(), rel=0.01)


def test_each_store_solves_its_own_equation():
    ks, m, holds, _, _ = sw.curve("sand")
    room, wet = holds * 1000, 0.2
    out = sw._drain(np.array([3.0]), 1, room, ks, m, wet)[0]
    assert out == pytest.approx(ks * ((wet * room + 3.0 - out) / room) ** m, rel=1e-6)


def test_days_and_months_agree():
    v = np.random.default_rng(1).gamma(2, 20, (2, 12))
    assert sw.by_month(sw.by_day(v)) == pytest.approx(v, abs=0.05 * v.mean())  # a day astride two months
    assert sw.by_day(v).sum() == pytest.approx(v.sum())


def test_a_free_foot_with_pull_is_near_the_fine_column_in_sand():
    a, b = sw.column(RAIN, "sand", 2.0), sw.box(RAIN, "sand", 2.0, shut=False)
    assert np.abs(a - b).mean() < 0.15 * RAIN.mean()
