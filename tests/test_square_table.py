"""The square table against its own equation."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import square_table as st

OFF = np.random.default_rng(1).gamma(2, 15, (4, 20, 12))


def test_a_step_is_the_equation():
    s, k = np.array([50.0]), np.array([4000.0])
    for inflow in (0.0, 1.5):
        fine = 50.0
        for _ in range(100_000):
            fine += (inflow - fine**2 / 4000) * 10 / 100_000
        assert st.step(s, np.array([inflow]), k, 10.0)[0] == pytest.approx(fine, abs=1e-3)


@pytest.mark.parametrize("name", list(st.tables()))
def test_no_water_is_lost(name):
    out, held = st.tables()[name](OFF)
    assert out.mean() == pytest.approx(OFF.mean(), rel=0.03) and (held >= 0).all() and (out > -1e-9).all()


def test_its_pace_is_as_said():
    mean = OFF.mean((1, 2)) / st.DAYS
    k = 90**2 * mean
    s = np.sqrt(k * mean)
    later = st.step(s, np.zeros(4), k, 0.01)
    assert np.allclose(-0.01 / np.log(later**2 / s**2), 45, rtol=1e-3)


def test_steady_water_stays_steady():
    out, _ = st.square(np.full((2, 5, 12), 30.0), 1.0)
    assert np.allclose(out, 30)
