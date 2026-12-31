"""The two by two on made-up rivers: the story is found where it is true and only there."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import one_table as ot

from wold import rivers

RNG = np.random.default_rng(3)
AREA = np.repeat(np.arange(30), 5)


def soil(autumn):
    """What leaves a soil by month: a wet winter and a dry summer, with more or less in autumn."""
    v = np.array([2.6, 2.2, 1.8, 0.8, 0.4, 0.2, 0.1, 0.2, 0.3, 0.7, 1.2, 1.9]) + autumn * np.array([0, 0, 0, 0, 0, 0, 0.2, 0.5, 0.7, 0.8, 0.5, 0])
    return v * RNG.lognormal(0, 0.05, (150, 12))


def through(v):
    late = 0.36 * rivers.wait(v, 122.0) + 0.64 * v
    return {"45 days": rivers.wait(v, 45.0), "map's rule": late, "45 days on the map's soil": rivers.wait(v, 45.0)}


@pytest.mark.parametrize(("truth", "want"), [("45 days", True), ("map's rule", False)])
def test_the_story_is_found_only_where_true(truth, want):
    grass, honest = soil(0.0), soil(1.0)
    made = {("grass", k): v for k, v in through(grass).items()} | {("honest", k): v for k, v in through(honest).items()}
    if truth == "45 days":
        real = made["honest", "45 days"]
        # grass is so wrong that the quick share helps
        for k in ot.RULES:
            made["grass", k] = real + (0.05 if k == "map's rule" else 0.3) * np.where(np.arange(12) % 2, 1, -1) * real.mean()
    else:
        real = made["honest", "map's rule"]
    real = real * RNG.lognormal(0, 0.03, real.shape)
    month = {k: ot.far(v / v.mean(1, keepdims=True), real / real.mean(1, keepdims=True))[0] for k, v in made.items()}
    assert ot.story(month, AREA, lambda *a: None)["wold's table"] is want


def test_a_dry_summer_is_out_without_limit():
    real = np.ones((1, 12))
    made = np.where(np.isin(np.arange(12), (5, 6, 7)), 0.0, 4 / 3)[None]
    assert ot.far(made, real)[1][0] > 1000


def test_a_square_in_two_basins_has_the_land_of_the_smaller(monkeypatch):
    monkeypatch.setattr(ot, "land_of", lambda ids: np.array([[0.0, 0.0], [1.0, 0.0]]))
    w = np.array([[0.25, 0.25, 0.25, 0.25], [0.0, 0.0, 0.5, 0.5]])
    got = ot.thirst(["a", "b"], w)
    assert np.allclose(got[:2], 1) and np.allclose(got[2:], ot.CROP)


def test_an_even_wait_keeps_the_water_and_matches_small_steps():
    v = soil(0.5)[:3]
    got = ot.even_wait(v, 45.0)
    assert np.allclose(got.sum(1), v.sum(1))
    steps, dt = 200, rivers.YEAR_DAYS / 12
    r, held, out = np.exp(-dt / steps / 45.0), np.zeros(3), np.zeros((3, 12))
    for y in range(8):
        for m in range(12):
            for _ in range(steps):
                gone = (held + v[:, m] / steps / 2) * (1 - r)
                held = held + v[:, m] / steps - gone
                out[:, m] += gone * (y == 7)
    assert np.allclose(got, out, rtol=5e-3)
