"""The summer water method on small made-up numbers."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import summer_water as sw


@pytest.fixture
def river():
    rng, r = np.random.default_rng(1), object.__new__(sw.Rivers)
    r.rain = rng.gamma(4, 18, (30, 40, 12))
    winter = np.isin(np.arange(12), (0, 1, 2, 3, 9, 10, 11))
    r.off = np.stack([r.rain * winter * 0.7 * (1 - p) + p * r.rain for p in sw.PAST])
    r.soft, r.dry = r.off[0], np.zeros(r.rain.shape)
    r.on, r.block = np.ones((30, 39), bool), np.repeat([f"b{k}" for k in range(10)], 3)
    r.flow, r.level = None, np.full(30, 0.5)
    return r


def test_made_rivers_are_given_the_real_summer(river):
    for k in sw.KINDS:
        assert river.summer(river.made(k)) == pytest.approx(0.5, abs=0.02), k


def test_rain_going_by_is_a_straight_line_between_the_runs(river):
    assert np.allclose(river.past(np.full(30, 0.1)), river.off[2])
    assert np.allclose(river.past(np.full(30, 0.15)), (river.off[2] + river.off[3]) / 2)


def test_each_kind_is_found_and_so_is_a_mixture(river):
    made = {k: river.made(k) for k in sw.KINDS}
    refs = {k: river.fit(v) for k, v in made.items()}
    rng = np.random.default_rng(2)
    look = lambda v: sw.shares(river.fit(sw.noisy(v, rng)), refs, river.block, 100)[0]  # noqa: E731
    assert look(made["old"])[0] > 0.8
    assert look(made["new"])[1] > 0.8
    assert look(made["steady"])[2] > 0.8
    old, new, _, _ = look((made["old"] + made["new"]) / 2)
    assert 0.3 < old < 0.7 and 0.3 < new < 0.7


def test_shares_add_to_one_and_none_is_below_nought(river):
    refs = {k: river.fit(river.made(k)) for k in sw.KINDS}
    x, _ = sw.shares(-refs["new"], refs, river.block, 50)
    assert x[:3].sum() == pytest.approx(1, abs=1e-3) and (x[:3] >= 0).all() and x[3] > 3
