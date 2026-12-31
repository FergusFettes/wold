"""The rule for which gauges are fit to test wold, on made-up notes and rivers."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import without_towns as wt

from wold import rivers


def note(built, code="", benchmark=False):
    return {"lcm2015-built-up-areas": built, "factors-affecting-runoff": code, "benchmark": benchmark}


@pytest.mark.parametrize(("n", "want"), [(note(0.02), True), (note(0.10), False), (note(0.02, "N"), True), (note(0.02, "E"), False), (note(0.02, "PG"), False),
                                         (note(0.5, "N", True), False), (note(None), False), (note(None, "N"), True), (note(None, "", True), True)])
def test_the_rule(n, want):
    assert wt.fit_to_test(n) is want


def test_the_sets_nest_and_the_rest_is_left_out():
    s = wt.sets_of([note(b, c) for b in (0.0, 0.07, 0.15, 0.3) for c in ("", "N", "S")])
    assert (s["built under 5%"] <= s["built under 10%"]).all() and (s["built under 10%"] <= s["built under 20%"]).all()
    assert (s["left out"] == ~s["built under 10%"]).all()
    assert [int(v.sum()) for v in s.values()] == [12, 2, 4, 6, 1, 2, 3, 8]


def test_the_fit_finds_the_wait_it_was_made_with():
    rng = np.random.default_rng(0)
    whole = 50 + 40 * np.cos(2 * np.pi * (np.arange(12) - rng.uniform(-1, 1, (60, 1))) / 12)
    by = rng.dirichlet(np.ones(4) * 0.4, 60)
    v = by[:, :, None] * whole[:, None]
    real = wt.made_by(np.array([0.9, 0.5, 0.5, 0.4, np.log(120)]), v)
    p = wt.fitted(v, real / real.mean(1, keepdims=True), np.ones(60, bool))
    assert abs(wt.waiting(p, v) - (by @ [0.9, 0.5, 0.5, 0.4]).mean()) < 0.05
    assert 90 < np.exp(p[-1]) < 160
    assert list(rivers.RECORDED)[0] == "chalk"
