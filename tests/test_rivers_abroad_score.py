import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import pandas as pd
import rivers_abroad_score as sc

from wold import rivers

YEAR = 40 + 40 * np.cos(2 * np.pi * np.arange(12) / 12)


def test_waiting_through_the_years_is_the_river_maps_own_wait_when_all_years_are_alike():
    off = np.broadcast_to(YEAR, (2, 6, 12)).copy()
    np.testing.assert_allclose(sc.waited(off, 122.0)[:, -1], rivers.wait(off[:, 0], 122.0), rtol=1e-6)


def test_a_river_is_dropped_by_its_year_alone():
    off, rain = np.full((5, 12, 12), 30.0), np.full((5, 12), 800.0)
    flow = off * np.array([1, 3, 0.1, 1, 1])[:, None, None]
    flow[3, 3:, 4] = np.nan  # three whole years only
    on = sc.whole_years(flow)
    got = sc.drop(rain, off, flow, on)
    assert [int(np.flatnonzero(got[k])[0]) for k in ("too few whole years", "more flow than rain", "under a fifth of what wold leaves")] == [3, 1, 2]
    assert sum(v.sum() for v in got.values()) == 3
    turned = sc.drop(rain, off, flow[..., ::-1], sc.whole_years(flow[..., ::-1]))
    assert all((turned[k] == got[k]).all() for k in got)


def test_the_same_year_does_not_look_at_a_rivers_own_block():
    real = np.ones((4, 12))
    real[0] = YEAR / YEAR.mean()
    np.testing.assert_allclose(sc.same_year(real, np.array(["a", "b", "b", "c"]))[0], 1)


def test_a_small_slow_share_moves_the_table_less():
    off, on = np.broadcast_to(YEAR, (1, 12, 12)).copy(), np.ones((1, 12), bool)
    fast, slow = (sc.store_swing(sc.waited(off, d), d, on)[0] for d in (45.0, 122.0))
    assert 0.42 * slow / fast == pytest.approx(0.62, abs=0.05)


def test_ranges_are_drawn_over_blocks():
    less = np.r_[np.full(50, -1.0), np.full(50, 1.0)]
    mean, low, high = sc.drawn(less, np.r_[np.zeros(50), np.ones(50)])
    assert (mean, low, high) == (0, -1, 1)


@pytest.mark.parametrize("truth", ["wait", "none"])
def test_marks_find_a_wait_only_where_there_is_one(truth):
    rng, n = np.random.default_rng(0), 60
    off = np.maximum(YEAR * rng.lognormal(0, 0.2, (n, 15, 12)), 0) + 5
    b = pd.DataFrame({"set": ["CAMELS-DE"] * n, "block": [str(i // 3) for i in range(n)], "wait": rng.choice([0.36, 0.52], n), "known": True, "snow": 0.05, "chalk_d": np.nan})
    flow = 0.58 * off + 0.42 * sc.waited(off, 122.0) if truth == "wait" else sc.waited(off, 45.0)
    on = np.ones((n, 15), bool)
    got = sc.marks(b, off, on, sc.shape(flow, on), lambda *a: None)
    assert got["a"] == (truth == "wait")
    assert not got["c"]
