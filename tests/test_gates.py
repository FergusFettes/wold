"""Choke points on made-up ground with known answers."""

import numpy as np
import pytest
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import dijkstra

from wold import gates

RES = 100.0


def walled(gaps, n=100, wall=50):
    """Even ground with a wall across it, open at `gaps`."""
    z = np.ones((n, n))
    z[wall] = np.inf
    for g in gaps:
        z[wall, g - 1:g + 2] = 1
    return z


def test_costs_match_scipy():
    rng = np.random.default_rng(0)
    z = rng.uniform(1, 5, (12, 12))
    z[rng.random(z.shape) < 0.15] = np.inf
    z[0, 0] = 1
    h = rng.uniform(0, 100, z.shape)
    n = z.shape[1]
    m = lil_matrix((z.size, z.size))
    for r in range(n):
        for c in range(n):
            for dr, dc in gates.STEPS:
                a, b = r + dr, c + dc
                if 0 <= a < n and 0 <= b < n and np.isfinite(z[r, c]) and np.isfinite(z[a, b]) and np.isfinite(z[r, b]) and np.isfinite(z[a, c]):
                    even = (z[r, c] + z[a, b]) / 2
                    middle = max(even, min(z[r, b], z[a, c])) if dr and dc else even  # a thin slanting river is not slipped across
                    m[r * n + c, a * n + b] = (even + middle) / 2 * RES * np.hypot(dr, dc) + 3 * abs(h[r, c] - h[a, b])
    np.testing.assert_allclose(gates.spread(z, RES, 0, h, gates.gait(3.0, directions=8), np.empty(0, np.int64))[0], dijkstra(m.tocsr(), indices=0))


def test_one_gap_is_the_only_gate():
    z = walled([30])
    g = gates.gates(z, RES, gates.starts(z, RES), top=3)
    assert abs(g[0].row - 50) * RES <= 250 and abs(g[0].col - 30) * RES <= 250
    assert g[0].lost == pytest.approx(0.5, abs=0.05) and g[1].lost == 0


def test_of_two_gaps_both_are_found_and_shutting_one_sends_ways_to_the_other():
    z = walled([20, 80])
    g = gates.gates(z, RES, gates.starts(z, RES), top=2)
    assert sorted(round(k.col, -1) for k in g) == [20, 80] and all(abs(k.row - 50) <= 2 for k in g)
    assert all(k.lost == 0 and k.extra > 0.05 and k.detour > 1000 for k in g)


def test_open_ground_has_no_gate_worth_the_name():
    z = np.ones((100, 100))
    assert gates.gates(z, RES, gates.starts(z, RES), top=1)[0].extra < 0.02


def test_a_cheap_pass_draws_ways_through_a_ridge():
    r = np.arange(100)[:, None]
    z = 1 + 8 * np.exp(-((r - 50) / 5.0) ** 2) * np.ones((1, 100))
    z[:, 60:64] = 1
    g = gates.gates(z, RES, gates.starts(z, RES), top=1)[0]
    assert abs(g.col - 61.5) * RES <= 300 and abs(g.row - 50) * RES <= 1500


def test_places_stay_put_when_the_box_grows():
    z = np.ones((80, 80))
    at = lambda p, n, x0, y0: {(x0 + (q % n + 0.5) * RES, y0 - (q // n + 0.5) * RES) for q in p}  # noqa: E731
    small = at(gates.starts(z[:40, :40], RES, (2000, 9000)), 40, 2000, 9000)
    assert small <= at(gates.starts(z, RES, (0, 11000)), 80, 0, 11000)


def test_shutting_reruns_only_what_it_must_with_the_same_answer():
    rng = np.random.default_rng(1)
    z = rng.uniform(1, 6, (60, 60))
    h = rng.uniform(0, 60, z.shape)
    p = gates.starts(z, RES, spacing=1500)
    none = np.empty(0, np.int64)
    full = lambda c: np.array([gates.spread(c, RES, i, h, gates.gait(2.0), none)[0][p] for i in p])  # noqa: E731
    rr, cc = np.mgrid[0:60, 0:60]
    for g in gates.gates(z, RES, p, top=4, z=h, climb=2.0):
        hole = gates._round(rr, cc, g.row, g.col, 2.5)
        keep = ~hole.ravel()[p]
        a, b = full(z)[np.ix_(keep, keep)], full(np.where(hole, np.inf, z))[np.ix_(keep, keep)]
        assert g.extra == pytest.approx((b - a).sum() / a.sum(), rel=1e-6)


def test_a_pass_is_found_by_height_alone():
    x = np.arange(100)
    h = 400 * np.exp(-((x[:, None] - 50) / 8.0) ** 2) * (1 - 0.7 * np.exp(-((x[None] - 63) / 4.0) ** 2))
    flat = np.ones((100, 100))
    g = gates.gates(flat, RES, gates.starts(flat, RES), top=1, z=h, climb=8.3)[0]
    assert abs(g.col - 63) * RES <= 300 and abs(g.row - 50) * RES <= 1500
    assert g.kind == "pass" and abs(g.point[0] - 50) <= 1 and abs(g.point[1] - 63) <= 3


def test_a_long_valley_counts_once():
    z = np.full((100, 100), np.inf)
    z[:35], z[65:] = 1, 1
    z[35:65, 48:52] = 1  # 3 km long
    g = gates.gates(z, RES, gates.starts(z, RES), top=5)
    assert g[0].lost > 0.4 and sum(k.lost > 0.4 for k in g) == 1
    assert set(range(38, 63)) <= set(g[0].stretch[:, 0]) and g[0].kind == "narrows"  # the whole valley is the gate


def test_a_ford_is_named_at_the_water():
    z = walled([30])
    z[50, 29:32] = 3  # the only shallow place
    g = gates.gates(z, RES, gates.starts(z, RES), top=1)[0]
    assert g.kind == "ford" and g.point[0] == 50 and 29 <= g.point[1] <= 31


@pytest.mark.parametrize("directions,off", [(8, 0.083), (16, 0.028), (32, 0.014)])
def test_even_ground_is_nearly_round(directions, off):
    z = np.ones((121, 121))
    far = gates.spread(z, RES, 60 * 121 + 60, z, gates.gait(directions=directions), np.empty(0, np.int64))[0].reshape(z.shape)
    r, c = np.mgrid[0:121, 0:121]
    d = np.hypot(r - 60, c - 60) * RES
    over = far[d > 2000] / d[d > 2000] - 1
    assert over.min() > -1e-9 and over.max() < off


@pytest.mark.parametrize("directions", [8, 16, 32])
def test_no_direction_slips_through_a_thin_slanting_wall_or_over_a_river_for_nothing(directions):
    for slope in (1, 2, 3):
        z = np.ones((60, 60))
        for r in range(60):
            z[r, 10 + r // slope if r // slope < 50 else 59] = np.inf
        line = z.copy()
        h = np.zeros_like(z)
        none = np.empty(0, np.int64)
        far = gates.spread(line, RES, 59 * 60, h, gates.gait(directions=directions), none)[0].reshape(z.shape)
        assert not np.isfinite(far[0, 59])
        river = np.where(np.isfinite(z), 1.0, 1 + 1000 / RES)  # a wade costs 1000 m
        far = gates.spread(river, RES, 59 * 60, h, gates.gait(directions=directions), none)[0].reshape(z.shape)
        dry = gates.spread(np.ones_like(z), RES, 59 * 60, h, gates.gait(directions=directions), none)[0].reshape(z.shape)
        assert far[0, 59] - dry[0, 59] > 650


def test_steep_ground_is_walked_round_where_climb_alone_would_go_over():
    r, c = np.mgrid[0:80, 0:80]
    h = 300 * np.exp(-((r - 40) ** 2 + (c - 40) ** 2) / 6.0**2)
    z, none = np.ones((80, 80)), np.empty(0, np.int64)

    def top(walk):
        far, back, _ = gates.spread(z, RES, 40 * 80 + 10, h, walk, none)
        v, high = 40 * 80 + 70, 0.0
        while v >= 0:
            high, v = max(high, h.flat[v]), back[v]
        return high

    assert top(gates.gait(0.5)) > 200 and top(gates.gait(0.5, 19.4)) < 60


def test_traffic_has_no_holes_where_steps_are_long():
    from scipy.ndimage import label

    z = np.ones((60, 60))
    t = gates.traffic(z, RES, np.array([5 * 60 + 5, 35 * 60 + 55]), directions=32)
    assert label(t > 0, np.ones((3, 3)))[1] == 1
