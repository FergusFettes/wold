"""3.13 Rivers against OS Open Rivers, both ways, and whether each mapped river runs into the right next one. Mapped rivers steer the
routing, so this tests that they were followed, not that the ground alone would find them."""

import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from rivers_data import network  # noqa: E402

from wold.sources.ground import (  # noqa: E402
    RIVERS,
    RIVERS_URL,
    _all_links,
    _drained_length,
    _network,
)

NEAR_M, KM2, PER_KM2 = 100.0, 10.0, 1.5
CHECK = dict(
    id="3.13", mark="95 % of length within 100 m, both ways, above 10 km2 drained", data=["checks/data/network.txt"],
    licence="Open Government Licence v3 (OS Open Rivers, OS Terrain 50)", kind="open",
    expected="PASS: 97 to 99 % both ways; 95 to 98 % of mapped rivers run into the right next one. After the first look, 74 % one way because rivers ran on over the sea, and cutting them there: 95 to 97 %", levels=["full"], minutes=1,
)


def run(level, data):
    n = network()
    path = str(data.raw.fetch_url("os_open_rivers", RIVERS, RIVERS_URL).resolve())
    (tree, dug), (a, b, km, _) = _all_links(path), _network(path)
    up = _drained_length(a, b, km[:, None])[:, 0]  # km of mapped river upstream, about PER_KM2 a km2
    big = np.flatnonzero((up >= KM2 * PER_KM2) & ~dug)
    lines = tree.geometries[big]
    count = np.maximum((shapely.length(lines) / 50).astype(int), 1)
    of = np.repeat(np.arange(big.size), count)
    along = (np.arange(of.size) - np.repeat(np.cumsum(count) - count, count) + 0.5) / count[of]
    points = shapely.get_coordinates(shapely.line_interpolate_point(lines[of], along, normalized=True))
    xy = np.c_[n.x, n.y]
    ours = cKDTree(xy[n.area_km2 >= KM2 / 2])  # half, so that a river near the limit is not lost to a small difference in area
    mapped = float((ours.query(points, distance_upper_bound=NEAR_M)[0] <= NEAR_M).mean())
    on = np.flatnonzero(n.area_km2 >= KM2)
    pick = np.random.default_rng(0).choice(on, 200_000, replace=False)
    routed = float((tree.query_nearest(shapely.points(xy[pick]), return_distance=True, all_matches=False)[1] <= NEAR_M).mean())
    # Joins: from the middle of a link, our river must pass the middle of the next one.
    after = {}
    for i in np.flatnonzero(up >= KM2 * PER_KM2):
        after.setdefault(a[i], []).append(i)
    pairs = [(i, after[b[i]][0]) for i in big if len(after.get(b[i], ())) == 1]
    pairs = [pairs[k] for k in np.random.default_rng(1).choice(len(pairs), 5000, replace=False)]
    mid = lambda k: shapely.get_coordinates(shapely.line_interpolate_point(tree.geometries[k], 0.5, normalized=True))  # noqa: E731
    first, then = (mid(np.array([p[k] for p in pairs])) for k in (0, 1))
    allp = np.flatnonzero(n.area_km2 >= KM2 / 2)
    away, k = ours.query(first)
    right = 0
    for p, (i, j) in enumerate(pairs):
        at, left = allp[k[p]], int((km[i] + km[j]) * 1000 / 50 * 1.5) + 10
        while left and at >= 0 and np.hypot(*(xy[at] - then[p])) > NEAR_M:
            at, left = n.down[at], left - 1
        right += left > 0 and at >= 0
    value = min(mapped, routed)
    return dict(value=value, unit="share of length within 100 m", better="higher", n=int(of.size), passed=value >= 0.95,
                parts={"mapped_that_we_have": mapped, "ours_that_is_mapped": routed, "right_next_river": right / len(pairs)}, note="tests following, not finding")
