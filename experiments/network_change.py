"""Where a new national network gives a river more or less land than an old one (river_arrows.yaml).

Every branch of the old network just above its join or mouth is looked for on the new one: the river within 400 m whose drained area is most alike.
A change that comes down from a branch above is not told again. A place counts as inland, and is told, where the ground is over INLAND_M and the largest river
within a kilometre has changed too: else the water only moved to a channel beside it.

uv run python experiments/network_change.py OLD NEW     some seconds; the largest first"""

import sys

import numpy as np
from pyogrio import read_dataframe
from scipy.spatial import cKDTree
from shapely import STRtree, points

from wold.rivers import Network
from wold.sources import Raw
from wold.sources.ground import RIVERS, RIVERS_URL

LEAST_KM2, SHIFT_KM2, SHARE, NEAR_M, BESIDE_M, INLAND_M = 10.0, 20.0, 0.05, 400.0, 1000.0, 2.0


def branches(n) -> tuple[np.ndarray, np.ndarray]:
    """The last pixel of each branch of LEAST_KM2 or more, upstream first, and for each the branch it runs into, -1 at a mouth."""
    big = n.area_km2 >= LEAST_KM2
    d, ok = n.down, n.down >= 0
    joins = np.bincount(d[ok & big], minlength=n.cell.size) > 1
    last = np.flatnonzero(big & (~ok | joins[np.maximum(d, 0)]))
    of = np.full(n.cell.size, -1)
    of[last] = np.arange(last.size)
    for i in range(n.cell.size - 1, -1, -1):  # each pixel belongs to the next branch end downstream
        if of[i] < 0 and d[i] >= 0:
            of[i] = of[d[i]]
    return last, np.where(d[last] >= 0, of[np.maximum(d[last], 0)], -1)


def main(old: str, new: str) -> None:
    a, b = Network.load(old), Network.load(new)
    last, into = branches(a)
    big = np.flatnonzero(b.area_km2 >= LEAST_KM2 / 4)
    tree = cKDTree(np.stack([b.x[big], b.y[big]], 1))
    was, now = a.area_km2[last].astype(float), np.zeros(last.size)
    at = np.stack([a.x[last], a.y[last]], 1)
    for m, k in enumerate(tree.query_ball_point(at, NEAR_M)):
        if k:
            v = b.area_km2[big[np.array(k)]]
            now[m] = v[np.abs(np.log(v / was[m])).argmin()]
    gain = now - was
    moved = (np.abs(gain) > SHIFT_KM2) | (np.abs(gain) > SHARE * was)
    told, rows = np.zeros(last.size), []
    for m in range(last.size):  # upstream first
        if moved[m] and abs(gain[m]) >= 5 and abs(gain[m] - told[m]) > 0.3 * abs(gain[m]):
            rows.append(m)
        if into[m] >= 0:
            told[into[m]] += gain[m] if moved[m] else 0
    path = Raw.default(download=False).fetch_url("os_open_rivers", RIVERS, RIVERS_URL).resolve()
    g = read_dataframe(f"/vsizip/{path}/Data/oprvrs_gb.gpkg", layer="watercourse_link", columns=["watercourse_name"]).dropna(subset="watercourse_name")
    ends = cKDTree(np.stack([a.x[wide := np.flatnonzero(a.area_km2 >= LEAST_KM2)], a.y[wide]], 1))
    most = lambda n, t, of, m: max((float(n.area_km2[of[k]]) for k in t.query_ball_point(at[m], BESIDE_M)), default=0.0)  # noqa: E731
    kept = []
    for m in rows:
        if a.floor[last[m]] > INLAND_M:
            p, q = most(a, ends, wide, m), most(b, tree, big, m)
            if abs(q - p) > min(SHIFT_KM2, SHARE * p) and abs(q - p) > 5:
                kept.append((m, p, q))
    print(f"{last.size} branches over {LEAST_KM2:g} km2; {moved.sum()} changed, {len(rows)} of them where a change begins, {len(kept)} of those inland")
    beside = {m: (p, q) for m, p, q in kept}
    rows = [m for m, *_ in kept]
    rows = np.array(sorted(rows, key=lambda m: -abs(gain[m])), int)
    name = g.watercourse_name.to_numpy()[STRtree(g.geometry.values).nearest(points(at[rows]))]
    for m, w in zip(rows, name, strict=True):
        print(f"{gain[m]:+7.0f} km2 of {was[m]:6.0f}  {w[:28]:28} {int(at[m, 0])}, {int(at[m, 1])}  ground {a.floor[last[m]]:.0f} m  largest within 1 km {beside[m][0]:.0f} to {beside[m][1]:.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
