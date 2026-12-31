"""Floodplain in squares where the river lines have no river: which river does its water reach, and is that the nearest one? (plain_mound.yaml, issue #4). Reads terrain, lines and maps only.

uv run python experiments/plain_unserved.py STORE KINDS.npy RIVERS.npz X0 Y0 X1 Y1     (WOLD_RAW_PATH set)"""

import sys

import numpy as np
from plain_river import Rivers
from scipy.ndimage import distance_transform_edt

from wold import rivers
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import SUPERFICIAL, river_ways
from wold.sources.terrain import os_terrain50
from wold.store import fetch, load_manifest


def main(store, kinds, lines, *box):
    x0, y0, x1, y1 = map(int, box)
    raw, fine = Raw.default(download=False), Grid("EPSG:27700", rivers.RES, x0, y0, x1, y1)
    z = os_terrain50(raw, fine).astype("float32")
    d8 = rivers.directions(z, river_ways(raw, fine, z))
    r = Rivers(store, lines)
    n, side = r.net, round(1000 / rivers.RES)
    top, left, (ny, nx) = round((n.bounds[3] - y1) / rivers.RES), round(x0 / rivers.RES), z.shape
    at = np.full(z.shape, -1)
    row, col = np.divmod(n.cell, n.shape[1])
    on = (row >= top) & (row < top + ny) & (col >= left) & (col < left + nx)
    at[(row - top)[on], (col - left)[on]] = np.flatnonzero(on)
    f = fetch([x0, y0, x1, y1], "open", store).fields
    h = [c["name"] for c in load_manifest(store, "open")["classes"]].index("floodplain")
    plain = np.load(kinds, mmap_mode="r")[top : top + ny, left : left + nx] == h
    big = lambda v: np.repeat(np.repeat(v, side, 0), side, 1)  # noqa: E731
    best = r.best[top // side : (top + ny) // side, left // side : (left + nx) // side]
    want = plain & big((best < 0) & (f["superficial_class"] != SUPERFICIAL.index("peat")))
    i, j = np.nonzero(want)
    met, walked = np.full(len(i), -1), np.zeros(len(i))
    going, step = np.arange(len(i)), {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
    dy, dx = (np.zeros(256, int) for _ in range(2))
    for k, (a, b) in step.items():
        dy[k], dx[k] = a, b
    a, b = i.copy(), j.copy()
    ended = {"left the box": 0, "ends in a pit or the sea": 0}
    for _ in range(4000):
        got = at[a, b] >= 0
        met[going[got]] = at[a, b][got]
        a, b, going = a[~got], b[~got], going[~got]
        if not going.size:
            break
        c = d8[a, b].astype(int)
        u, v = a + dy[c], b + dx[c]
        out = (u < 0) | (v < 0) | (u >= ny) | (v >= nx)
        pit = ~out & (u == a) & (v == b)
        ended["left the box"] += int(out.sum())
        ended["ends in a pit or the sea"] += int(pit.sum())
        go = ~out & ~pit
        walked[going[go]] += rivers.RES * np.hypot(u - a, v - b)[go]
        a, b, going = u[go], v[go], going[go]
    ok = met >= 0
    print(f"{want.sum() * 0.0025:.0f} km2 of such plain in the box; its water meets a river {ok.mean():.0%}, " + ", ".join(f"{k} {v / len(i):.0%}" for k, v in ended.items()))
    print("way to that river, m, quarters", np.quantile(walked[ok], [0.25, 0.5, 0.75]).round(), " its mean flow, m3/s", n.mean[met[ok]].astype(float).round(2)[np.argsort(n.mean[met[ok]])[(np.array([0.25, 0.5, 0.75]) * ok.sum()).astype(int)]])
    near = distance_transform_edt(at < 0, return_distances=False, return_indices=True)
    close = at[near[0][i, j], near[1][i, j]]
    square = distance_transform_edt(best < 0, return_distances=False, return_indices=True)
    by_square = best[square[0][i // side, j // side], square[1][i // side, j // side]]
    under = lambda k: rivers.depth(n.mean[k], n.mean[k], n.slope[k])  # noqa: E731
    for what, k in (("the nearest line", close), ("the largest river of the nearest square that has one", by_square)):
        d = under(k[ok]) - under(met[ok])
        print(f"against {what}: the same pixel's river {np.mean(k[ok] == met[ok]):.0%}; depth at mean flow, m, {np.median(under(k[ok])):.2f} for {np.median(under(met[ok])):.2f}, apart in the middle {np.median(np.abs(d)):.2f}, by over 0.2 m at {np.mean(np.abs(d) > 0.2):.0%}")
    level = z[i[ok], j[ok]] - n.z[met[ok]]
    print("plain over the river it meets, by the 50 m terrain, m, quarters", np.quantile(level, [0.25, 0.5, 0.75]).round(2))


if __name__ == "__main__":
    main(*sys.argv[1:])
