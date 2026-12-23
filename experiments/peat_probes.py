"""England's peat probes, dealt by 10 km square before any depth is read (peat_depth.yaml).

uv run python experiments/peat_probes.py split GPKG       writes checks/data/peat_depth.npz; sealed depths are left out
uv run python experiments/peat_probes.py agree            build only: how many probes fall short, and how far neighbours agree"""

import sqlite3
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree

from wold.cards import deal

OUT = "checks/data/peat_depth.npz"
PARTS = {"build": 1, "test": 2, "sealed": 3}
APART = [(0, 30), (30, 100), (100, 200), (200, 400), (400, 1000), (1000, 3000), (3000, 10000)]


def split(path: str) -> None:
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = db.execute("select fid, geom, pres_ptvis, bott from depth order by fid").fetchall()
    skip = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    xy = np.array([struct.unpack_from("<dd", b, 13 + skip[(b[3] >> 1) & 7]) for _, b, *_ in rows])
    outside = np.load("checks/data/peat_map.npz")["part"][1229 - (xy[:, 1] // 1000).astype(int), (xy[:, 0] // 1000).astype(int)] == 0
    square = np.array([f"{int(x // 1e4)}_{int(y // 1e4)}" for x, y in xy])
    of = deal(square[~outside], "peat depth")
    part = np.array([0 if o else PARTS[of[s]] for s, o in zip(square, outside, strict=True)])
    depth = np.full(len(rows), np.nan)
    ids = [r[0] for r, p in zip(rows, part, strict=True) if p in (1, 2)]
    got = dict(db.execute(f"select fid, dp_peat from depth where fid in ({','.join(map(str, ids))})").fetchall())
    for k, r in enumerate(rows):
        v = got.get(r[0])
        depth[k] = np.nan if v is None else v / 100
    keep = part > 0
    np.savez_compressed(OUT, x=xy[keep, 0], y=xy[keep, 1], part=part[keep], square=square[keep], depth=depth[keep],
                        peaty=np.array([r[2] == "Yes" for r in rows])[keep], bottom=np.array([r[3] == "Yes" for r in rows])[keep])
    print("left out, in a holdout catchment or off the map:", int(outside.sum()))
    for name, k in PARTS.items():
        print(name, len(set(square[part == k])), "squares", int((part == k).sum()), "probes")


def weights(d, on) -> np.ndarray:
    """One vote for each square kilometre, shared among its probes."""
    km = np.array([f"{int(a // 1000)}_{int(b // 1000)}" for a, b in zip(d["x"][on], d["y"][on], strict=True)])
    _, which, n = np.unique(km, return_inverse=True, return_counts=True)
    return 1 / n[which]


def middle(v, w, q=0.5) -> float:
    o = np.argsort(v)
    return float(v[o][np.searchsorted(np.cumsum(w[o]), q * w.sum())])


def agree() -> None:
    d = np.load(OUT)
    on = (d["part"] == 1) & np.isfinite(d["depth"])
    z, bottom, peaty, w = d["depth"][on], d["bottom"][on], d["peaty"][on], weights(d, on)
    print(f"build: {on.sum()} probes in {len(set(d['square'][on]))} squares of 10 km, {w.sum():.0f} of 1 km; depth missing {int(((d['part'] == 1) & ~np.isfinite(d['depth'])).sum())}")
    print("depth, m, each 1 km one vote, at 10, 25, 50, 75, 90 %:", [round(middle(z, w, q), 2) for q in (0.1, 0.25, 0.5, 0.75, 0.9)])
    print("not peaty:", int((~peaty).sum()), "their depths", np.round(np.percentile(z[~peaty], [0, 50, 100]), 2))
    print("bottom not reached:", int((~bottom).sum()), "their depths", np.round(np.percentile(z[~bottom], [0, 25, 50, 75, 100]), 2), "deepest that did", round(float(z[bottom].max()), 2))
    use = bottom & peaty
    p, z, sq = np.c_[d["x"], d["y"]][on][use], z[use], d["square"][on][use]
    pairs = cKDTree(p).query_pairs(APART[-1][1], output_type="ndarray")
    gap, miss = np.hypot(*(p[pairs[:, 0]] - p[pairs[:, 1]]).T), np.abs(z[pairs[:, 0]] - z[pairs[:, 1]])
    print("two peaty probes that reached the bottom: distance, pairs, 10 km squares, middle difference (each 10 km square one vote), share under 0.5 m")
    for a, b in APART:
        k = (gap >= a) & (gap < b)
        _, which, n = np.unique(sq[pairs[k, 0]], return_inverse=True, return_counts=True)
        if len(n):
            v = 1 / n[which]
            print(f"  {a:5d}-{b:<6d}{k.sum():7d}{len(n):4d}   {middle(miss[k], v):.2f}   {np.sum(v * (miss[k] < 0.5)) / v.sum():.2f}")


if __name__ == "__main__":
    {"split": split, "agree": agree}[sys.argv[1]](*sys.argv[2:])
