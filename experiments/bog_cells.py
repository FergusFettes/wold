"""Whether a square's peat lies on the 100 m cells that drain slowest (bog_cells.yaml).

uv run python experiments/bog_cells.py STORE CELLS_DIR LANDIS_FOLDER     CELLS_DIR: a folder of 100 m stores named WEST-SOUTH; building borings; seconds"""

import sys
from pathlib import Path

import numpy as np
from hill_held import table

from wold.history.guard import BRITAIN
from wold.store import fetch

HILL_M, SIDE = 200, 20_000


def ahead(score, peat, square):
    """For each square with both, the chance that a peat boring scores under another, and its borings."""
    out = []
    for s in np.unique(square):
        a, b = score[(square == s) & peat], score[(square == s) & ~peat]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) and len(b):
            d = b[:, None] - a[None]
            out.append((s, ((d > 0) + 0.5 * (d == 0)).mean(), len(a) + len(b)))
    return np.array(out)


def main(store, cells, landis):
    high = fetch(BRITAIN, "open", store, groups=None).fields["elevation"]
    rows = [(int(q["EASTING"]), int(q["NORTHING"]), str(q["SUBGROUP"]).startswith("10")) for q in table(Path(landis) / "AUGERsite.build.jsonl") if q["EASTING"] and str(q["SUBGROUP"])[:1].isdigit()]
    e, n, peat = (np.array(v) for v in zip(*rows, strict=True))
    score, square, block, is_peat = {}, [], [], []
    for box in sorted(p for p in Path(cells).iterdir() if p.is_dir()):
        west, south = (int(v) for v in box.name.split("-"))
        on = (e >= west) & (e < west + SIDE) & (n >= south) & (n < south + SIDE)
        on[on] = high[1229 - n[on] // 1000, e[on] // 1000] > HILL_M
        f = fetch((west, south, west + SIDE, south + SIDE), "open", box).fields
        i, j = (south + SIDE - 1 - n[on]) // 100, (e[on] - west) // 100
        mean = lambda k: np.nanmean(np.where(np.isfinite(f[k][i, j]), f[k][i, j], np.nan), -1)  # noqa: E731, B023
        got = {"slope over way": mean("part_drain"), "slope alone": mean("part_slope"), "way alone, near first": mean("part_to_hollow"), "height, high first": -f["elevation"][i, j],
               "wetness, wet first": -np.nansum(f["wetness[class]"][i, j] * f["site_fraction[class]"][i, j], -1)}  # fmt: skip
        for k, v in got.items():
            score.setdefault(k, []).append(v)
        square.append(n[on] // 1000 * 1000 + e[on] // 1000)
        block.append(np.full(on.sum(), west // 1000 * 1000 + south // 1000))
        is_peat.append(peat[on])
    square, block, is_peat = (np.concatenate(v) for v in (square, block, is_peat))
    print(f"{len(square)} borings over {HILL_M} m in {len(np.unique(block))} boxes, {is_peat.sum()} on peat")
    of = {s: b for s, b in zip(square, block, strict=True)}
    drawn = {}
    for k, v in score.items():
        a = ahead(np.concatenate(v), is_peat, square)
        by = np.array([of[s] for s in a[:, 0]])
        rng, names = np.random.default_rng(0), np.unique(by)
        boot = []
        for _ in range(1000):
            q = np.concatenate([rng.choice(np.flatnonzero(by == b), (by == b).sum()) for b in rng.choice(names, len(names))])
            boot.append(np.average(a[q, 1], weights=a[q, 2]))
        drawn[k] = np.array(boot)
        print(f"  {k:24s} {np.average(a[:, 1], weights=a[:, 2]):.3f}  [{np.percentile(boot, 5):.3f} {np.percentile(boot, 95):.3f}]  {len(a)} squares; by box", {int(b): round(float(np.average(a[by == b, 1], weights=a[by == b, 2])), 2) for b in names})
    d = drawn["slope alone"] - drawn["slope over way"]
    print(f"  slope alone less the rule: {np.percentile(d, 5):.3f} to {np.percentile(d, 95):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
