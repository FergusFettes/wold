"""At what drained area a channel starts to carry water, by rock, from the table under it at the build wells (channel_months.yaml).

uv run --with scipy python experiments/channel_months.py RIVERS"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from c2_4_water_table import pumped, summary  # noqa: E402

warnings.simplefilter("ignore")
KINDS = {"chalk": ["chalk"], "limestone": ["limestone"], "sandstone": ["sandstone", "conglomerate_breccia"], "young sands": ["unconsolidated_tertiary"],
         "clay rocks": ["mudstone_shale", "siltstone_heterolithic", "coal_bearing", "evaporite_bearing"]}
at = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/wells.csv"))}
d = np.load(ROOT / "checks/data/wells.npz")
level = d["level"].astype(float)
full = np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan)
on = np.array([at[i]["part"] == "build" for i in d["id"]]) & ~pumped(full)
rows, rock, mean, swing = [at[i] for i in d["id"][on]], d["rock"][on].astype(str), np.nanmean(full[on], (1, 2)), summary(level[on])[2]
summer = np.nanmean(level[on][..., 5:9], (1, 2))
kind = np.array([next((k for k, v in KINDS.items() if r in v), "other") for r in rock])
xy, datum = np.array([[float(r["x"]), float(r["y"])] for r in rows]), np.array([float(r["datum"]) for r in rows])
n = np.load(sys.argv[1])
X, km2, z = np.c_[(n["cell"] % 13200) * 50.0 + 25, 1_230_000 - (n["cell"] // 13200) * 50.0 - 25], n["area_km2"], n["z"]
away, near = cKDTree(X).query(xy)
lift, size = mean - z[near], np.log10(km2[near])
square = np.array([r["square"] for r in rows])
fold = np.array([(int(s.split("_")[0]) * 7 + int(s.split("_")[1]) * 13) % 5 for s in square])


def lad(M, y):
    w = np.ones(len(y))
    for _ in range(200):
        b = np.linalg.lstsq(M * w[:, None], y * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(np.abs(y - M @ b), 0.05))
    return b


names = list(KINDS)
M = np.stack([size, *((kind == k).astype(float) for k in names)], 1)
use = (away < 500) & (kind != "other")


def area(b) -> dict:
    """The drained area at which the mean table meets the bed."""
    return {k: 10 ** (-b[i + 1] / b[0]) for i, k in enumerate(names)}


b = lad(M[use], lift[use])
print(use.sum(), "wells within 500 m of a channel. k", b[0].round(1), "m for ten times the area; meets the bed at, km2", {k: float(round(v, 1)) for k, v in area(b).items()})
for f in range(5):
    q = lad(M[use & (fold != f)], lift[use & (fold != f)])
    print("  left out", f, "k", q[0].round(1), {k: float(round(v, 1)) for k, v in area(q).items()})
for k in names:
    q = use & (kind == k)
    c = lad(np.stack([size[q], np.ones(q.sum())], 1), lift[q])
    print(f"  {k:12s}{q.sum():4d} its own k {c[0]:5.1f}, meets at {10 ** (-c[1] / c[0]):8.1f} km2, half swing {np.median(swing[kind == k]) / 2:.1f} m")

depth = datum - summer
seen = np.digitize(depth, [1, 3])


def tell(name, over):
    c = np.digitize(np.maximum(over, 0), [1, 3])
    print(f"{name:42s} right {np.mean(c == seen):.0%}; found", [f"{np.mean(c[seen == i] == i):.0%}" for i in range(3)], "right when said", [f"{np.mean(seen[c == i] == i):.0%}" for i in range(3)], "said wet", int((c == 0).sum()))


print(f"\nsummer table classes, {len(depth)} wells, {np.bincount(seen)}; always deep {np.mean(seen == 2):.0%}")
tell("over the nearest channel", datum - z[near])
half = {k: np.median(swing[kind == k]) / 2 for k in names}
over, fixed = np.empty(len(depth)), np.empty(len(depth))
for f in range(5):
    q = lad(M[use & (fold != f)], lift[use & (fold != f)])
    A = area(q)
    for k in [*names, "other"]:
        j = np.flatnonzero((fold == f) & (kind == k))
        if not len(j):
            continue
        runs = A.get(k, 1.0) * 10 ** (half.get(k, 0.0) / q[0])  # all year: the lowest month still reaches the bed
        keep = km2 >= max(runs, 1.0)
        i = cKDTree(X[keep]).query(xy[j])[1]
        fixed[j] = datum[j] - z[keep][i]
        # beside a dry channel the table lies under the bed by what the size is short
        under = np.minimum(q[0] * (size[j] - np.log10(A.get(k, 1.0))) - half.get(k, 0.0), 0)
        over[j] = datum[j] - z[near[j]] - under
tell("over the nearest that runs all year, left out", fixed)
tell("over the nearest, less what it is short", over)
