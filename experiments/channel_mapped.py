"""The build wells' water table over the nearest river on OS Open Rivers, which leaves dry valleys out, in place of the nearest valley line. Nothing is fitted.

uv run --with scipy python experiments/channel_mapped.py RIVERS"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

from wold.sources import Raw
from wold.sources.ground import RIVERS, RIVERS_URL, _all_links

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from c2_4_water_table import pumped  # noqa: E402

warnings.simplefilter("ignore")
at = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/wells.csv"))}
d = np.load(ROOT / "checks/data/wells.npz")
level = d["level"].astype(float)
full = np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan)
on = np.array([at[i]["part"] == "build" for i in d["id"]]) & ~pumped(full)
rows, rock, mean, summer = [at[i] for i in d["id"][on]], d["rock"][on].astype(str), np.nanmean(full[on], (1, 2)), np.nanmean(level[on][..., 5:9], (1, 2))
xy, datum = np.array([[float(r["x"]), float(r["y"])] for r in rows]), np.array([float(r["datum"]) for r in rows])
n = np.load(sys.argv[1])
X, z, km2 = np.c_[(n["cell"] % 13200) * 50.0 + 25, 1_230_000 - (n["cell"] // 13200) * 50.0 - 25], n["z"], n["area_km2"]
tree, dug = _all_links(str(Raw.default().fetch_url("os_open_rivers", RIVERS, RIVERS_URL).resolve()))
lines, valley = np.asarray(tree.geometries), cKDTree(X)
was = np.digitize(datum - summer, [1, 3])


def tell(name, over):
    ok = ~np.isnan(over)
    c, seen = np.digitize(np.maximum(over[ok], 0), [1, 3]), was[ok]
    print(f"{name:34s} right {np.mean(c == seen):.0%}; found", [f"{np.mean(c[seen == i] == i):.0%}" for i in range(3)], "right when said", [f"{np.mean(seen[c == i] == i):.0%}" for i in range(3)], "said wet", int((c == 0).sum()))


print(len(was), "wells", np.bincount(was), f"always deep {np.mean(was == 2):.0%}")
i = valley.query(xy)[1]
tell("nearest valley of 1 km2", datum - z[i])
P = shapely.points(xy)
for name, keep in (("nearest mapped river", np.ones(len(lines), bool)), ("nearest mapped river, not dug", ~np.asarray(dug, bool))):
    sub = lines[keep]
    k = shapely.STRtree(sub).nearest(P)
    foot = shapely.get_coordinates(shapely.line_interpolate_point(sub[k], shapely.line_locate_point(sub[k], P)))
    far, j = valley.query(foot)
    bed = np.where(far < 200, z[j], np.nan)
    tell(name, datum - bed)
    tell("  nearest valley, the same wells", np.where(np.isnan(bed), np.nan, datum - z[i]))
    print("   always deep, the same wells", f"{np.mean(was[~np.isnan(bed)] == 2):.0%}")
    lift, away = mean - bed, np.hypot(*(foot - xy).T)
    print(f"   bed not found at {np.isnan(bed).sum()}")
    for r in ("chalk", "limestone", "sandstone", "mudstone_shale", "unconsolidated_tertiary"):
        q = (rock == r) & ~np.isnan(bed)
        print(f"   {r:24s}{q.sum():4d}  table over the river {np.median(lift[q]):6.1f} ({np.quantile(lift[q], 0.1):6.1f} to {np.quantile(lift[q], 0.9):6.1f}) m, {np.median(away[q]) / 1000:.1f} km away, over it at {np.mean(lift[q] > 0):.0%}")
    near_c, map_c = (np.digitize(np.maximum(v, 0), [1, 3]) for v in (datum - z[i], np.nan_to_num(datum - bed)))
    for r in ("chalk", "limestone", "sandstone", "mudstone_shale", "unconsolidated_tertiary"):
        q = (rock == r) & ~np.isnan(bed)
        print(f"   {r:24s} right: valley {np.mean(near_c[q] == was[q]):.0%}, mapped {np.mean(map_c[q] == was[q]):.0%}, always deep {np.mean(was[q] == 2):.0%};"
              f" wet wells {np.sum(was[q] == 0)}, found by valley {np.sum((near_c[q] == 0) & (was[q] == 0))}, mapped {np.sum((map_c[q] == 0) & (was[q] == 0))}; called wet {np.sum(near_c[q] == 0)}, {np.sum(map_c[q] == 0)}")
