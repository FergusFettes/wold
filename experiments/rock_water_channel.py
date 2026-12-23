"""How large must a valley be before its channel holds the water table up? Table over the nearest channel that drains enough, by rock, build wells.

uv run --with scipy python experiments/rock_water_channel.py RIVERS"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from c2_4_water_table import pumped  # noqa: E402

warnings.simplefilter("ignore")
at = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/wells.csv"))}
d = np.load(ROOT / "checks/data/wells.npz")
level = d["level"].astype(float)
full = np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan)
on = np.array([at[i]["part"] == "build" for i in d["id"]]) & ~pumped(full)
rows, rock, mean = [at[i] for i in d["id"][on]], d["rock"][on].astype(str), np.nanmean(full[on], (1, 2))
xy, datum = np.array([[float(r["x"]), float(r["y"])] for r in rows]), np.array([float(r["datum"]) for r in rows])
n = np.load(sys.argv[1])
row, col, km2, z = n["cell"] // 13200, n["cell"] % 13200, n["area_km2"], n["z"]
print("table over the channel, m: middle (10 to 90 %); share of wells whose table is over it; middle size of ground over channel less depth")
for need in (1, 3, 10, 30, 100, 300):
    k = km2 >= need
    away, near = cKDTree(np.c_[col[k] * 50.0 + 25, 1_230_000 - row[k] * 50.0 - 25]).query(xy)
    lift = mean - z[k][near]
    print(f"{need:4d} km2")
    for name in ("chalk", "limestone", "sandstone", "mudstone_shale", "unconsolidated_tertiary"):
        q = rock == name
        print(f"   {name:24s}{q.sum():4d}  {np.median(lift[q]):6.1f} ({np.quantile(lift[q], 0.1):6.1f} to {np.quantile(lift[q], 0.9):6.1f})  over {np.mean(lift[q] > 0):.0%}  size {np.median(np.abs(lift[q])):.1f}  {np.median(away[q]) / 1000:.1f} km")
