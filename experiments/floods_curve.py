"""The share of a plain under water by the rarity of the year's flood, at the build flood gauges, by the rule of flood_reach.yaml. No outline is read.
uv run python experiments/floods_curve.py LINES.npz"""

import csv
import sys

import numpy as np
from floods_reach import REACH_M, ROUGH, SAME, over_bank, share_under
from floods_seen import ROOT, gauges
from scipy.spatial import cKDTree

from wold import rivers
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

DRIER = (1 / 3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)  # share of years with a smaller flood

net, raw = rivers.Network.load(sys.argv[1]), Raw.default(download=False)
big = np.flatnonzero(net.area_km2 >= 10)
x, y, area = net.x[big], net.y[big], net.area_km2[big]
tree = cKDTree(np.c_[x, y])
size = {r["id"]: float(r["km2"]) for r in csv.DictReader(open(ROOT / "checks/data/flood_basins.csv"))}
got = {k: [] for k in ROUGH}
for g in gauges("build"):
    if g["id"] not in size:
        continue
    gx, gy = float(g["easting"]), float(g["northing"])
    near = np.array(tree.query_ball_point((gx, gy), 1000), int)
    near = near[np.abs(np.log(area[near] / size[g["id"]])) < np.log(SAME)] if len(near) else near
    if not len(near):
        continue
    at = near[np.abs(np.log(area[near] / size[g["id"]])).argmin()]
    west, south = (np.floor((v - REACH_M) / 50) * 50 for v in (gx, gy))
    grid = Grid("EPSG:27700", 50, west, south, west + 2 * REACH_M, south + 2 * REACH_M)
    z = os_terrain50(raw, grid)
    px, py = np.meshgrid(grid.xmin + 25 + 50 * np.arange(z.shape[1]), grid.ymax - 25 - 50 * np.arange(z.shape[0]))
    k = tree.query(np.c_[px.ravel(), py.ravel()])[1].reshape(z.shape)
    alike = lambda a: np.abs(np.log(a / area[at])) < np.log(SAME)  # noqa: E731
    plain = alike(area[k]) & (np.hypot(px - gx, py - gy) <= REACH_M) & (z - net.z[big][k] <= area[k] ** 0.3)
    line = (np.hypot(x - gx, y - gy) <= REACH_M) & alike(area)
    if plain.sum() < 20 or line.sum() < 10:
        continue
    peaks = np.quantile([g["q"][g["year"] == v].max() for v in np.unique(g["year"])], DRIER)
    slope = float(net.slope[big][at])
    deep, wide = float(rivers.depth(peaks[0], net.mean[big][at], slope)), plain.sum() * 2500 / (line.sum() * 55)
    for name, rough in ROUGH.items():
        got[name].append([float(share_under(over_bank((peaks[0], p / peaks[0]), deep, None, wide, slope, rough))) for p in peaks])
for name, v in got.items():
    v = np.array(v)
    print(f"{name}: {len(v)} gauges\n  years with less " + " ".join(f"{d:6.2f}" for d in DRIER))
    for what, q in (("middle", 0.5), ("low tenth", 0.1), ("high tenth", 0.9)):
        print(f"  {what:15s} " + " ".join(f"{s:6.2f}" for s in np.quantile(v, q, axis=0)))
