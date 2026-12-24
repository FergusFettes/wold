"""The share of the floodplain by a flood gauge that a dated flood covered, against the rule of flood_reach.yaml.
Floodplain here: 50 m pixels within REACH_M of the gauge whose nearest river pixel (straight line, 10 km2 or more) is the gauge's own river,
no higher over it than its drained area to the 0.3, as the cutter has it.
uv run python experiments/floods_reach.py OUTLINES.gpkg LINES.npz [ROWS.csv]"""

import csv
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from floods_seen import ROOT, gauges
from scipy.spatial import cKDTree
from scipy.stats import norm

from wold import rivers
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

REACH_M, PAD_M, SAME = 2_000, 1_500, 1.5  # SAME: a pixel is the gauge's river if its area is within this factor
ROUGH = {"grass": 0.035, "trees": 0.10}
UNDER_BANK, SPREAD_M = 0.36, 0.6  # of the plain, backswamps.yaml


def over_bank(peak, deep, wide, plain_m, slope, rough):
    """Height (m) of a flood over the bank where the peak is `peak` times the bank's flow (m3/s, first in the pair)."""
    q, times = peak
    if times <= 1:
        return 0.0
    h = np.linspace(0, 10, 4001)
    carries = q * ((deep + h) / deep) ** (5 / 3) + plain_m * h ** (5 / 3) * np.sqrt(slope) / rough
    return float(np.interp(q * times, carries, h))


def share_under(h):
    """The share of the plain a flood `h` over the bank covers; none if it stays in its bed."""
    return np.where(h > 0, norm.cdf(h / SPREAD_M + norm.ppf(UNDER_BANK)), 0.0)


def main() -> None:
    net, raw = rivers.Network.load(sys.argv[2]), Raw.default(download=False)
    big = np.flatnonzero(net.area_km2 >= 10)
    x, y, area, mean = net.x[big], net.y[big], net.area_km2[big], net.mean[big]
    tree = cKDTree(np.c_[x, y])
    size = {r["id"]: float(r["km2"]) for r in csv.DictReader(open(ROOT / "checks/data/flood_basins.csv"))}
    known = {g["id"]: g for g in gauges("build")}
    floods = gpd.read_file(sys.argv[1])
    rows = []
    for (gid, start), some in floods.groupby(["gauge", "start"]):
        if gid not in known or gid not in size:
            continue
        g = known[gid]
        gx, gy = float(g["easting"]), float(g["northing"])
        near = np.array(tree.query_ball_point((gx, gy), 1000), int)
        near = near[np.abs(np.log(area[near] / size[gid])) < np.log(SAME)] if len(near) else near
        if not len(near):
            continue
        at = near[np.abs(np.log(area[near] / size[gid])).argmin()]
        lo = lambda v: np.floor((v - REACH_M) / 50) * 50  # noqa: E731
        grid = Grid("EPSG:27700", 50, lo(gx), lo(gy), lo(gx) + 2 * REACH_M, lo(gy) + 2 * REACH_M)
        z = os_terrain50(raw, grid)
        px, py = np.meshgrid(grid.xmin + 25 + 50 * np.arange(z.shape[1]), grid.ymax - 25 - 50 * np.arange(z.shape[0]))
        _, k = tree.query(np.c_[px.ravel(), py.ravel()])
        k = k.reshape(z.shape)
        ours = np.abs(np.log(area[k] / area[at])) < np.log(SAME)
        inside = np.hypot(px - gx, py - gy) <= REACH_M
        bed = net.z[big][k]
        plain = ours & inside & (z - bed <= area[k] ** 0.3) & np.isfinite(z)
        line = (np.hypot(x - gx, y - gy) <= REACH_M) & (np.abs(np.log(area / area[at])) < np.log(SAME))
        if plain.sum() < 20 or line.sum() < 10:
            continue
        shape = shapely.union_all(shapely.make_valid(some.geometry.values))
        wet = shapely.contains_xy(shape, px, py)
        yearly = np.array([g["q"][g["year"] == v].max() for v in np.unique(g["year"])])
        bank, peak = np.quantile(yearly, 1 / 3), some.peak.max()
        rank = (yearly >= peak).sum() + 0.5
        slope, deep = float(net.slope[big][at]), float(rivers.depth(bank, mean[at], net.slope[big][at]))
        plain_m = plain.sum() * 2500 / (line.sum() * 55)  # 55 m of river a pixel, straight and slanting steps
        h = {n: over_bank((bank, peak / bank), deep, None, plain_m, slope, r) for n, r in ROUGH.items()}
        fine = net.floor[big][k]
        rows.append(dict(gauge=gid, start=start.date(), km2=area[at], times=peak / bank, one_in=(len(yearly) + 1) / rank, plain_km2=plain.sum() * 2.5e-3,
                         wide=(some.flood_caus == "channel capacity exceeded (no raised defences)").all(), photo=some.data_src.isin(["Aerial Photography", "Survey"]).any(),
                         inside=wet[plain].mean(), off=(wet & ours & inside & ~plain).sum() / max((wet & ours & inside).sum(), 1), touches=(wet & plain).any(),
                         h=h["grass"], h_trees=h["trees"], rule=float(share_under(h["grass"])), low=((z - fine <= h["grass"]) & plain).sum() / plain.sum()))
    t = pd.DataFrame(rows)
    print(f"{len(t)} floods at {t.gauge.nunique()} gauges; outline on the plain at {t.touches.sum()}")
    t = t[t.touches]
    if len(sys.argv) > 3:
        t.to_csv(sys.argv[3], index=False)

    def tell(name, m):
        s = t[m]
        if len(s) < 5:
            return print(f"{name:42s}{len(s):4d}")
        q = np.quantile(s.inside, [0.1, 0.5, 0.9])
        miss, all_wet = np.abs(s.rule - s.inside), 1 - s.inside
        print(f"{name:42s}{len(s):4d} {s.gauge.nunique():3d}  inside outline {q[1]:.2f} ({q[0]:.2f} to {q[2]:.2f})  rule {s.rule.median():.2f}  h {s.h.median():.2f} m, trees {s.h_trees.median():.2f}"
              f"  rule within 0.2 {np.mean(miss <= 0.2):.0%}  nearer than all wet {np.mean(miss < all_wet):.0%}  off the plain {s.off.median():.2f}")

    tell("all", t.touches)
    tell("no raised defences", t.wide)
    tell("photographed or surveyed", t.photo)
    tell("no defences, photographed or surveyed", t.photo & t.wide)
    for a, b in ((0, 1), (1, 1.5), (1.5, 2), (2, 9)):
        tell(f"  peak {a} to {b} times the bank's flow", (t.times > a) & (t.times <= b))
    for a, b in ((0, 2), (2, 5), (5, 20), (20, 99)):
        tell(f"  one year in {a} to {b}", (t.one_in > a) & (t.one_in <= b))
    for a, b in ((0, 100), (100, 300), (300, 1000), (1000, 1e5)):
        tell(f"  basin {a:.0f} to {b:.0f} km2", (t.km2 > a) & (t.km2 <= b))
        tell("    and rarer than one in 20", (t.km2 > a) & (t.km2 <= b) & (t.one_in >= 20))


if __name__ == "__main__":
    main()
