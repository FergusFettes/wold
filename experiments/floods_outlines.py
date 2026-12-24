"""Deals the dated river flood outlines by the flood gauge beside them, and cuts out the build ones (flood_reach.yaml). For the test part it prints
a count and nothing else; sealed ones are only counted too.
uv run python experiments/floods_outlines.py OUTLINES.gpkg.zip OUT.gpkg"""

import csv
import datetime as dt
import sys
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).parents[1]
NEAR_M, APART_M, DAYS, ROUND = 5_000, 10_000, 3, 0.995  # ROUND: area over that of a circle of the same edge

g = gpd.read_file(f"zip://{sys.argv[1]}", columns=["rec_out_id", "rec_grp_id", "start_date", "end_date", "fluvial_f", "tidal_f", "coastal_f", "flood_caus", "data_src", "data_qual"])
steps = [("all", len(g))]
yes = lambda c: g[c].astype(str).str.lower().isin(["true", "yes", "y", "1", "t"])  # noqa: E731
g = g[yes("fluvial_f") & ~yes("tidal_f") & ~yes("coastal_f") & g.geometry.notna()]
steps.append(("from rivers, not the sea", len(g)))
g["start"] = pd.to_datetime(g.start_date, errors="coerce", utc=True).dt.tz_localize(None)
g = g[g.start.between("1990-10-01", "2020-09-30") & ~((g.start.dt.month == 1) & (g.start.dt.day == 1))]  # the first of January stands for "that year"
steps.append(("with a day, in the years of the flows", len(g)))
g = g[4 * np.pi * g.area / g.length**2 < ROUND]
steps.append(("not a circle", len(g)))
at = list(csv.DictReader(open(ROOT / "checks/data/flood_gauges.csv")))
points = shapely.points([(float(r["easting"]), float(r["northing"])) for r in at])
part = np.array([r["part"] for r in at])
i, j = shapely.STRtree(points).query(g.geometry.values, predicate="dwithin", distance=APART_M)
far = shapely.distance(g.geometry.values[i], points[j])
gauge = np.full(len(g), -1)
for k in np.unique(i):
    m = i == k
    best = j[m][far[m].argmin()]
    if far[m].min() <= NEAR_M and (part[j[m]] == part[best]).all():
        gauge[k] = best
g["gauge"], g["part"] = [at[k]["id"] if k >= 0 else "" for k in gauge], [part[k] if k >= 0 else "" for k in gauge]
g = g[g.part != ""]
steps.append(("by a gauge, and none of another part near", len(g)))
print("; ".join(f"{a}: {n:,}" for a, n in steps))
print("by part:", dict(Counter(g.part)))
g = g[g.part == "build"].copy()


def flow(r) -> float:
    """The highest flow at the gauge within DAYS of the start."""
    p = ROOT / f"data/raw/flows_ea/{r.gauge}.csv"
    if not p.exists():
        return np.nan
    q = [float(b) for a, b in (x.split(",") for x in p.read_text().split()) if abs((dt.date.fromisoformat(a) - r.start.date()).days) <= DAYS]
    return max(q, default=np.nan)


g["peak"] = [flow(r) for r in g.itertuples()]
g = g[g.peak.notna()]
print(f"build, with a flow: {len(g):,} outlines, {g.rec_grp_id.nunique()} events, {g.gauge.nunique()} gauges, {g.groupby(['gauge', 'start']).ngroups} floods at a gauge; with no raised defences {(g.flood_caus == 'channel capacity exceeded (no raised defences)').sum():,}")
g.drop(columns=["start_date", "end_date"]).assign(end=pd.to_datetime(g.end_date, errors="coerce", utc=True).dt.tz_localize(None)).to_file(sys.argv[2], driver="GPKG")
