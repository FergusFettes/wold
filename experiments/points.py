"""Real weather by year, and the ground, at named points: for a model run over recorded years.

uv run python experiments/points.py points.csv out/prefix --store out/gb/natural --years 1971-2020     (WOLD_RAW_PATH set)

The record is a 4 km node. `_cell` columns move it to the point's own cell: the node's departure from its 1981-2010 mean, on the
store's average year of that period; added for temperatures, multiplied for rain and evaporation. Trends stay in."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from moisture_check import with_height
from pyproj import Transformer

from wold.engine import site
from wold.engine.params import VALUE
from wold.sources import Raw
from wold.sources.records import terraclimate

BASE = (1981, 2010)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("points", type=Path, help="SITEID, SITE_NAME, POINT_X, POINT_Y")
    ap.add_argument("out", type=str)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--years", type=lambda s: [int(v) for v in s.split("-")], default=[1971, 2020])
    a = ap.parse_args()
    site.fetch = with_height
    points = [(r["SITEID"], float(r["POINT_X"]), float(r["POINT_Y"])) for r in csv.DictReader(open(a.points))]
    p, f = site.read([a.store] * len(points), points)
    to, raw = Transformer.from_crs(27700, 4326, always_xy=True), Raw.default()
    with ThreadPoolExecutor(4) as pool:
        met = list(pool.map(lambda q: terraclimate(raw, *to.transform(*q[1:])), points))
    weather, ground = [], []
    for j, ((name, *_), c) in enumerate(zip(points, met, strict=True)):
        c = c | {"tmin": 2 * c["tas"] - c["tmax"]}
        base = (c["years"] >= BASE[0]) & (c["years"] <= BASE[1])
        mean = {k: c[k][base].mean(0) for k in ("tas", "tmax", "tmin", "pr", "pet")}
        cell = {k: f["tas"][j] + c[k] - mean["tas"] for k in ("tas", "tmax", "tmin")} | {k: f[k][j] * c[k] / mean[k] for k in ("pr", "pet")}
        for i in np.flatnonzero((c["years"] >= a.years[0]) & (c["years"] <= a.years[1])):
            for m in range(12):
                weather.append({"site": name, "year": int(c["years"][i]), "month": m + 1} | {k: c[k][i, m] for k in mean} | {f"{k}_cell": cell[k][i, m] for k in mean})
        for h, habitat in enumerate(p.habitats):
            if p.area[j, h] > 0:
                d = p.soil_depth[j, h]
                ground.append({"site": name, "elevation_m": f["elevation"][j], "habitat": habitat, "share": p.area[j, h], "soil_depth_m": d,
                               "storage_mm": d * VALUE["awc_mm_m"], "wetness": p.wetness[j, h], "base_status": f["base_status[class]"][j, h], "rock": f["rock"][j], "cover": f["cover"][j]})
    w, g = pd.DataFrame(weather), pd.DataFrame(ground)
    w.round(2).to_csv(f"{a.out}-weather.csv", index=False)
    g.round(3).to_csv(f"{a.out}-ground.csv", index=False)
    y = w.groupby(["site", "year"]).agg(tas=("tas", "mean"), tas_cell=("tas_cell", "mean"), pr=("pr", "sum"), pr_cell=("pr_cell", "sum"), pet=("pet", "sum"), pet_cell=("pet_cell", "sum")).groupby("site").mean()
    print(y.join(g.groupby("site").apply(lambda q: pd.Series({"m": q.elevation_m.iloc[0], "soil": np.average(q.soil_depth_m, weights=q.share)}), include_groups=False)).round(2).to_string(), "\n", w.isna().sum().sum(), "gaps")


if __name__ == "__main__":
    main()
