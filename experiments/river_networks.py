"""The two national river networks as they lie on disk, side by side on the build gauges (river_networks.yaml).

uv run python experiments/river_networks.py BASINS.npz NAME=NETWORK.npz ...     half a minute; the archive's flows in data/raw/nrfa"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from river_months import score
from scipy.spatial import cKDTree

from wold.rivers import Network
from wold.sources.climate import DAYS

RAW, HERE = Path.home() / "worldtree/personal/wold/data/raw/nrfa", Path(__file__).parents[1]
NEAR_M, ALIKE, SUMMER = 1500.0, 1.5, slice(5, 9)  # as checks/rivers_data.py; June to September
DRAWS = 2000


def main(basins: str, *named: str) -> None:
    rows = [r for r in csv.DictReader(open(HERE / "checks/data/river_gauges.csv")) if r["part"] == "build"]
    total = {}
    for r in csv.DictReader(open(RAW / "monthly_build.csv")):
        total.setdefault((r["id"], int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
    seen = np.array([[np.mean(total.get((r["id"], m), [np.nan])) for m in range(12)] for r in rows])
    km2, x, y = (np.array([float(r[k]) for r in rows]) for k in ("area_km2", "easting", "northing"))
    d = np.load(basins)
    rain = dict(zip((str(int(i)) for i in d["id"]), (d["km2"] / d["km2"].sum(1, keepdims=True)) @ np.nan_to_num(d["pr"].sum(1)), strict=True))
    rain = np.array([rain.get(r["id"], np.nan) for r in rows])
    flows, at = {}, None
    for name, path in (v.split("=", 1) for v in named):
        n = Network.load(path)
        if at is None:  # both hold the same pixels
            big = np.flatnonzero(n.area_km2 > km2.min() / ALIKE)
            at = np.full(len(rows), -1)
            for i, near in enumerate(cKDTree(np.c_[n.x[big], n.y[big]]).query_ball_point(np.c_[x, y], NEAR_M)):
                if near:
                    miss = np.abs(np.log(n.area_km2[big[near]] / km2[i]))
                    at[i] = big[near][miss.argmin()] if miss.min() <= np.log(ALIKE) else -1
            cells = n.cell[at]
        assert (n.cell[at] == cells).all()
        flows[name] = n.flow[at]
    on = (at >= 0) & np.isfinite(seen).all(1) & np.isfinite(rain)
    print(f"{on.sum()} of {len(rows)} build gauges lie on the network with every month")
    basin, rng, first = np.array([int(r["id"]) // 1000 for r in rows]), np.random.default_rng(0), next(iter(flows))
    year = lambda v: (v * DAYS).sum(1)  # noqa: E731
    miss = {}
    for name, v in flows.items():
        with np.errstate(all="ignore"):
            s = score(v[on], seen[on])
            miss[name] = {"each month": s["month"], "winter over summer": np.abs(s["swing"]), "year": np.abs(np.log(year(v[on]) / year(seen[on]))), "June to September": np.abs(np.log(v[on][:, SUMMER].sum(1) / seen[on][:, SUMMER].sum(1))),
                          "summer bias": np.log(v[on][:, SUMMER].sum(1) / seen[on][:, SUMMER].sum(1))}  # fmt: skip
    sets = {"all": rain[on] > 0, "under 800 mm": rain[on] < 800, "800 to 1500": (rain[on] >= 800) & (rain[on] < 1500), "over 1500": rain[on] >= 1500}
    note = json.loads((RAW / "notes_build.json").read_text())
    said = lambda k: np.array([str(note[r["id"]].get(k) or "") for r in rows])[on]  # noqa: E731
    town = np.array([float(v or 0) for v in said("lcm2015-built-up-areas")])
    dry, free = rain[on] < 800, said("factors-affecting-runoff") == "N"
    sets |= {"dry, marked natural": dry & free, "dry, not so marked": dry & ~free, "dry, benchmark": dry & (said("benchmark") == "True"), "dry, towns under a tenth": dry & (town < 0.1), "dry, towns a tenth or more": dry & (town >= 0.1), "dry, natural and towns under a tenth": dry & free & (town < 0.1), "dry, natural but towns a tenth or more": dry & free & (town >= 0.1)}
    shown = lambda k, v: np.median(v) if k == "each month" else np.exp(np.median(v))  # noqa: E731
    for t, m in sets.items():
        print(f"{t}, {m.sum()}")
        if m.sum() < 3:
            continue
        areas = [np.flatnonzero(m & (basin[on] == a)) for a in np.unique(basin[on][m])]
        for k in miss[first]:
            line = "  ".join(f"{name} {shown(k, v[k][m]):.3f}" for name, v in miss.items())
            for name in list(miss)[1:]:
                gap = miss[name][k] - miss[first][k]
                draws = [np.median(gap[np.concatenate([areas[j] for j in rng.integers(0, len(areas), len(areas))])]) for _ in range(DRAWS)]
                line += f"   middle change {np.median(gap[m]):+.3f} ({np.quantile(draws, 0.05):+.3f} to {np.quantile(draws, 0.95):+.3f}), nearer at {np.mean(gap[m] < 0):.0%}" if k != "summer bias" else ""
            print(f"  {k:20s} {line}")


main(*sys.argv[1:])
