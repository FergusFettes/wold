"""How low streams fall in dry months, by 36 build gauges, against the runoff rule under the whole country's climate and under the basin's own.

uv run python experiments/dry_months.py STORE     (after monthly_flows.py and gauge_basins.py; WOLD_RAW_PATH set)

Flow of the driest 5, 10 and 50 % of months over the mean, 1991 to 2020, middle of 12 gauges:
    rain under 800 mm    seen 0.19 0.22 0.73    whole country 0.20 0.26 0.86    own basin 0.02 0.04 0.60
    800 to 1500          seen 0.16 0.19 0.78                  0.20 0.27 0.91              0.09 0.13 0.91
    over 1500            seen 0.19 0.26 0.84                  0.20 0.27 0.90              0.24 0.36 0.95
The whole country fits because its mix of wet and dry land does what rock does in a real basin: it keeps dry months from running out."""

import csv
import sys

import numpy as np
from autumn_rise import ROOT, nearest

from wold.engine import Record
from wold.engine.stream import flow_swing, some
from wold.sources import Raw
from wold.store import fetch, load_manifest

BANDS = {"under 800": (0, 800), "800 to 1500": (800, 1500), "over 1500": (1500, 1e9)}
CLIMATE = ("tas", "pr", "pet")
EACH, MONTHS, LOW = 12, 240, (0.05, 0.1, 0.5)


def main(store: str) -> None:
    d = np.load(ROOT / "out/rivers/basins.npz")
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
    rain = km2[:, ok] @ d["pr"][ok].astype(float).sum(1) / km2[:, ok].sum(1)
    seen = {}
    for r in csv.DictReader(open(ROOT / "data/raw/nrfa/monthly_build.csv")):
        if "1991" <= r["month"][:4] <= "2020":
            seen.setdefault(r["id"], []).append(float(r["m3s"]))
    rng = np.random.default_rng(0)
    use = [j for lo, hi in BANDS.values() for j in rng.permutation([j for j in range(len(ids)) if lo <= rain[j] < hi and len(seen.get(ids[j], [])) >= MONTHS])[:EACH]]
    record = nearest(Raw.default(download=False), *(np.array([float(place[ids[j]][c]) for j in use]) for c in ("easting", "northing")))
    t = fetch(load_manifest(store, "open")["bounds"], "open", store).fields
    at = some(np.isfinite(t["pr"]).all(-1) & np.isfinite(t["pet"]).all(-1) & (t["land_fraction"] > 0.5))
    country = [t[c][at[:, 0], at[:, 1]].astype(float) for c in CLIMATE]
    late = np.r_[(record.years >= 1991) & (record.years <= 2020), False]
    low = lambda q: np.quantile(q, LOW) / np.mean(q)  # noqa: E731
    out = []
    for i, j in enumerate(use):
        one = Record(record.years, *(getattr(record, c)[:, [i]] for c in CLIMATE))
        own = np.flatnonzero((km2[j] > 0) & ok)
        own = own[np.unique(np.linspace(0, len(own) - 1, 60).round().astype(int))]
        out.append([low(seen[ids[j]]), low(flow_swing(*country, one)[late]), low(flow_swing(*(d[c][own].astype(float) for c in CLIMATE), one)[late])])
    for name, (lo, hi) in BANDS.items():
        on = (rain[use] >= lo) & (rain[use] < hi)
        print(f"rain {name:12s} {on.sum()} gauges", *(f"{n} {v.round(2)}" for n, v in zip(("seen", "whole country", "own basin"), np.median(np.array(out)[on], 0), strict=True)))


if __name__ == "__main__":
    main(sys.argv[1])
