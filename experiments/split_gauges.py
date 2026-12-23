"""Deals the 440 near-natural gauges of Great Britain by hydrometric area, before any is scored on wold.

uv run python experiments/split_gauges.py nrfa_gauges.csv     (landsim's file, wiki/design/rivers/validation)

A gauge's hydrometric area is its id over 1000: a whole river basin, or a few small ones side by side. Git holds only where the gauges are and which part they
are in. Their flows go to data/raw/nrfa, which git ignores, as the National River Flow Archive's terms do not let them be passed on. Those of sealed gauges are
written only with --release, for a release only."""

import csv
import sys
from collections import Counter
from pathlib import Path

from wold.cards import deal

ROOT = Path(__file__).parents[1]
PLACE, FLOW = ("id", "easting", "northing", "area_km2"), ("id", "mean_q", "jja_q", "djf_q", "qmed")

rows = [r for r in csv.DictReader(open(sys.argv[1])) if int(r["id"]) < 200_000]  # Northern Ireland has no OS terrain
part = deal({str(int(r["id"]) // 1000) for r in rows}, "river gauges")
(ROOT / "data/raw/nrfa").mkdir(parents=True, exist_ok=True)


def write(path, header, lines):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(lines)


for end, parts in (("", ("build", "test")), ("_sealed", ("sealed",))):
    mine = [(part[str(int(r["id"]) // 1000)], r) for r in rows if part[str(int(r["id"]) // 1000)] in parts]
    write(ROOT / f"checks/data/river_gauges{end}.csv", ("part", *PLACE), [(p, *(r[k] for k in PLACE)) for p, r in mine])
    if not end or "--release" in sys.argv:
        write(ROOT / f"data/raw/nrfa/river_flows{end}.csv", FLOW, [[r[k] for k in FLOW] for _, r in mine])
print(Counter(part.values()), "areas;", Counter(part[str(int(r["id"]) // 1000)] for r in rows), "gauges")
