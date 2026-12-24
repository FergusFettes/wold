"""How far apart bogs near each other began: dated bases within one place, beside bases of different places. Build bases only.

uv run python experiments/bog_dates_apart.py BASES.npz BASES.csv     BASES.npz from bog_mark.py squares"""

import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

rng = np.random.default_rng(1)
z = np.load(sys.argv[1])
age, place = z["base_age"], z["base_place"]
deal = {(q["lon"], q["lat"]) for q in csv.DictReader((Path(__file__).parents[1] / "checks/data/peat_bases_split.csv").open()) if q["part"] == "build"}
cores = {}
for v in csv.DictReader(open(sys.argv[2])):
    if (v["lon"], v["lat"]) in deal:
        cores.setdefault((v["lon"], v["lat"]), []).append(float(v["age_cal_bp"]))
many = [np.array(v) for v in cores.values() if len(v) > 1]
print(f"cores of one base, {len(many)} bases: first to last, years: {sorted(int(np.ptp(v)) for v in many)}")
within = {p: np.sort(age[place == p]) for p in np.unique(place) if (place == p).sum() > 1}
print(f"bases of one place, {len(within)} places of {len(np.unique(place))}: first to last, years: {sorted(int(np.ptp(v)) for v in within.values())}")


def apart(groups):
    return np.array([np.median([abs(a - b) for a, b in combinations(v, 2)]) for v in groups])


of_places = [np.array([age[place == p].mean()]) for p in np.unique(place)]
own, core = apart(within.values()), apart(many)
other = np.array([abs(a - b) for (a, p), (b, q) in combinations(zip(age, place, strict=True), 2) if p != q])
for name, v in (("two cores of one base", core), ("two bases of one place", own)):
    lo, hi = np.percentile([np.median(rng.choice(v, len(v))) for _ in range(5000)], [5, 95])
    print(f"{name}: {np.median(v):.0f} years apart in the middle ({lo:.0f} to {hi:.0f}, drawing them again)")
print(f"two bases of different places: {np.median(other):.0f}")
