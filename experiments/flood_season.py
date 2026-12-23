"""Does the size of a basin, or its rain, say in which season its river floods? Build gauges (flood_season.yaml).

uv run python experiments/flood_season.py"""

import csv

import numpy as np
from floods_bank import WINTER, YEARS
from floods_seen import ROOT, gauges

area = {q["id"]: float(q["catchment-area"]) for q in csv.DictReader(open(ROOT / "data/raw/nrfa/bankfull.csv")) if q["catchment-area"]}
rows = []
for r in gauges("build"):
    if r["id"] not in area:
        continue
    bank = np.quantile([r["q"][r["year"] == y].max() for y in np.unique(r["year"])], 1 - 1 / YEARS)
    over = r["q"] > bank
    cold = np.isin(r["month"], WINTER)
    base = np.quantile(r["q"], 0.05) / r["q"].mean()
    rows.append((area[r["id"]], base, over[cold].sum(), over.sum(), over.sum() / r["years"]))
a, base, cold, days, each = np.array(rows).T
share = cold / days
rank = lambda p, q: np.corrcoef(p.argsort().argsort(), q.argsort().argsort())[0, 1]  # noqa: E731
print(len(a), "gauges; winter share, all days together", (cold.sum() / days.sum()).round(2), "middle gauge", np.median(share).round(2))
print("rank of winter share with area", rank(a, share).round(2), "with low flow over the mean", rank(base, share).round(2))
for name, v, cuts in (("km2", a, (0, 50, 120, 300, 1000, 1e9)), ("low flow over the mean", base, (0, 0.1, 0.2, 0.3, 0.45, 9))):
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        on = (v >= lo) & (v < hi)
        if on.any():
            print(f"  {name} {lo:g} to {hi:g}: {on.sum()} gauges, winter share {cold[on].sum() / days[on].sum():.2f}, middle {np.median(share[on]):.2f}, days a year {np.median(each[on]):.1f}")
