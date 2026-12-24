"""The flow that fills a river's bed over its mean flow, by the rock of its basin, build flood gauges (gravel_floor.yaml).

uv run python experiments/bankfull_ratio.py STORE LINES     WOLD_RAW_PATH set; LINES from python -m wold.rivers"""

import csv
import sys

import numpy as np
from flood_winters import basin
from floods_bank import YEARS
from floods_seen import ROOT, gauges

from wold import rivers
from wold.store import fetch, load_manifest


def main(store: str, lines: str) -> None:
    net = rivers.Network.load(lines)
    t = fetch(load_manifest(store, "open")["bounds"], "open", store).fields
    group = rivers.waiting_rock(t["bedrock_class"], t["superficial_class"])
    area = {q["id"]: float(q["catchment-area"]) for q in csv.DictReader(open(ROOT / "data/raw/nrfa/bankfull.csv")) if q["catchment-area"]}
    out = []
    for r in gauges("build"):
        if r["id"] not in area:
            continue
        rows, columns, km2 = basin(net, float(r["easting"]), float(r["northing"]), area[r["id"]])
        chalk = np.average(group[rows, columns] == 0, weights=km2)
        slow = np.average(group[rows, columns] < 3, weights=km2)  # chalk, limestone, sandstone, sand and gravel
        bank = np.quantile([r["q"][r["year"] == y].max() for y in np.unique(r["year"])], 1 - 1 / YEARS)
        month = np.array([r["q"][r["month"] == m].mean() for m in range(1, 13)]) / r["q"].mean()
        out.append((chalk, bank / r["q"].mean(), month[5:9].mean(), month[[0, 1, 11]].mean(), np.quantile(r["q"], 0.05) / r["q"].mean(), area[r["id"]], slow))
    chalk, ratio, summer, winter, low, km2, slow = np.array(out).T
    p = rivers.P["station_depth_exp"]
    show = lambda on: f"{on.sum():3d} gauges: bankfull over mean {np.median(ratio[on]):5.1f} ({np.quantile(ratio[on], 0.1):.1f} to {np.quantile(ratio[on], 0.9):.1f}); June to September {np.median(summer[on]):.2f}, December to February {np.median(winter[on]):.2f} of the mean; plain over the river, in depths at mean flow, summer {np.median(ratio[on] ** p - summer[on] ** p):.2f}, winter {np.median(ratio[on] ** p - winter[on] ** p):.2f}"  # noqa: E731
    print("all        ", show(chalk >= 0))
    for lo, hi in ((0, 0.05), (0.05, 0.3), (0.3, 0.6), (0.6, 1.01)):
        print(f"chalk {lo:.0%} to {min(hi, 1):.0%}", show((chalk >= lo) & (chalk < hi)))
    for lo, hi in ((0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1)):
        print(f"low flow {lo} to {hi} of the mean", show((low >= lo) & (low < hi)))
    for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)):
        print(f"under 10 % chalk, slow rock {lo:.0%} to {min(hi, 1):.0%}", show((chalk < 0.1) & (slow >= lo) & (slow < hi)))
    print("prior 5:   plain over the river, in depths, at mean flow", round(5**p - 1, 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
