"""The second set of bogs: predicted levels against the measured ones in bogs.yaml, mean and lowest of each year.

uv run python experiments/bogs_second.py     (after bogs.py out/bogs second)"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml


def main():
    b, model = yaml.safe_load((Path(__file__).parent / "bogs.yaml").read_text()), defaultdict(dict)
    for d in csv.DictReader(open("out/bogs/levels-second.csv")):
        model[d["soil"], d["site"], int(d["year"])][int(d["month"])] = float(d["depth_m"])
    for soil in dict.fromkeys(k[0] for k in model):
        off = []
        for site, m in b["second_measured"].items():
            first, last = b["second"][site]["years"]
            mean = np.mean([list(model[soil, site, y].values()) for y in range(first, last + 1)])
            seen, low = np.array(list(m["lowest"].values())), np.array([max(model[soil, site, y].values()) for y in m["lowest"]])
            off.append(abs(mean - m["mean"]))
            print(f"{soil}: {site}, measured / model: mean {m['mean']:.2f} / {mean:.2f}, lowest of a year {seen.mean():.2f} / {low.mean():.2f} over {len(seen)} years, correlation {np.corrcoef(seen, low)[0, 1]:.2f}")
        print(f"{soil}: mean error {np.mean(off):.3f} m")
    print(f"a guess of 0.10 m: mean error {np.mean([abs(0.1 - m['mean']) for m in b['second_measured'].values()]):.3f} m")


if __name__ == "__main__":
    main()
