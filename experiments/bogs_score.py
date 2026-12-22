"""The levels bogs.py predicted at Whim Bog against the logger's, month by month.

uv run python experiments/bogs_score.py whim_met_2002_2023.csv     (doi 10.5285/ba9ecad2-1740-41e6-8f73-b308340d49fe; run bogs.py first)"""

import csv
import sys
from collections import defaultdict

import numpy as np


def rank(a):
    _, inverse, count = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[inverse]


def main():
    seen = defaultdict(list)
    with open(sys.argv[1], encoding="latin-1", newline="") as fh:
        rows = csv.reader(fh)
        i = next(rows).index("WTD_(cm)")  # cm below the surface, positive down
        for row in rows:
            t = row[0]
            key = (int(t[:4]), int(t[5:7])) if t[4] == "-" else (int(t[6:10]), int(t[3:5]))
            try:
                v = float(row[i])
            except ValueError:
                continue
            if v == v:
                seen[key].append(v / 100)
    seen = {k: np.mean(v) for k, v in seen.items() if len(v) >= 1440}  # half a month of quarter hours
    model = defaultdict(dict)
    for d in csv.DictReader(open("out/bogs/levels.csv")):
        if d["site"] == "whim":
            model[d["soil"]][int(d["year"]), int(d["month"])] = float(d["depth_m"])
    for soil, m in model.items():
        keys = [k for k in seen if k in m]
        a, b = np.array([seen[k] for k in keys]), np.array([m[k] for k in keys])
        season = " ".join(f"{n} {a[z].mean():.2f} / {b[z].mean():.2f}" for n, months in (("winter", (12, 1, 2)), ("summer", (6, 7, 8))) for z in [[k[1] in months for k in keys]])
        print(f"{soil}: {len(keys)} months, measured / model: mean {a.mean():.3f} / {b.mean():.3f}, median {np.median(a):.3f} / {np.median(b):.3f}, {season}; rank correlation {np.corrcoef(rank(a), rank(b))[0, 1]:.2f}")


if __name__ == "__main__":
    main()
