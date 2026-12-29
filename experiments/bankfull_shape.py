"""Building. uv run python experiments/bankfull_shape.py DIR [kept|drop|FLOOR] [free] (river_leak.py daily flows).

Slopes at rivers.P["slope_floor"] are placeholders where the map shows no fall. `drop` leaves those
gauges out of both fit and judgement, a number raises every slope below it, `kept` uses them as given.
`free` lets the slope power fall below zero, against the expected direction.
"""

import csv
import sys
from datetime import date
from pathlib import Path

import numpy as np
from floods_bank import YEARS
from open_floor import BANKFULL
from scipy.optimize import least_squares

from wold.engine.stream import bankfull_ratio, under_plain
from wold.rivers import P

DATA = Path(__file__).resolve().parents[1] / "checks/data"


def measured(path):
    if not path.exists():
        return None
    rows = list(csv.reader(path.open()))
    days = [date.fromisoformat(d) for d, _ in rows]
    year = np.array([d.year + (d.month >= 10) for d in days])
    q = np.array([float(v) for _, v in rows])
    good = [q[year == y] for y in np.unique(year) if (year == y).sum() >= 350]
    if len(good) < 15 or np.concatenate(good).mean() <= 0:
        return None
    return np.quantile([v.max() for v in good], 1 - 1 / YEARS) / np.concatenate(good).mean()


def main(folder, flat="drop", free=False):
    rows, ids = [], []
    for r in csv.DictReader((DATA / "flood_basins.csv").open()):
        if r["part"] in ("build", "test"):
            ratio = measured(folder / (r["id"] + ".csv"))
            if ratio is not None:
                ids.append(r["id"])
                rows.append((r["part"] == "build", int(r["id"]) // 1000, ratio, float(r["chalk"]),
                             float(r["km2"]) / 100, float(r["slope"]) / 0.001, min(float(r[f"m{i}"]) for i in range(1, 13))))
    table, ids = np.array(rows), np.array(ids)
    floored = table[:, 5] * 0.001 <= P["slope_floor"] * 1.001
    print("no fall on the map:", (floored & (table[:, 0] == 1)).sum(), "build", (floored & (table[:, 0] == 0)).sum(), "spent; slopes", flat)
    if flat == "drop":
        table, ids = table[~floored], ids[~floored]
    elif flat != "kept":
        table[:, 5] = np.maximum(table[:, 5], float(flat) / 0.001)
    part, region, seen, chalk, area, slope, low = table.T
    build = part.astype(bool)
    region = region.astype(int)

    # A unit depth at mean flow isolates the bank height term from monthly runoff and river size.
    def height(ratio):
        return under_plain(np.ones((1, len(ids), 12)), np.ones(len(ids)), 0, ratio)[0, :, 0]

    target = height(seen)

    base = height(bankfull_ratio(chalk, BANKFULL, area, slope, (0, 0)))
    for kind in ("shape", "low"):
        def forecast(powers, median, kind=kind):
            if kind == "shape":
                return height(bankfull_ratio(chalk, BANKFULL, area, slope, powers))
            # Low flow as a share of mean. More sustained rivers have smaller peaks.
            excess = (BANKFULL[0] - 1) * (1 - chalk) + (BANKFULL[1] - 1) * chalk
            return height(1 + excess * np.exp(powers[0] * (median - low)))

        def fit(on, forecast=forecast, kind=kind):
            median = np.median(low[on])
            start, bounds = ([-0.1, 0.1], ([-0.5, -0.5 if free else 0], [0, 0.5])) if kind == "shape" else ([1], (0, 2))
            powers = least_squares(lambda p: (forecast(p, median) - target)[on], start, bounds=bounds).x
            return forecast(powers, median), powers, median

        new, powers, median = fit(build)
        print(kind, "build powers", powers, "low reference", median)
        constant = np.full(len(ids), np.median(target[build]))
        for group in np.unique(region[build]):
            train = build & (region != group)
            left = build & (region == group)
            new[left] = fit(train)[0][left]
            constant[left] = np.median(target[train])
        errors = np.abs(np.stack([height(5), constant, base, new]) - target)
        delta = errors[-1] - errors[-2]
        for site, change in zip(ids, delta, strict=True):
            print(kind, site, "change in absolute error", round(change, 5))
        print("mean absolute errors: five, median, chalk, candidate")
        for name, part in (("build", build), ("spent", ~build)):
            for band, mask in (("all", part), ("<5%", part & (chalk < .05)), ("5-60%", part & (chalk >= .05) & (chalk <= .6)), (">60%", part & (chalk > .6))):
                if mask.any():
                    print(name, band, mask.sum(), errors[:, mask].mean(1).round(4), "change in height", round(np.mean(new[mask] - base[mask]), 4))
            groups = np.unique(region[part])
            print("regions", len(groups), "better", sum(delta[part & (region == g)].mean() < 0 for g in groups))
            for seed in (1, 2, 3):
                draws = np.random.default_rng(seed).choice(groups, (2000, len(groups)))
                sums = np.bincount(region[part], weights=delta[part])
                counts = np.bincount(region[part])
                sample = sums[draws].sum(1) / counts[draws].sum(1)
                print(seed, np.quantile(sample, [.05, .5, .95]).round(4))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:3], free="free" in sys.argv[3:])
