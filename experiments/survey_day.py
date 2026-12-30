"""Building, 3.4. Does the flow on the survey day account for missed depths?"""

import csv
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from summer_depth import KEYS, LocalData, impoundment, interval, sample
from rivers_data import ALIKE, NEAR_M, by_area, factor, in_month

from wold import rivers


def stations(net, folder):
    """Only daily files on BOTH open lists. Snap as in rivers_data.gauges."""

    def rows(name):
        with LocalData().file(name).open() as f:
            return {
                r["id"]: r for r in csv.DictReader(f) if r["part"] in ("build", "test")
            }

    basins = rows("flood_basins.csv")
    tree = cKDTree(np.c_[net.x, net.y])
    for key, r in rows("flood_gauges.csv").items():
        path = folder / f"{key}.csv"
        if key not in basins or not path.exists():
            continue
        xy = [float(r[k]) for k in ("easting", "northing")]
        near = tree.query_ball_point(xy, NEAR_M)
        if near:
            miss = np.abs(np.log(net.area_km2[near] / float(basins[key]["km2"])))
            if miss.min() <= np.log(ALIKE):
                yield near[miss.argmin()], path


def linked(net, a, b):
    """Either drains to the other, with at least half of the larger basin shared."""
    a, b = sorted((a, b))
    if net.area_km2[b] > 2 * net.area_km2[a]:
        return False
    while 0 <= a < b:
        a = net.down[a]
    return a == b


def anomalies(path, visits):
    with path.open() as f:
        daily = {
            date.fromisoformat(d): float(q)
            for d, q in csv.reader(f)
            if q and float(q) >= 0
        }
    for month in range(5, 10):
        values = [q for d, q in daily.items() if d.month == month]
        if len(values) < 300 or not sum(values):
            continue
        usual = np.mean(values)
        for d in visits:
            if d.month == month and d in daily:
                yield d, daily[d] / usual


def match(net, pixels, dates, folder):
    # Compare direct drainage matches with a broader nearest-gauge proxy.
    x, y = net.x, net.y
    gauges = list(stations(net, folder))
    print("open gauges on network", len(gauges))
    ratios = np.full((2, len(pixels)), np.nan)
    best = np.full_like(ratios, np.inf)
    for g, path in gauges:
        distance = np.hypot(x[pixels] - x[g], y[pixels] - y[g])
        near = np.flatnonzero(distance <= 25000)
        if not len(near):
            continue
        flows = dict(anomalies(path, set(dates[near])))
        for i in near:
            if dates[i] not in flows:
                continue
            for j in (0, 1):
                if distance[i] < best[j, i] and (j or linked(net, pixels[i], g)):
                    ratios[j, i] = flows[dates[i]]
                    best[j, i] = distance[i]
    return ratios


def main(net, flags, dates, folder, output=None):
    build, spent = (sample(net, p, flags) for p in ("build", "test"))
    s = {k: np.r_[build[k], spent[k]] for k in build}
    days = np.array([dates[key] for key in zip(*(s[k] for k in KEYS), strict=True)])
    at, y = s["pixel"], s["depth_m"]
    q, mean, slope = in_month(net, at, s["month"])
    block = (s["x"] // 50000 * 100 + s["y"] // 50000).astype(int)
    train = np.arange(len(y)) < len(build["pixel"])
    riffle = s["at"] == "riffle"
    run = s["at"] == "run or glide"

    def predict(flow, summer):
        return np.where(
            riffle,
            rivers.depth(flow, mean, slope, "riffle", summer=summer),
            np.where(
                run,
                rivers.depth(flow, mean, slope, summer=summer),
                rivers.depth(flow, mean, slope),
            ),
        )

    base = [
        np.full_like(y, np.median(y[train])),
        by_area(net, at[train], y[train], at),
        predict(q, False),
        predict(q, True),
    ]
    pairs = {}
    print("constant area default summer default_day summer_day summer_day_runs_only")
    for kind, ratio in zip(
        ("linked", "nearby"), match(net, at, days, folder), strict=True
    ):
        have = np.isfinite(ratio)
        flow = q * np.where(have, ratio, 1)
        models = [*base, predict(flow, False), predict(flow, True)]
        # Exploratory after seeing the nearby comparison by section.
        models.append(np.where(run, models[5], base[3]))
        with np.errstate(divide="ignore"):
            hits = (factor(models, y) <= 1.5).astype(int)
        pairs[kind] = (have, hits)
        for name, part in (("build fit", train), ("spent", ~train)):
            for label, use in (
                ("all", part),
                ("matched", part & have),
                ("riffle", part & have & riffle),
                ("run", part & have & run),
            ):
                if use.any():
                    print(
                        kind,
                        name,
                        label,
                        use.sum(),
                        hits[:, use].sum(1),
                        interval(block[use], (hits[5] - hits[3])[use]),
                        interval(block[use], (hits[6] - hits[3])[use]),
                    )

    if output:
        with Path(output).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "match",
                    "part",
                    "row",
                    "block",
                    "location",
                    "matched",
                    "default",
                    "summer",
                    "default_day",
                    "summer_day",
                    "runs_only",
                ]
            )
            for kind, (have, hits) in pairs.items():
                for i in range(len(y)):
                    writer.writerow(
                        [
                            kind,
                            "build" if train[i] else "spent",
                            i if train[i] else i - train.sum(),
                            block[i],
                            s["at"][i],
                            have[i],
                            *hits[2:, i],
                        ]
                    )


if __name__ == "__main__":
    dates = {}
    flags = impoundment(sys.argv[2], dates)
    main(
        rivers.Network.load(sys.argv[1]), flags, dates, Path(sys.argv[3]), *sys.argv[4:]
    )
