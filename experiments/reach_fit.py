"""Building, check 3.3. Run with LINES reach.csv [new-deltas.csv]."""

import csv
import sys
from pathlib import Path

import numpy as np
from river_width_floods import SEEDS, LocalData, l1_fit
from rivers_data import by_area, factor, in_month, survey
from survey_width import predict

from wold import rivers


def features(plain, width):
    match = width > 0
    return np.c_[plain, match, np.log(np.where(match, width, 1)), match * plain[:, 1]]


def estimate(x, y, fold):
    result = np.empty((2, len(y)))
    for k in range(5):
        out = fold == k
        result[:, out] = predict(x[~out], y[~out], x[out])[:2]
    return result


def main(network, path, dest=None):
    net = rivers.Network.load(network)
    s, at, _ = survey(LocalData(), net, "build")
    with Path(path).open() as f:
        rows = {(float(r["x"]), float(r["y"])): r for r in csv.DictReader(f)}
    matched = [rows[key] for key in zip(s["x"], s["y"], strict=True)]

    def column(name):
        return np.array([float(row[name] or "nan") for row in matched])

    y = s["width_m"]
    q = net.mean[at]
    x = np.c_[np.ones(len(at)), np.log(q), np.log(q / net.area_km2[at])]
    blocks = (s["x"] // 50000 * 100 + s["y"] // 50000).astype(int)
    fold = (blocks // 100 + 7 * (blocks % 100)) % 5
    flow, mean, _ = in_month(net, at, s["month"])
    estimates = {"monthly": rivers.width(flow, mean), "constant": np.empty_like(y), "area_only": np.empty_like(y)}
    for k in range(5):
        out = fold == k
        estimates["constant"][out] = np.median(y[~out])
        estimates["area_only"][out] = by_area(net, at[~out], y[~out], at[out])
    models = {}
    for method in ("area", "r100", "r50", "r150"):
        for distance in (25, 10, 50):
            key = f"{method}_{distance}"
            width = np.where(column("distance") <= distance, column(method), np.nan)
            models[key] = features(x, width)
            estimates["plain"], estimates[key] = estimate(models[key], y, fold)
            print(key, (width > 0).sum(), (factor(estimates[key], y) <= 1.5).sum())
    # Give the map a different weight above and below 1 m3/s, with a smooth
    # transition. Use the discrepancy from a square-root flow law so this
    # changes the weight on unusually broad or narrow polygons at each flow.
    for key in ("area_25", "r100_25"):
        m = models[key]
        interaction = (m[:, 4] - 0.5 * m[:, 5]) * q / (1 + q)
        models[key + "_scaled"] = np.c_[m, interaction]
        estimates[key + "_scaled"] = estimate(models[key + "_scaled"], y, fold)[1]
    hits = {key: (factor(p, y) <= 1.5).astype(int) for key, p in estimates.items()}
    primary = "r100_25"
    print("counts", {k: int(v.sum()) for k, v in hits.items()})
    for key in (primary, "area_25_scaled", "r100_25_scaled"):
        print(key, "fit", l1_fit(models[key], np.log(y)))
    sections = np.where(column("distance") <= 25, column("r100"), np.nan)
    shipped = rivers.survey_width(q, net.area_km2[at], section_m=sections)
    np.testing.assert_allclose(shipped, predict(models[primary], y, models[primary])[1], rtol=1e-5)
    delta = {k: hits[primary] - v for k, v in hits.items()}
    if dest:
        with Path(dest).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["row", "block", *delta])
            writer.writerows(zip(range(len(y)), blocks, *delta.values(), strict=True))
    groups, idx = np.unique(blocks, return_inverse=True)
    for key in ("monthly", "plain", "area_25"):
        d = delta[key]
        print(key, "won/lost", (d > 0).sum(), (d < 0).sum(), "points", 100 * d.mean())
    # Resample whole blocks and refit both map rules, keeping each block in its own fold.
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        changes = []
        for _ in range(100):
            counts = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
            take = np.repeat(np.arange(len(y)), counts[idx])
            keys = (primary, "area_25", "area_25_scaled", "r100_25_scaled")
            pair = [estimate(models[key][take], y[take], fold[take]) for key in keys]
            trial = [pair[0][1], pair[1][1], pair[0][0], estimates["monthly"][take], pair[2][1], pair[3][1]]
            success = (factor(np.stack(trial), y[take]) <= 1.5).mean(axis=1)
            changes.append(100 * (success[[0, 0, 0, 4, 5]] - success[[1, 2, 3, 1, 0]]))
        print(seed, np.percentile(changes, [5, 95], axis=0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
