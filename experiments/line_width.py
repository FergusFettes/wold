"""Building, 3.3. Fit streams drawn as lines separately from mapped crossings."""

import csv
import sys
from pathlib import Path

import numpy as np
from reach_fit import estimate, features
from river_width_floods import SEEDS, LocalData, l1_fit
from rivers_data import by_area, factor, in_month, survey

from wold import rivers


def compare(x, y, fold, line):
    plain, sections = estimate(x, y, fold)
    candidate = sections.copy()
    simple = sections.copy()
    for k in range(5):
        train = line & (fold != k)
        test = line & (fold == k)
        b = l1_fit(x[train, :3], np.log(y[train]))
        candidate[test] = np.exp(x[test, :3] @ b)
        b = l1_fit(x[fold != k, :3], np.log(y[fold != k]))
        simple[test] = plain[test] * np.median(y[train] / np.exp(x[train, :3] @ b))
    return np.stack([simple, sections, plain, candidate])


def main(network, path, dest=None):
    net = rivers.Network.load(network)
    s, at, _ = survey(LocalData(), net, "build")
    with Path(path).open() as f:
        rows = {(float(r["x"]), float(r["y"])): r for r in csv.DictReader(f)}
    matched = [rows[key] for key in zip(s["x"], s["y"], strict=True)]

    def column(name):
        return np.array([float(row[name] or "nan") for row in matched])

    y = s["width_m"]
    q, area = net.mean[at], net.area_km2[at]
    blocks = (s["x"] // 50000 * 100 + s["y"] // 50000).astype(int)
    fold = (blocks // 100 + 7 * (blocks % 100)) % 5
    section = np.where(column("distance") <= 25, column("r100"), np.nan)
    x = features(np.c_[np.ones(len(y)), np.log(q), np.log(q / area)], section)
    fitted = np.exp(x[:, :3] @ l1_fit(x[:, :3], np.log(y)))
    fits = {}
    for distance in (10, 25, 50):
        line = np.isnan(section) & (column("line_distance") <= distance)
        pred = compare(x, y, fold, line)
        fits[distance] = line, pred
        print(distance, line.sum(), (factor(pred, y) <= 1.5).sum(axis=1), np.median(y[line] / fitted[line]))
    line, pred = fits[25]
    shipped = rivers.survey_width(q, area, section_m=section, line_match=line)
    np.testing.assert_allclose(shipped[line], fitted[line] * np.median(y[line] / fitted[line]), rtol=1e-5)
    np.testing.assert_array_equal(shipped[~line], rivers.survey_width(q, area, section_m=section)[~line])
    b = l1_fit(x[line, :3], np.log(y[line]))
    print("line fit", b)
    constant, drained = np.empty_like(y), np.empty_like(y)
    for k in range(5):
        out = fold == k
        constant[out] = np.median(y[~out])
        drained[out] = by_area(net, at[~out], y[~out], at[out])
    flow, mean, _ = in_month(net, at, s["month"])
    trial = np.vstack([pred, rivers.width(flow, mean), constant, drained])
    hits = (factor(trial, y) <= 1.5).astype(int)
    print("hits", hits.sum(axis=1), "on lines", hits[:, line].sum(axis=1))
    print("median factors", np.median(factor(trial[:, line], y[line]), axis=1))
    delta = hits[0] - hits[1:]
    print("won/lost", (delta > 0).sum(axis=1), (delta < 0).sum(axis=1))
    print("fold changes", [int(delta[0, fold == k].sum()) for k in range(5)], flush=True)
    if dest:
        with Path(dest).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["row", "block", "line", "sections", "plain", "separate", "monthly", "constant", "area"])
            writer.writerows(zip(range(len(y)), blocks, line, *delta, strict=True))
    groups, idx = np.unique(blocks, return_inverse=True)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        changes = []
        for _ in range(100):
            counts = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
            take = np.repeat(np.arange(len(y)), counts[idx])
            pair = compare(x[take], y[take], fold[take], line[take])
            success = (factor(pair, y[take]) <= 1.5).mean(axis=1)
            changes.append(100 * (success[[0, 0, 3]] - success[[1, 2, 1]]))
        print(seed, np.percentile(changes, [5, 95], axis=0), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
