"""Building. Mean April to September days above bank at open gauges. Run with LINES STORE."""

import sys
from pathlib import Path

import numpy as np
from river_floods_ground import TOP, ground, read


def score(lines, store):
    days, where, basin = (read(f"flood_{name}.csv") for name in ("days", "gauges", "basins"))
    ids = [i for i in days if i in where and i in basin]
    at = np.array([[(TOP - float(where[i]["northing"])) // 1000, float(where[i]["easting"]) // 1000] for i in ids], int)
    squares, back = np.unique(at, axis=0, return_inverse=True)
    g = ground(store, lines, squares[None])
    plain = [c.name for c in g.classes].index("floodplain")
    summer, annual = (g.slow[k][0, back.ravel(), plain] for k in ("flood_days_apr_sep", "flood_days"))
    observed = np.array([float(days[i]["days"]) * (1 - float(days[i]["winter"])) for i in ids])
    area = np.array([int(i) // 1000 for i in ids])
    build = np.array([days[i]["part"] == "build" for i in ids])
    constant = np.median(observed[build])
    print("build median", constant)
    for j in np.flatnonzero(~build & (observed > 5)):
        print(ids[j], "seen, estimated, estimated with observed annual", observed[j], summer[j], float(days[ids[j]]["days"]) * 0.11)
    for mask in (build, ~build):
        print("gauges", mask.sum(), "median seen", np.median(observed[mask]))
        for name, estimate in (("annual", annual), ("constant", constant), ("summer", summer)):
            error = np.abs(estimate - observed)[mask]
            print(name, "median and mean absolute errors", np.median(error), error.mean())
        # Equal weight per gauge, resample whole hydrometric areas in pairs.
        delta = np.abs(summer - observed) - np.abs(constant - observed)
        groups, index = np.unique(area[mask], return_inverse=True)
        total, count = np.bincount(index, delta[mask]), np.bincount(index)
        for seed in (1, 2, 3):
            draw = np.random.default_rng(seed).integers(len(groups), size=(2000, len(groups)))
            print(seed, delta[mask].mean(), np.quantile(total[draw].sum(1) / count[draw].sum(1), [0.05, 0.95]))


if __name__ == "__main__":
    score(*map(Path, sys.argv[1:]))
