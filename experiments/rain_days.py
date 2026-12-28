"""Building, #52. Run with uv run python experiments/rain_days.py."""

from itertools import product

import numba as nb
import numpy as np

from wold.engine.water import EASY, _through, table

RAIN = (0.5, 1, 1.5)
DEPTH = (0.05, 0.1, 0.25, 0.5, 1)
DAYS = (1, 5, 30)
SEEDS = (52, 53, 54)
# Nine cool months and a summer at 3 mm/day. All months last 30 days.
DEMAND = np.repeat([1.0] * 5 + [3.0] * 3 + [1.0] * 4, 30)


def weather(seed, repeated=False):
    rng = np.random.default_rng(seed)
    years = 110
    scale = rng.uniform(0.5, 1.5, (years, 1)) * rng.uniform(0.75, 1.25, (years, 12))
    scale /= scale[10:].mean(axis=0)
    ranks = rng.random((years, 12, 30))
    scattered = ranks.argsort().argsort() < 6
    start = rng.integers(25, size=(years, 12, 1))
    offset = np.arange(30) - start
    clustered = (offset >= 0) & (offset < 6)
    if repeated:
        scale[:] = 1
        scattered[:] = scattered[10]
        clustered[:] = clustered[10]
    return (
        np.stack([np.ones_like(ranks), 5 * scattered, 5 * clustered]) * scale[..., None]
    )


@nb.njit
def summers(rain, capacity, recession):
    soil, lower = capacity, 0.0
    out = np.zeros((len(rain), 3))
    for year in range(len(rain)):
        for day in range(360):
            p, d = rain[year, day], DEMAND[day]
            before = soil + lower
            soil, drawn, drain = _through(soil, capacity, (1 - EASY) * capacity, p, d)
            lower, flow = table(lower, drain, np.inf, 1.0, recession)
            assert abs(before + p - drawn - flow - soil - lower) < 1e-7
            if 150 <= day < 240:
                out[year, 0] += drain
                out[year, 1] += d - drawn
                out[year, 2] += flow
    return out[10:]


def scores(values):
    # Rank each arm separately to compare distribution tails.
    ordered = np.sort(values, axis=0)
    tail = ordered[:10].mean(axis=0)
    tail[1] = ordered[-10:, 1].mean()
    return np.concatenate((values.mean(axis=0), tail))


def batch(repeated=False):
    results = []
    for seed in SEEDS:
        patterns = weather(seed, repeated).reshape(3, -1, 360)
        for ratio, depth, days in product(RAIN, DEPTH, DAYS):
            rate = 3 * ratio
            capacity = 5 * rate / depth
            results.append(
                [scores(summers(p * rate, capacity, days)) for p in patterns]
            )
    return np.array(results).reshape(len(SEEDS), len(RAIN), len(DEPTH), len(DAYS), 3, 6)


def report(label, delta):
    """Seed, rain, depth, recession, statistic. Print one row per rain ratio."""
    print(label, "soil, unmet, flow, then their tails. Strings by recession")
    worst = abs(delta).max(axis=0)
    for rain in worst:
        for row in rain.transpose(1, 2, 0):
            print(
                " ".join(
                    "".join("." if x <= 9 else "X" for x in cells) for cells in row
                )
            )
    print("within 9 mm across seeds", (worst <= 9).sum(axis=(0, 1, 2)))
    print("paired mm at equal rain and demand, depth 0.25, recession 30")
    print(delta[:, 1, 2, -1].round(1))


if __name__ == "__main__":
    varying = batch()
    steady, scattered, clustered = np.moveaxis(varying, 4, 0)
    report("steady minus scattered", steady - scattered)
    report("steady minus clustered", steady - clustered)
    # Add the scattered minus steady bias to each steady statistic.
    report("corrected minus clustered", scattered - clustered)
    repeated = batch(True)
    for i, name in enumerate(("steady", "scattered", "clustered")):
        report(
            "repeated minus varying " + name, repeated[..., i, :] - varying[..., i, :]
        )
