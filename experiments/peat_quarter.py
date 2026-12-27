"""Building only. Does the driest quarter locate peat better than the year?

uv run python experiments/peat_quarter.py out/natural
"""

import sys
from pathlib import Path

import numpy as np

from wold.store import fetch


def scores(rain, pet, slope):
    spare = rain - pet
    annual = spare.sum(axis=1)
    quarter = sum(np.roll(spare, i, axis=1) for i in range(3)).min(axis=1)
    # hill_held.yaml, upper transmissivity (m²/day), fixed path (m).
    loss = 365250 * 2.1 * np.tan(np.deg2rad(slope)) / (2 * 140)
    return {
        "year": annual,
        "flat": -slope,
        "quarter": quarter,
        "year low": annual - loss * (0.28 / 2.1),
        "year drained": annual - loss,
        "quarter drained": quarter - loss / 4,
    }


def right(order, mapped, copies):
    """Take the same 18% in each draw, allowing for repeated blocks."""
    weights = copies[order]
    n = round(0.18 * weights.sum())
    start = weights.cumsum() - weights
    return 100 * (np.minimum(weights, np.maximum(n - start, 0)) @ mapped[order]) / n


def report(at, mapped, ranks, seed):
    blocks, index = np.unique(at // 50, axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    orders = [np.argsort(-x, kind="stable") for x in ranks.values()]
    draws = []
    for i in range(501):
        copies = (
            np.ones(len(blocks), int)
            if not i
            else np.bincount(
                rng.integers(len(blocks), size=len(blocks)), minlength=len(blocks)
            )
        )
        draws.append([right(order, mapped, copies[index]) for order in orders])
    values = np.array(draws)
    offset = rng.integers(1, len(at))
    print(
        "year drained shifted by",
        offset,
        right(
            np.argsort(-np.roll(ranks["year drained"], offset), kind="stable"),
            mapped,
            np.ones(len(at), int),
        ),
    )
    print("seed", seed, "paired points against year, flat (5th and 95th percentiles)")
    for name, column in zip(ranks, values.T, strict=True):
        print(
            name,
            *(
                np.percentile(column[1:] - base[1:], [5, 95]).round(2)
                for base in values.T[:2]
            ),
        )


def main(store):
    at = np.load(Path(__file__).with_name("peat_sample.npz"))["at"]
    r, c = at.T
    with np.load("checks/data/peat_map.npz") as m:
        if not np.all(m["part"][r, c] == 1):
            raise ValueError("outside build")
        mapped = m["percent"][r, c] >= 50
    fields = fetch(
        [0, 0, 660000, 1230000], "open", store, groups=("static", "climate")
    ).fields
    ranks = scores(*(fields[k][r, c] for k in ("pr", "pet", "slope")))
    if not np.isfinite(list(ranks.values())).all():
        raise ValueError("missing forcing")
    print("squares, mapped %, right %", *ranks)
    north = 1230 - r
    for lo, hi in ((0, 1230), (0, 300), (300, 550), (550, 700), (700, 1230)):
        region = (north > lo) & (north <= hi)
        for on in [region] if hi - lo == 1230 else [region, ~region]:
            print(
                lo,
                hi,
                "in" if on is region else "out",
                on.sum(),
                round(100 * mapped[on].mean(), 2),
                *(
                    round(
                        right(
                            np.argsort(-v[on], kind="stable"),
                            mapped[on],
                            np.ones(on.sum(), int),
                        ),
                        2,
                    )
                    for v in ranks.values()
                ),
            )
    for seed in range(3):
        report(at, mapped, ranks, seed)


if __name__ == "__main__":
    main(sys.argv[1])
