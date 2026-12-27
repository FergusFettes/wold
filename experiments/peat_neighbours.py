"""Building. Keep the wettest squares' allocation to each 50 km block."""

import sys
from pathlib import Path

import numpy as np


def pick(score, n):
    return np.argsort(-score, kind="stable")[:n]


def compare(at, mapped, scores):
    n = round(0.18 * len(at))
    wet = np.zeros(len(at), bool)
    wet[pick(scores[0], n)] = True
    blocks = np.unique(at // 50, axis=0, return_inverse=True)[1]
    rows, counts, hits = [], [], []
    for b in np.unique(blocks):
        ix = np.flatnonzero(blocks == b)
        k = wet[ix].sum()
        if k:
            rows.append(ix)
            counts.append(k)
            hits.append([mapped[ix[pick(x[ix], k)]].sum() for x in scores])
    hits, counts = np.array(hits), np.array(counts)
    assert counts.sum() == n and hits[:, 0].sum() == mapped[wet].sum()
    print(
        len(at),
        n,
        len(rows),
        "pooled",
        [int(mapped[pick(x, n)].sum()) for x in scores],
        "local",
        hits.sum(0),
        "local %",
        (100 * hits.sum(0) / n).round(2),
    )
    print(
        "uniform %",
        round(100 * mapped.mean(), 2),
        "within blocks %",
        round(100 * np.average([mapped[ix].mean() for ix in rows], weights=counts), 2),
    )
    return rows, counts, hits


def uncertainty(rows, counts, hits, mapped, drained):
    for seed in range(3):
        rng = np.random.default_rng(seed)
        draws = rng.integers(len(rows), size=(500, len(rows)))
        gains = (hits[:, 1:] - hits[:, :1])[draws].sum(1)
        points = 100 * gains / counts[draws].sum(1)[:, None]
        # Independent circular shifts of the chosen mask within each block.
        # Sample order is not geographic distance.
        shifted = np.zeros(500)
        for ix, k in zip(rows, counts, strict=True):
            chosen = np.zeros(len(ix), bool)
            chosen[pick(drained[ix], k)] = True
            offsets = rng.integers(len(ix), size=len(shifted))
            shifted += chosen[
                (np.arange(len(ix)) - offsets[:, None]) % len(ix)
            ] @ mapped[ix].astype(int)
        print(
            seed,
            np.percentile(points, [5, 95], axis=0).round(2),
            "shift",
            np.percentile(100 * shifted / counts.sum(), [5, 95]).round(2),
        )


def main(path):
    with np.load(path) as z, np.load(Path(__file__).with_name("peat_sample.npz")) as q:
        s = slice(None) if np.array_equal(z["at"], q["at"]) else q["square"]
        at = z["at"][s]
        if not np.array_equal(at, q["at"]):
            raise ValueError("wrong sample")
        rain, pet, sun = (
            z[k][s].sum(1).astype(float) for k in ("k_pr", "k_pet", "k_sun")
        )
        slope = z["p_slope"][s, 0]
    r, c = at.T
    with np.load("checks/data/peat_map.npz") as m:
        if not np.all(m["part"][r, c] == 1):
            raise ValueError("outside build")
        mapped = m["percent"][r, c] >= 50
    wet = rain - sun
    loss = 365250 * 2.1 * slope / (2 * 140)
    scores = np.array(
        [wet, wet - loss, wet - loss * (0.28 / 2.1), -slope, rain, rain - pet]
    )
    if not np.isfinite(scores).all():
        raise ValueError("missing forcing")
    print("sun, high, low, flat, rain, warmth")
    result = compare(at, mapped, scores)
    uncertainty(*result, mapped, scores[1])
    for lo, hi in ((0, 300), (300, 550), (550, 700), (700, 1230)):
        region = (1230 - r > lo) & (1230 - r <= hi)
        for on in (region, ~region):
            print(lo, hi, "in" if on is region else "out")
            result = compare(at[on], mapped[on], scores[:, on])
            if lo == 700 and on is not region:
                uncertainty(*result, mapped[on], scores[1, on])


if __name__ == "__main__":
    main(sys.argv[1])
