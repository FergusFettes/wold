"""wold's peat under three climates against the oldest dates of British peats, build places only (peat_dates.yaml). Local use only: the table has no stated licence.

uv run python experiments/peat_dates.py run IN.npz OUT.npz PROCESSES     WOLD_RAW_PATH set
uv run python experiments/peat_dates.py score NAME=OUT.npz ..."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wold.history.nation import one
from wold.history.peat import BOG_M, RULES, START, WASHED
from wold.sources import Raw

DRAWS, STEPS = 2000, 20


def file(name: str):
    return next(p for d in Raw.default(download=False).dirs if (p := d / name).exists())


def records() -> dict:
    r = [v for v in csv.DictReader(open(file("payne2016/build.csv"))) if v["oldest_uncal"].replace(".", "").isdigit()]  # seven have words there
    return {k: np.array([float(v[k]) for v in r]) for k in ("x", "y", "oldest_uncal")} | {"place": np.array([v["place"] for v in r])}


def calendar(age) -> np.ndarray:
    """Years before 1950 for radiocarbon ages: the middle of the curve's own spread round each."""
    c = np.loadtxt(file("intcal20/intcal20.14c"), delimiter=",", comments="#")[::-1]
    even = np.arange(0, 20_000, 5)
    mean, sd = (np.interp(even, c[:, 0], c[:, k]) for k in (1, 2))
    like = np.exp(-(((np.asarray(age)[:, None] - mean) / sd) ** 2) / 2) / sd
    whole = like.cumsum(1)
    return even[(whole >= whole[:, -1:] / 2).argmax(1)]


def around(at, x, y) -> np.ndarray:
    """The nine squares round each point as rows of `at`, -1 where there is none: (points, 9)."""
    grid = np.full((at[:, 0].max() + 3, at[:, 1].max() + 3), -1)
    grid[at[:, 0], at[:, 1]] = np.arange(len(at))
    row, col = 1229 - y.astype(int) // 1000, x.astype(int) // 1000
    return np.stack([grid[row + i, col + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 1)


def run(path: str, out: str, processes: str) -> None:
    r, at = records(), np.load(path)["at"]
    near = around(at, r["x"], r["y"])
    s = np.unique(near)
    s = s[s >= 0]
    use = RULES["standard"] | {"washes": WASHED}
    parts = np.array_split(np.random.default_rng(0).permutation(len(s)), 4 * int(processes))
    peat = np.zeros((START // 100, len(s)))
    with ProcessPoolExecutor(int(processes)) as pool:
        for i, (_, bog, fen, _) in zip(parts, pool.map(one, [(path, np.sort(s[i]), STEPS, 1, use) for i in parts]), strict=True):
            peat[:, np.sort(i)] = np.maximum(bog, fen)[:, 0]
    assert np.isfinite(peat).all()
    np.savez_compressed(out, square=s, near=near, peat=peat)
    print(f"{len(r['x'])} records, {len(s):,} squares")


def begun(z) -> np.ndarray:
    """Years before 1950 at which each record's nine squares first held peat that lasts till now; nan where none has any now."""
    has = z["peat"] >= BOG_M
    kept = np.logical_and.accumulate(has[::-1])[::-1]  # without a break from then to now
    first = np.where(kept[-1], START - 100 * kept.argmax(0), np.nan)
    row = np.where(z["near"] >= 0, np.searchsorted(z["square"], z["near"]), len(first))
    return np.nan_to_num(np.append(first, np.nan)[row], nan=-1).max(1)


def score(*arms: str) -> None:
    r = records()
    age, names = calendar(r["oldest_uncal"]), [a.split("=")[0] for a in arms]
    start = np.stack([begun(np.load(a.split("=")[1])) for a in arms])
    has = (start >= 0).all(0)
    print(f"{len(age)} records in {len(np.unique(r['place']))} places; dates {np.percentile(age, [10, 50, 90]).astype(int)}, years before 1950, at one, five and nine in ten")
    print("none: " + ", ".join(f"{n} {np.mean(s < 0):.0%}" for n, s in zip(names, start, strict=True)) + f"; {has.sum()} have peat today under all")
    age, start = age[has], start[:, has]
    good = start >= age
    _, of = np.unique(r["place"][has], return_inverse=True)
    n = of.max() + 1
    count = np.stack([np.bincount(of, g, n) for g in [*good, np.ones(len(age))]])
    pick = np.random.default_rng(0).integers(n, size=(DRAWS, n))
    drawn = count[:, pick].sum(-1)
    share = drawn[:-1] / drawn[-1]
    for k, name in enumerate(names):
        late = (age - start[k])[~good[k]]
        print(f"{name}: in time {good[k].mean():.1%}, {np.percentile(share[k], 5):.1%} to {np.percentile(share[k], 95):.1%}; late by {np.median(late) if len(late) else 0:.0f} years in the middle, {len(late)} records")
        for lo, hi in ((0, 6000), (6000, 9000), (9000, 20_000)):
            on = (age >= lo) & (age < hi)
            print(f"    dates {lo:,} to {hi:,}: {good[k][on].sum()} of {on.sum()} in time")
        for j in range(k):
            d = share[k] - share[j]
            print(f"  against {names[j]}: {good[k].mean() - good[j].mean():+.1%}, {np.percentile(d, 5):+.1%} to {np.percentile(d, 95):+.1%}")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]](*sys.argv[2:])
