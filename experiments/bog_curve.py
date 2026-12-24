"""The share of bogs begun by each age, model against dates (bog_history.yaml).

uv run python experiments/bog_curve.py STORE LINES BASES.csv PART     build only until a rule is ready; under a minute"""

import csv
import sys

import numpy as np
from bog_history import TREES, begun, grow
from bog_start import places
from wold.history.climate import Past
from wet_ground import ROOT

from wold.store import fetch

AGES, DRAWS = np.arange(11_500, 0, -500), 8


def curve(start):
    """The share begun by each age, of those that ever begin."""
    s = np.asarray(start, float)
    s = s[np.isfinite(s)]
    return (s[:, None] >= AGES).mean(0)


def gap(a, b):
    ages = np.unique(np.r_[a, b])
    return np.abs((a[:, None] >= ages).mean(0) - (b[:, None] >= ages).mean(0)).max()


def main(store: str, lines: str, bases: str, part: str) -> None:
    f = fetch([0, 0, 660_000, 1_230_000], "open", store).fields
    deal = {(r["lon"], r["lat"]): r for r in csv.DictReader(open(ROOT / "checks/data/peat_bases_split.csv"))}
    rows = [(1229 - int(float(q["y"])) // 1000, int(float(q["x"])) // 1000, int(q["place"]), float(r["age_cal_bp"]))
            for r in csv.DictReader(open(bases)) if (q := deal.get((r["lon"], r["lat"]))) and q["part"] == part]
    rows = [r for r in rows if np.isfinite(f["pr"][r[0], r[1]].sum())]
    at = np.unique([r[:2] for r in rows], axis=0)
    square = {tuple(v): i for i, v in enumerate(at)}
    p, k = places(store, at[:, 0], at[:, 1], lines)
    past = Past(k, at[:, 1] * 1000 + 500.0, (1229 - at[:, 0]) * 1000 + 500.0)
    names = sorted({r[2] for r in rows})
    old = np.array([max(r[3] for r in rows if r[2] == n) for n in names])
    mine = [[square[r[:2]] for r in rows if r[2] == n] for n in names]
    firsts, ever = [], []
    for seed in range(DRAWS):
        peat, _ = grow(p, past.at, {"open ground": TREES["open ground"]}, seed=seed)
        first = begun(peat[:, 0])
        firsts.append([np.nanmax(first[i]) if np.isfinite(first[i]).any() else np.nan for i in mine])
        ever.append(np.isfinite(firsts[-1]).sum())
    band = np.stack([curve(v) for v in firsts])
    print(f"{part}: {len(names)} places, bogs in {min(ever)} to {max(ever)} by draw")
    print("years ago      dates' places   model, middle and band")
    for i, a in enumerate(AGES):
        if a % 1000 == 0 or a == 11_500:
            print(f"{a:8d} {curve(old)[i]:14.2f} {np.median(band[:, i]):12.2f}  {band[:, i].min():.2f} to {band[:, i].max():.2f}")
    rng = np.random.default_rng(0)
    gaps, chance = [], []
    for v in firsts:
        v = np.array(v)[np.isfinite(v)]
        gaps.append(gap(v, old))
        both = np.r_[v, old]
        for _ in range(250):
            q = rng.permutation(both)
            chance.append(gap(q[: len(v)], q[len(v):]))
    print(f"largest gap {np.median(gaps):.2f} ({min(gaps):.2f} to {max(gaps):.2f}); one time in twenty by luck {np.quantile(chance, 0.95):.2f}")
    by = {n: sorted(r[3] for r in rows if tuple(r[:2]) == tuple(at[n])) for n in range(len(at))}
    for n, v in by.items():
        if len(v) >= 5:
            print(f"one square with {len(v)} dates: they span {v[-1] - v[0]:.0f} years, spread {np.std(v):.0f}; all dates' spread {np.std([r[3] for r in rows]):.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
