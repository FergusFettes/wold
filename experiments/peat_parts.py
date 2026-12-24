"""Bogs on squares cut in five equal parts by how their own ground drains (peat_early.yaml), with soils that clog and the nearest hollow.

uv run python experiments/peat_parts.py run IN.npz STORE OUT.npz PROCESSES scout|sample|dates|SQUARES.npz
uv run python experiments/peat_parts.py again IN.npz STORE WAS.npz UNITS.npz OUT.npz PROCESSES [square|old] [parts|square]     with drift and rock both counted
uv run python experiments/peat_parts.py score IN.npz NAME=RUN.npz ...     runs of one set of squares, in parts or whole
uv run python experiments/peat_parts.py intime NAME=RUN.npz ...
uv run python experiments/peat_parts.py bases IN.npz STORE BASES.csv"""

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import peat_dates
import peat_early
import peat_ground
import peat_sample
import peat_streams

from wold.history.guard import before
from wold.history.peat import BOG_M, START
from wold.sources.ground import SUPERFICIAL

MANY, SIDE, CLOGS = 5, "6", 5000.0


def grow(path, store, s, processes, tight=None):
    """Peat, m, (centuries, squares, parts)."""
    with np.load(path) as z:
        at = z["at"][s]
    far, tan = peat_streams.parts(at, MANY)
    kinds = np.nan_to_num(
        before(store)["superficial_class"][at[:, 0], at[:, 1]]
    ).astype(int)
    clayey = np.repeat(
        np.isin(kinds, [SUPERFICIAL.index(k) for k in peat_early.CLAYEY]), MANY
    )
    each, ground = np.repeat(s, MANY), np.stack([far.ravel(), tan.ravel()], 1)
    bits = np.array_split(
        np.random.default_rng(0).permutation(len(each)), 4 * processes
    )
    bog = np.zeros((START // 100, len(each)), "f4")
    with ProcessPoolExecutor(processes) as pool:
        for i, (_, b, lost) in zip(
            bits,
            pool.map(
                peat_early.one,
                [
                    (
                        path,
                        each[i],
                        None,
                        SIDE,
                        CLOGS,
                        clayey[i],
                        ground[i],
                        *(() if tight is None else (tight.ravel()[i],)),
                    )
                    for i in bits
                ],
            ),
            strict=True,
        ):
            assert lost < 1e-6 and np.isfinite(b).all()
            bog[:, i] = b
    return bog.reshape(len(bog), len(s), MANY)


def run(path, store, out, processes, where):
    t, near = time.time(), np.empty(0)
    s = np.load(where if where.endswith(".npz") else peat_sample.PICKED)["square"]
    if where == "dates":
        r = peat_dates.records()
        near = peat_dates.around(np.load(path)["at"], r["x"], r["y"])
        s = np.unique(near[near >= 0])
    elif where == "scout":
        s = np.sort(np.random.default_rng(1).permutation(s)[:500])
    np.savez_compressed(
        out, square=s, near=near, bog=grow(path, store, s, int(processes))
    )
    print(
        f"{Path(out).stem}: {len(s):,} squares in {MANY} parts in {time.time() - t:.0f} s"
    )


def again(path, store, was, units, out, processes, before="square", now="parts"):
    """The run `was` with ground tight by `peat_ground`, judged by the square or by its parts: only squares where that changes from `before` ("old" is the older rule)
    are grown again, since no square sees another."""
    t, d = time.time(), dict(np.load(was))
    s, z = d["square"], np.load(path)

    def judged(how):
        if how == "parts":
            return peat_ground.tight(path, units, s, slope=peat_streams.parts(z["at"][s], MANY)[1])
        one = z["p_tight"][s, 0] if how == "old" else peat_ground.tight(path, units, s)
        return np.repeat(one[:, None], MANY, 1)

    old, new = judged(before), judged(now)
    i = np.flatnonzero((new != old).any(1))
    same = np.setdiff1d(np.arange(len(s)), i)[:20]
    assert np.array_equal(grow(path, store, s[same], int(processes), new[same]), d["bog"][:, same])  # what is not grown again would come out alike
    d["bog"][:, i] = grow(path, store, s[i], int(processes), new[i])
    np.savez_compressed(out, **d)
    print(f"{Path(out).stem}: {len(i):,} of {len(s):,} squares grown again, {(new & ~old).sum()} parts newly tight, {(old & ~new).sum()} newly loose, in {time.time() - t:.0f} s")


def peat_of(file):
    d = np.load(file)
    return d, d["bog"] if d["bog"].ndim == 3 else d["bog"][..., None]


def score(path, *arms):
    z, first = np.load(path), None
    for a in arms:
        name, file = a.split("=")
        d, bog = peat_of(file)
        s = d["square"]
        r, c = z["at"][s].T
        m = np.load(peat_early.ROOT / "checks/data/peat_map.npz")
        assert (m["part"][r, c] == 1).all()
        percent, slope, spare = (
            m["percent"][r, c].astype(float),
            np.degrees(np.arctan(z["p_slope"][s, 0])),
            (z["k_pr"][s] - z["k_pet"][s]).sum(1),
        )
        mapped, blocks, share = (
            percent >= 50,
            peat_sample.block(z["at"][s], 50),
            100 * (bog[-1] >= BOG_M).mean(-1),
        )
        has, start = (
            share >= 50,
            START - 100 * (bog >= BOG_M).argmax(0)[bog[-1] >= BOG_M],
        )

        def right(q, b=has):
            return 100 * mapped[q][b[q]].mean()  # noqa: B023

        def rain(q, b=has):
            return 100 * mapped[q][np.argsort(-spare[q])[: b[q].sum()]].mean()  # noqa: B023

        every, bands = (
            np.arange(len(s)),
            list(zip(peat_early.SLOPES, peat_early.SLOPES[1:], strict=False)),
        )
        wet = [(spare > 800) & (slope >= lo) & (slope < hi) for lo, hi in bands]
        print(
            f"{name}: bog on {share.mean():.1f} % of the ground (mapped {percent.mean():.1f}), bog squares {100 * has.mean():.1f} %; right {right(every):.1f}, the rainiest {rain(every):.1f}, over them {peat_early.ranged(lambda q: right(q) - rain(q), blocks).round(1)}; finds {100 * has[mapped].mean():.0f} %"
        )  # noqa: B023
        print(
            "   wet squares by slope, half bog (mapped); mean share (mapped): "
            + ", ".join(
                f"{lo}-{hi} {100 * has[k].mean():.0f} ({100 * mapped[k].mean():.0f}); {share[k].mean():.0f} ({percent[k].mean():.0f})"
                for (lo, hi), k in zip(bands, wet, strict=True)
                if k.any()
            )
        )
        print(
            f"   likeness of shares to the map's {np.corrcoef(share, percent)[0, 1]:.2f}, of spare rain {np.corrcoef(spare, percent)[0, 1]:.2f}; starts, quarters {np.percentile(start, [25, 50, 75])}, in the first 500 years {100 * np.mean(start >= START - 500):.0f} %; depth {np.median(bog[-1][bog[-1] >= BOG_M]):.2f} m"
        )
        if first is not None:
            print(
                f"   beside the first: right {right(every) - first(every):+.1f} {peat_early.ranged(lambda q: right(q) - first(q), blocks).round(1)}"
            )  # noqa: B023
        first = first or right


def first_peat(file):
    d, bog = peat_of(file)
    return peat_dates.begun(
        {"peat": _lasting(bog), "near": d["near"], "square": d["square"]}
    )


def _lasting(bog):
    """Peat on the part of each square where it has lasted longest."""
    kept = np.logical_and.accumulate((bog >= BOG_M)[::-1]).sum(0)
    return np.take_along_axis(bog, kept.argmax(-1)[None, :, None], -1)[..., 0]


def intime(*arms):
    age, start = (
        peat_dates.calendar(peat_dates.records()["oldest_uncal"]),
        {a.split("=")[0]: first_peat(a.split("=")[1]) for a in arms},
    )
    has = next(iter(start.values())) >= 0
    for name, v in start.items():
        print(
            f"{name}: of {has.sum()} records in time {100 * np.mean(v[has] >= age[has]):.1f} %, late {100 * np.mean((v[has] >= 0) & (v[has] < age[has])):.1f}, no bog {100 * np.mean(v[has] < 0):.1f}"
        )


def bases(path, store, table):
    deal = {
        (q["lon"], q["lat"]): q
        for q in csv.DictReader(
            open(peat_early.ROOT / "checks/data/peat_bases_split.csv")
        )
        if q["part"] == "build"
    }
    rows = [
        (
            1229 - int(float(q["y"])) // 1000,
            int(float(q["x"])) // 1000,
            int(q["place"]),
            float(v["age_cal_bp"]),
        )
        for v in csv.DictReader(open(table))
        if (q := deal.get((v["lon"], v["lat"])))
    ]
    at = np.load(path)["at"]
    grid = np.full((1230, 660), -1)
    grid[at[:, 0], at[:, 1]] = np.arange(len(at))
    rows = [(grid[a, b], n, age) for a, b, n, age in rows if grid[a, b] >= 0]
    s, names = np.unique([v[0] for v in rows]), sorted({v[1] for v in rows})
    old = np.array([max(v[2] for v in rows if v[1] == n) for n in names])
    bog = grow(path, store, s, 1)
    start = np.where(bog[-1] >= BOG_M, START - 100 * (bog >= BOG_M).argmax(0), -1).max(
        -1
    )
    first = np.array(
        [
            start[np.searchsorted(s, [v[0] for v in rows if v[1] == n])].max()
            for n in names
        ]
    )
    has = first >= 0
    gap, lead = (
        max(
            abs(np.mean(first[has] >= a) - np.mean(old >= a))
            for a in np.r_[first[has], old]
        ),
        first[has] - old[has],
    )
    print(
        f"bases: a bog in {has.sum()} of {len(names)} places; gap {gap:.2f}; ahead by {np.median(lead):.0f} years in the middle, off by {np.mean(abs(lead)):.0f}; order {np.corrcoef(first[has].argsort().argsort(), old[has].argsort().argsort())[0, 1]:.2f}"
    )


if __name__ == "__main__":
    {"run": run, "again": again, "score": score, "intime": intime, "bases": bases}[
        sys.argv[1]
    ](*sys.argv[2:])
