"""Why bogs begin too early and lie on steep ground (peat_early.yaml): the sample's squares with more ways for water to leave a slope.

uv run python experiments/peat_early.py run IN.npz STORE OUT.npz PROCESSES UNDER SIDE [sample|scout|dates [CLOGS [STREAMS]]]     UNDER 0 or 1, the ground below carries its share; SIDE "x6.1" or m a day; "scout" 500 of them, "dates" the squares round dated peats; CLOGS years in which side-flow falls by e to SIDE; the third word may be a file of squares; STREAMS mapped, or m2 of area x slope squared where a hollow begins
uv run python experiments/peat_early.py score IN.npz NAME=OUT.npz ...     the first is what the rest are held against
uv run python experiments/peat_early.py intime NAME=OUT.npz ...     runs of the squares round dated peats"""

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import peat_dates
import peat_sample
import peat_streams
from scipy.stats import rankdata

from wold.engine import Engine
from wold.history import nation, peat
from wold.history.guard import before
from wold.history.peat import BOG_M, START, WASHED
from wold.sources.ground import SUPERFICIAL, transmissivity

ROOT = Path(__file__).parents[1]
SLOPES = (0, 5, 10, 15, 20, 90)
CORES = 6.1  # times cores let through on a hillside, Di Prima et al. 2017
CLAYEY = (
    "till",
    "glaciolacustrine",
    "marine_estuarine",
    "lacustrine",
    "other_diamicton",
)


class Sloping(Engine):
    """An engine whose tight ground also drains through what lies under it, `below` mm a day, and whose soil drains sideways `side` times as fast."""

    below, side, clogs = (
        None,
        None,
        None,
    )  # `clogs`: years in which side-flow falls by e to `side` today, on ground that is not `clayey`
    clayey, century = None, 0

    def _slab(self, p, deep):
        new, side = Engine._slab(p, deep), self.side
        if self.clogs:
            side = np.where(
                self.clayey,
                CORES,
                side * np.exp(max(START - 100 * self.century, 0) / self.clogs),
            )
        return new | {"seep_days": new["seep_days"] / side}

    def reshape(self, **ground):
        self.century += 1
        super().reshape(**ground)

    def _derive(self):
        super()._derive()
        if self.below is not None:
            self._sink = np.ascontiguousarray(
                np.where(
                    self._base > 0, np.broadcast_to(self.below, self._base.shape), 0.0
                )
            )


def one(args):
    path, s, below, side, clogs, clayey, far, *tight = args
    how = {
        "below": None if below is None else below[:, None],
        "clogs": clogs,
        "clayey": clayey[:, None],
    }
    k = side
    if not side.startswith("x"):
        from wold.engine.core import _look

        with np.load(path) as z:
            k = float(side) * 1000 / _look(z["p_texture"][s], (2,))[..., 0]
    peat.Engine = type(
        "Here",
        (Sloping,),
        how | {"side": k if not isinstance(k, str) else float(k[1:])},
    )
    with np.load(path) as z:
        p, at = nation.take(z, s)
    if far is not None:
        p = replace(
            p,
            to_channel=far[:, 0],
            **({"slope": far[:, 1:]} if far.shape[1] > 1 else {}),
        )
    if tight:
        p = replace(p, tight=tight[0][:, None])
    bog, lost = peat.bogs(
        p,
        lambda age: {v: a[:1] if v == "pet" else a for v, a in at(age).items()},
        1,
        **nation.month(20),
        washes=WASHED,
    )
    return s, bog[:, 0].astype("f4"), lost


def under(path, store, s):
    """What rock or drift under each square carries away down its slope, mm a day."""
    f, z = before(store), np.load(path)
    r, c = z["at"][s].T
    kinds = {
        v: np.nan_to_num(f[v][r, c]).astype(int)
        for v in ("bedrock_class", "superficial_class")
    }
    return (
        1000 * transmissivity(kinds) * z["p_slope"][s, 0] / (2 * z["p_to_channel"][s])
    )


def run(
    path,
    store,
    out,
    processes,
    below,
    side,
    where="sample",
    clogs="0",
    streams="mapped",
):
    t = time.time()
    if where == "dates":
        r = peat_dates.records()
        near = peat_dates.around(np.load(path)["at"], r["x"], r["y"])
        s = np.unique(near[near >= 0])
    else:
        s, near = np.load(where if where.endswith(".npz") else peat_sample.PICKED)["square"], np.empty(0)
    if where == "scout":
        s = np.sort(np.random.default_rng(1).permutation(s)[:500])
    carried = under(path, store, s) if int(below) else None
    r, c = np.load(path)["at"][s].T
    far = (
        None
        if streams == "mapped"
        else peat_streams.hollows(np.load(path)["at"][s])[0][f"C {streams}"]
    )
    clayey = np.isin(
        np.nan_to_num(before(store)["superficial_class"][r, c]).astype(int),
        [SUPERFICIAL.index(k) for k in CLAYEY],
    )
    parts = [
        np.sort(i)
        for i in np.array_split(
            np.random.default_rng(0).permutation(len(s)), 4 * int(processes)
        )
    ]
    bog = np.zeros((START // 100, len(s)), "f4")
    with ProcessPoolExecutor(int(processes)) as pool:
        for i, (_, b, lost) in zip(
            parts,
            pool.map(
                one,
                [
                    (
                        path,
                        s[i],
                        None if carried is None else carried[i],
                        side,
                        float(clogs),
                        clayey[i],
                        None if far is None else far[i][:, None],
                    )
                    for i in parts
                ],
            ),
            strict=True,
        ):
            assert lost < 1e-6 and np.isfinite(b).all()
            bog[:, i] = b
    np.savez_compressed(
        out,
        square=s,
        near=near,
        bog=bog,
        how=json.dumps({"under": below, "side": side}),
    )
    print(f"{Path(out).stem}: {len(s):,} squares in {time.time() - t:.0f} s")


def ranged(value, blocks, draws=500):
    """`value(squares)` with whole 50 km blocks drawn again: middle and the ends of nine in ten."""
    rng, by = (
        np.random.default_rng(1),
        [np.flatnonzero(blocks == b) for b in np.unique(blocks)],
    )
    return np.percentile(
        [
            value(np.concatenate([by[k] for k in rng.integers(len(by), size=len(by))]))
            for _ in range(draws)
        ],
        [5, 95],
    )


def score(path, *arms):
    z = np.load(path)
    s = np.load(arms[0].split("=")[1])["square"]
    r, c = z["at"][s].T
    m = np.load(Path(__file__).parents[1] / "checks/data/peat_map.npz")
    assert (m["part"][r, c] == 1).all()
    mapped, slope = m["percent"][r, c] >= 50, np.degrees(np.arctan(z["p_slope"][s, 0]))
    spare = (z["k_pr"][s] - z["k_pet"][s]).sum(-1)
    blocks, wet = peat_sample.block(z["at"][s], 50), spare > 800
    first = None
    for a in arms:
        name, file = a.split("=")
        d = np.load(file)["bog"]
        bog, start = d[-1] >= BOG_M, START - 100 * (d >= BOG_M).argmax(0)

        def right(q, b=bog):
            return 100 * mapped[q][b[q]].mean()

        def rain(q, b=bog):
            return 100 * mapped[q][np.argsort(-spare[q])[: b[q].sum()]].mean()

        every = np.arange(len(s))
        print(
            f"{name}: bogs {100 * bog.mean():.1f} % of squares; right {right(every):.1f}, the rainiest {rain(every):.1f}, over them {ranged(lambda q: right(q) - rain(q), blocks).round(1)}; finds {100 * bog[mapped].mean():.0f} %"
        )  # noqa: B023
        print(
            "   wet squares by slope: "
            + ", ".join(
                f"{lo}-{hi} {100 * bog[k].mean():.0f} (mapped {100 * mapped[k].mean():.0f})"
                for lo, hi in zip(SLOPES, SLOPES[1:], strict=False)
                if (k := wet & (slope >= lo) & (slope < hi)).any()
            )
        )
        print(
            f"   starts, years ago: quarters {np.percentile(start[bog], [25, 50, 75])}; in the first 500 years {100 * np.mean(start[bog] >= START - 500):.0f} %; depth {np.median(d[-1][bog]):.2f} m"
        )
        if first is not None:
            both = bog & first[0]
            print(
                f"   beside the first: right {right(every) - first[2](every):+.1f} {ranged(lambda q: right(q) - first[2](q), blocks).round(1)}; bogs of both begin {np.median(first[1][both] - start[both]):.0f} years later, a tenth of them over {np.percentile(first[1][both] - start[both], 90):.0f}"
            )  # noqa: B023
        first = first or (bog, start, right)


def intime(*arms):
    """Of the dated peats with a bog of the first arm on one of their nine squares today, those whose bog had begun by the date."""
    r, begun = peat_dates.records(), {}
    age = peat_dates.calendar(r["oldest_uncal"])
    for name, file in (a.split("=") for a in arms):
        z = np.load(file)
        begun[name] = peat_dates.begun(
            {"peat": z["bog"], "near": z["near"], "square": z["square"]}
        )
    has = next(iter(begun.values())) >= 0
    for name, start in begun.items():
        s, d = start[has], age[has]
        print(
            f"{name}: of {has.sum()} records in time {100 * np.mean(s >= d):.1f} %, late {100 * np.mean((s >= 0) & (s < d)):.1f}, no bog {100 * np.mean(s < 0):.1f}"
        )


def bases(path, store, table):
    """The share of places begun by each age, as bog_curve.py: the oldest build base of each of 14 places against the first bog on the squares they lie on."""
    deal = {
        (q["lon"], q["lat"]): q
        for q in csv.DictReader(open(ROOT / "checks/data/peat_bases_split.csv"))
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
    with np.load(path) as z:
        at, tan = z["at"], z["p_slope"][:, 0]
    grid = np.full((1230, 660), -1)
    grid[at[:, 0], at[:, 1]] = np.arange(len(at))
    rows = [(grid[a, b], n, age) for a, b, n, age in rows if grid[a, b] >= 0]
    s = np.unique([v[0] for v in rows])
    kinds = np.nan_to_num(
        before(store)["superficial_class"][at[s, 0], at[s, 1]]
    ).astype(int)
    clayey = np.isin(kinds, [SUPERFICIAL.index(k) for k in CLAYEY])
    names, hollow = (
        sorted({v[1] for v in rows}),
        peat_streams.hollows(at[s])[0]["C 2000"],
    )
    old = np.array([max(v[2] for v in rows if v[1] == n) for n in names])
    print(
        f"{len(rows)} dates, {len(names)} places, {len(s)} squares; slopes {np.degrees(np.arctan(tan[s])).round()}"
    )
    print(
        "oldest bases by 10,000, 8,000, 6,000, 4,000 years ago",
        [round(float(np.mean(old >= a)), 2) for a in (10000, 8000, 6000, 4000)],
    )
    for name, side, clogs in (
        ("now", "x1", 0),
        ("1.6", "1.6", 5000),
        ("6", "6", 5000),
        ("12.4", "12.4", 5000),
        ("6, C 2000", "6", 5000),
    ):
        d = one(
            (
                path,
                s,
                None,
                side,
                clogs,
                clayey,
                hollow[:, None] if "C" in name else None,
            )
        )[1]
        start = np.where(d[-1] >= BOG_M, START - 100 * (d >= BOG_M).argmax(0), np.nan)
        first = np.array(
            [
                np.nanmax(
                    np.append(
                        start[np.searchsorted(s, [v[0] for v in rows if v[1] == n])], -1
                    )
                )
                for n in names
            ]
        )
        has = first >= 0
        gap = max(
            abs(np.mean(first[has] >= a) - np.mean(old >= a))
            for a in np.r_[first[has], old]
        )
        lead = first[has] - old[has]
        order = np.corrcoef(rankdata(first[has]), rankdata(old[has]))[0, 1]
        print(
            f"{name}: bogs in {has.sum()} places, begun by the same ages {[round(float(np.mean(first[has] >= a)), 2) for a in (10000, 8000, 6000, 4000)]}; gap {gap:.2f}; ahead of the dates by {np.median(lead):.0f} years in the middle, off by {np.mean(abs(lead)):.0f}; order {order:.2f}"
        )


if __name__ == "__main__":
    {"run": run, "score": score, "intime": intime, "bases": bases}[sys.argv[1]](
        *sys.argv[2:]
    )
