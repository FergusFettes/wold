"""Can the two readings that would narrow wold most be had from open data, and what is the least campaign (leak_readings.yaml). Building parts alone; counts and widths of error are printed, never a mean to set beside wold.

PYTHONPATH holds the experiments of exp/leak-range and exp/leak-rivals; RANGE is the first one's folder; the rest as leak_wales.py. One process.
uv run --with scikit-learn python experiments/leak_readings.py counts RANGE OUT STORE COUNTRIES ARMS JULY LANDIS TERRAIN
uv run --with scikit-learn python experiments/leak_readings.py real RANGE TERRAIN
uv run --with scikit-learn python experiments/leak_readings.py depth|starts RANGE OUT STORE COUNTRIES ARMS JULY LANDIS DARTMOOR
uv run --with scikit-learn python experiments/leak_readings.py worth RANGE RIVALS OUT STORE COUNTRIES DARTMOOR"""

import csv
import sys
from pathlib import Path

import numpy as np

WET, HILL, NEAR, AGAIN = 700, 7, ("b0058", "c0061", "c0106"), 1000


def half(v):
    """Half the width from 5 to 95 %."""
    return np.ptp(np.nanquantile(v, (0.05, 0.95))) / 2


def times(v, truth):
    """How many times out, 5 to 95 % either side, and the lean."""
    v = np.log(np.maximum(np.asarray(v), 1e-4) / truth)
    return np.exp(half(v)), np.exp(np.median(v))


def crossings(at, side, a=0, b=0):
    """Which 1 km squares hold a crossing of a grid of `side` km, moved by whole km."""
    return ((1229 - at[:, 0] - b) % side == 0) & ((at[:, 1] - a) % side == 0)


def scatter(path):
    """Spread of the log of depth within a square, from Dartmoor's building points."""
    r = list(csv.DictReader(open(path)))
    sq = np.array(
        [
            int(float(q["easting"])) // 1000 * 10000 + int(float(q["northing"])) // 1000
            for q in r
        ]
    )
    v = np.log(np.maximum([float(q["depth"]) for q in r], 5))
    _, i, n = np.unique(sq, return_inverse=True, return_counts=True)
    left = v - (np.bincount(i, v) / n)[i]
    return np.sqrt((left**2).sum() / (len(v) - len(n)))


def tilts(x, terrain):
    """Slope in degrees of 50 m ground at places `x`: at the spot, and the middle within 250 m."""
    from leak_drawn import Grid, Raw, os_terrain50

    raw, out = Raw([Path(terrain)], download=False), np.zeros((len(x), 2))
    for j, (e, n) in enumerate(x // 50 * 50):
        z = os_terrain50(
            raw, Grid("EPSG:27700", 50, e - 500, n - 500, e + 550, n + 550)
        )
        t = np.degrees(
            np.arctan(np.hypot(*np.gradient(np.where(np.isfinite(z), z, 0.0), 50)))
        )
        out[j] = t[10, 10], np.median(t[5:16, 5:16])
    return out


def counts(folder, out, store, countries, arms, july, landis, terrain):
    import leak_wales as lw
    import peat_dates

    s, (_, pits, _, _, english) = lw.start(out, store, countries, arms, july, landis)
    g = np.load(Path(folder) / "out/prepared.npz")
    spare = lw.climate(out, s.every)[:, 0]
    nation, wet = s.of(s.every)[1], spare >= WET
    for side in (10, 5):
        on = crossings(s.every, side) & wet
        print(
            f"  crossings of the {side} km grid on wet building squares: "
            + ", ".join(
                f"{n} {(on & (nation == k)).sum()}" for k, n in enumerate(lw.NATIONS)
            )
        )
    print(
        "  wet building squares: "
        + ", ".join(
            f"{n} {(wet & (nation == k)).sum():,} of {(nation == k).sum():,}"
            for k, n in enumerate(lw.NATIONS)
        )
    )
    b, at, _, thick, english = lw.soils(
        out, countries, landis, lw.Ground(out, store, countries, arms).f
    )
    here = lw.climate(out, at)[:, 0] >= WET
    v = thick[here]
    rng = np.random.default_rng(1)
    again = (
        v[rng.integers(len(v), size=(4000, len(v)))].mean(1) if len(v) else np.zeros(1)
    )
    print(
        f"  LandIS pits on wet building squares: England {(here & english).sum()}, Wales {(here & ~english).sum()}; {(v > 0).sum()} with any peat; their mean is known to {times(again, v.mean())[0]:.2f} times"
    )

    r = peat_dates.records()
    age = peat_dates.calendar(r["oldest_uncal"])
    rows = [
        v
        for v in csv.DictReader(open(peat_dates.file("payne2016/build.csv")))
        if v["oldest_uncal"].replace(".", "").isdigit()
    ]
    tilt, about = tilts(np.column_stack([r["x"], r["y"]]), terrain).T
    near = g["near"]
    deg = np.degrees(np.arctan(g["slope"]))
    own = np.array(
        [
            np.nanmean(np.where(g["there"][q[q >= 0]], deg[q[q >= 0]], np.nan))
            if (q >= 0).any()
            else np.nan
            for q in near
        ]
    )
    some = np.array(
        [
            np.mean(deg[q[q >= 0]][g["there"][q[q >= 0]]] >= HILL)
            if (q >= 0).any()
            else np.nan
            for q in near
        ]
    )
    exact = np.array(
        [
            float(x) % 100 != 0 or float(y) % 100 != 0
            for x, y in zip(r["x"], r["y"], strict=True)
        ]
    )
    for name, on in (
        ("50 m ground at the spot", tilt >= HILL),
        ("middle of 250 m round it", about >= HILL),
        ("mean of the nine squares' fifths", own >= HILL),
        ("both", (tilt >= HILL) & (own >= HILL)),
        ("spot under 3 degrees", tilt < 3),
    ):
        k = len(np.unique(r["place"][on]))
        print(
            f"  Payne building dates, {name}{'' if 'under' in name else f' at or over {HILL}'}: {on.sum()} of {len(on)}, {k} places; places told to under 100 m {(on & exact).sum()}; proxies and stratigraphy marks {sorted({v['stratigraphy'] for v, o in zip(rows, on, strict=True) if o})}"
        )
        if on.sum() > 2:
            of = [
                np.flatnonzero(on & (r["place"] == p))
                for p in np.unique(r["place"][on])
            ]
            m = [
                np.median(
                    age[
                        np.concatenate(
                            [of[j] for j in rng.integers(len(of), size=len(of))]
                        )
                    ]
                )
                for _ in range(4000)
            ]
            print(
                f"    middle of their oldest dates known to +-{half(m):.0f} years by places; spread of single ones {np.std(age[on]):.0f}"
            )
    print(
        f"  share of ground over {HILL} degrees in the nine squares round a date, quartiles: {np.nanquantile(some, (0.25, 0.5, 0.75)).round(2).tolist()}"
    )
    for name in ("peat_bases_split", "peat_starts_split"):
        q = [
            v
            for v in csv.DictReader(open(f"checks/data/{name}.csv"))
            if v["part"] == "build"
        ]
        if "bases" in name:
            deep = {(int(v["x"]), int(v["y"])) for v in q}
            print(
                f"    bases' ages: spread {np.std(g['base_age']):.0f} years for {len(deep)} spots"
            )
        t = tilts(np.array([[float(v["x"]), float(v["y"])] for v in q]), terrain)[:, 0]
        print(
            f"  {name}, building: {len(q)}, slope at the spot over {HILL} degrees {(t >= HILL).sum()} at {len({v['place'] for v, o in zip(q, t >= HILL, strict=True) if o})} places; over 4 {(t >= 4).sum()}; middle slope {np.median(t):.1f}"
        )


def ground(folder, out, store, countries, july):
    """The sample's squares, by nation and rain to spare, with the never-ploughed share and the map's deep peat."""
    import leak_wales as lw

    s = lw.Squares(out, countries, july, store)
    g = dict(np.load(Path(folder) / "out/prepared.npz"))
    on = np.flatnonzero(
        g["sampled"]
        & ((g["pr"] - g["sun"]).sum(1) >= WET)
        & (g["free"] > 0.05)
        & g["there"].any(1)
    )
    return s, g, on, s.of(g["at"][on])[1]


def depth(folder, out, store, countries, arms, july, landis, dartmoor):
    from scipy.spatial import cKDTree

    s, g, on, nation = ground(folder, out, store, countries, july)
    sd, rng = scatter(dartmoor), np.random.default_rng(2)
    noise = lambda size: np.exp(rng.normal(-(sd**2) / 2, sd, size))  # noqa: E731
    at, free, there = g["at"][on], g["free"][on], g["there"][on]
    print(
        f"  spread of the log of depth within a square {sd:.2f}; wet squares of the sample {len(on):,}: {np.bincount(nation, minlength=3).tolist()}"
    )
    z = np.load("checks/data/peat_depth.npz")
    known = z["part"] == 1
    probe = z["depth"][known].astype(float)
    probe = probe / (100 if np.nanmedian(probe) > 10 else 1)
    probe = probe[probe > 0.4]
    mapped = {tuple(v): d for v, d in zip(s.at, s.deep, strict=True)}
    share = np.array([mapped.get(tuple(v), np.nan) for v in at])
    has = np.isfinite(share)
    print(
        f"  the map's world: {has.sum()} never-ploughed wet squares; {len(probe)} English building probes over 0.4 m"
    )

    def wold(name):
        deep = np.load(Path(folder) / f"out/whole/full-{name}-0.npz")["deep"][on]
        pick = np.cumsum(there, 1) / there.sum(1, keepdims=True)

        def spots(q, each):
            u = rng.random((*q.shape, each))
            k = (u[..., None] > pick[q][..., None, :]).sum(-1).clip(0, 4)
            return deep[q[..., None], k] * noise(u.shape)

        return np.ones(len(on), bool), spots

    def maps():
        def spots(q, each):
            u = rng.random((*q.shape, each))
            return np.where(
                u < share[q][..., None],
                probe[rng.integers(len(probe), size=u.shape)],
                rng.uniform(0, 0.4, u.shape),
            )

        return has, spots

    for name, (use, spots) in [(f"wold {v}", wold(v)) for v in NEAR] + [
        ("maps", maps())
    ]:
        w = free * use
        big = spots(rng.choice(len(on), size=200_000, p=w / w.sum())[None], 1)[0, :, 0]
        big = {k: f(big) for k, f in CUT.items()}
        print(
            f"  {name}; grids, moved by lot, one pit at each crossing on ground never ploughed: how many times out, whole depth | cut off at 1 m | share over 0.5 m"
        )
        weigh = np.array([(free * use * (nation == c)).sum() for c in range(3)])
        for label, many in GRIDS.items():
            total = np.zeros((AGAIN, 3))
            true, pits = np.zeros(3), 0
            for c in np.flatnonzero(many):
                mine = np.flatnonzero(use & (nation == c))
                lone, tree = free[mine] / free[mine].sum(), cKDTree(at[mine])
                whole = spots(
                    mine[rng.choice(len(mine), size=100_000, p=lone)][None], 1
                )[0, :, 0]
                true += weigh[c] * np.array([f(whole) for f in CUT.values()])
                side = 10 if many[c] < 400 else 5
                lattice = np.stack(
                    np.meshgrid(np.arange(0, 1230, side), np.arange(0, 660, side)), -1
                ).reshape(-1, 2)
                for a in range(
                    AGAIN
                ):  # the sample stands in for all squares, spread as a grid is, and no more pits than the grid has there
                    d, i = tree.query(lattice + rng.random(2) * side)
                    i = mine[rng.permutation(i[d <= side / 2])[: many[c]]]
                    i = i[rng.random(len(i)) < free[i]]
                    v = spots(i[None], 1)[0, :, 0]
                    pits += len(v) / AGAIN
                    total[a] += weigh[c] * np.array([f(v) for f in CUT.values()])
            print(
                f"    {label}, {pits:.0f} pits on wild ground: "
                + " | ".join(f"{times(total[:, j], true[j])[0]:.2f}" for j in range(3))
            )
        for label, pits in (
            ("10 km", 200),
            ("5 km", 793),
        ):  # pits say how deep to 1 m; a lot of those that reach it are probed to the floor
            mine = np.flatnonzero(use & (nation == 2))
            lone = free[mine] / free[mine].sum()
            true = spots(mine[rng.choice(len(mine), size=200_000, p=lone)][None], 1)[
                0, :, 0
            ].mean()
            v = spots(
                mine[
                    rng.choice(
                        len(mine), size=(AGAIN, int(pits * free[mine].mean())), p=lone
                    )
                ],
                1,
            )[..., 0]
            over = v > 1
            line = []
            for m in (15, 30, 45, 60, 90):
                got = [
                    np.minimum(d, 1).mean()
                    + o.mean() * ((d[o] - 1)[:m].mean() if o.any() else 0)
                    for d, o in zip(v, over, strict=True)
                ]
                line.append(f"{m} {times(got, true)[0]:.2f}")
            print(
                f"    Scotland's {label} pits by lot, {over.sum(1).mean():.0f} of {v.shape[1]} reach 1 m; whole depth, with so many of those probed: "
                + ", ".join(line)
            )
        for each in (1, 4, 8):
            line = []
            for n in (30, 50, 75, 100, 150, 200):
                v = spots(rng.choice(len(on), size=(AGAIN, n), p=w / w.sum()), each)
                line.append(
                    f"{n}: "
                    + "/".join(
                        f"{times(f(v.reshape(AGAIN, -1), 1), big[k])[0]:.2f}"
                        for k, f in CUT.items()
                        if k != "over"
                    )
                )
            print(
                f"    squares by lot, {each} spots in each, times out for whole depth/cut off at 1 m: "
                + ", ".join(line)
            )


GRIDS = {  # pits on wet building squares, England, Wales, Scotland
    "Scotland's 10 km pits and the English and Welsh ones in hand": (93, 83, 200),
    "Scotland's 10 km pits alone": (0, 0, 200),
    "Scotland's 5 km pits and the English and Welsh ones in hand": (93, 83, 793),
    "Scotland's 5 km pits alone": (0, 0, 793),
}
CUT = {
    "whole": lambda v, a=None: np.mean(v, a),
    "cut": lambda v, a=None: np.minimum(v, 1).mean(a),
    "over": lambda v, a=None: (v > 0.5).mean(a),
}


def starts(folder, out, store, countries, arms, july, landis, dartmoor):
    """Cores on bogs over 7 degrees by lot."""
    s, g, on, _ = ground(folder, out, store, countries, july)
    rng = np.random.default_rng(3)
    for name in NEAR:
        z = np.load(Path(folder) / f"out/whole/full-{name}-0.npz")
        q = np.argwhere(
            g["sampled"][:, None]
            & g["there"]
            & (z["deep"] >= 0.1)
            & (np.degrees(np.arctan(g["slope"])) >= HILL)
            & (g["free"] > 0.05)[:, None]
        )
        start, w = z["start"][q[:, 0], q[:, 1]].astype(float), g["free"][q[:, 0]]
        o = np.argsort(start)
        mid = start[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)]
        block = g["at"][q[:, 0]] // 10
        _, b = np.unique(block[:, 0] * 1000 + block[:, 1], return_inverse=True)
        of = [np.flatnonzero(b == k) for k in range(b.max() + 1)]
        size = np.array([w[i].sum() for i in of])
        print(
            f"  wold {name}: {len(q)} fifths of bog over {HILL} degrees, starts spread {np.std(start):.0f} years, a quarter to three quarters {np.ptp(np.quantile(start, (0.25, 0.75))):.0f}"
        )
        for spot in (0, 500, 1000):
            line = []
            for n in (30, 60, 100, 150, 200, 300):
                v = start[
                    rng.choice(len(q), size=(AGAIN, n), p=w / w.sum())
                ] + rng.normal(0, np.hypot(60, spot), (AGAIN, n))
                line.append(f"{n} {half(np.median(v, 1) - mid):.0f}")
            print(
                f"    single cores by lot, spots scatter by {spot}: +-years "
                + ", ".join(line)
            )
        line = []
        for places, each in ((20, 5), (30, 5), (40, 5), (30, 3), (50, 3), (80, 3)):
            p = rng.choice(len(of), size=(AGAIN // 2, places), p=size / size.sum())
            v = np.array(
                [
                    np.median(
                        np.concatenate([start[rng.choice(of[k], each)] for k in row])
                        + rng.normal(0, np.hypot(60, 500), places * each)
                    )
                    for row in p
                ]
            )
            line.append(f"{places}x{each} {half(v - mid):.0f}")
        print(
            "    10 km squares by lot, cores in each, scatter 500: " + ", ".join(line)
        )


def real(folder, terrain):
    """Single cores drawn from the spread of real dates on slopes, which wold's Britains start too alike to show."""
    import peat_dates

    rng, r = np.random.default_rng(5), peat_dates.records()
    age = peat_dates.calendar(r["oldest_uncal"])
    steep = tilts(np.column_stack([r["x"], r["y"]]), terrain)[:, 0] >= HILL
    base = np.load(Path(folder) / "out/prepared.npz")["base_age"]
    for name, v in (
        ("oldest dates over 7 degrees", age[steep]),
        (
            "the same, one a place",
            np.array(
                [
                    age[steep & (r["place"] == p)].max()
                    for p in np.unique(r["place"][steep])
                ]
            ),
        ),
        ("building bases, all slopes", base),
    ):
        line = [
            f"{n} {half(np.median(v[rng.integers(len(v), size=(4000, n))] + rng.normal(0, 250, (4000, n)), 1)):.0f}"
            for n in (30, 60, 100, 200, 300, 400, 600)
        ]
        print(
            f"  {name}: {len(v)}, spread {np.std(v):.0f}, a quarter to three quarters {np.ptp(np.quantile(v, (0.25, 0.75))):.0f}; single cores by lot from such a spread, +-years: "
            + ", ".join(line)
        )


def worth(folder, rivals, out, store, countries, dartmoor):
    """whole_stand.grown's sum for other forms of the two readings."""
    import whole_range as wr
    import whole_stand as st

    o = Path(folder) / "out"
    whole = o / "whole"
    t = wr.Told(
        rivals,
        out,
        store,
        countries,
        str(Path(out) / "slopes-tenths-1225.npz"),
        str(o / "prepared.npz"),
        str(o / "whole-sample.npz"),
        dartmoor,
        [str(p) for p in whole.glob("r0-*.npz")],
    )
    q, w, scots = t.nat, t.z["share"], t.s.scots[t.r]
    wet, hill = t.spare[q] >= WET, t.deg[q] >= HILL
    extra = []
    again = t.__call__

    def told(z):
        d, b = z["deep"][q], z["start"][q]
        a = lambda v, on: np.average(v[on], weights=w[on])  # noqa: E731
        bog = d >= 0.1
        m = lambda on: wr.reading.middle(b[on], w[on]) if on.sum() > 9 else np.nan  # noqa: E731
        extra.append(
            [
                np.log(max(a(d, wet), 1e-3)),
                np.log(max(a(np.minimum(d, 1), wet), 1e-3)),
                a(d > 0.5, wet),
                np.log(max(a(d, wet & scots), 1e-3)),
                np.log(max(a(np.minimum(d, 1), wet & scots), 1e-3)),
                m(bog & hill),
                m(bog & hill & wet),
                a(b > 6000, bog & hill) if (bog & hill).sum() > 9 else np.nan,
            ]
        )
        return again(z)

    first, u, y, _ = st.gather(told, whole)
    gap, asked = st.joint(y, 0, t.mapped), ("Britain", "store", "start")
    w8 = np.exp(-(gap**2) / (2 * st.NEARNESS**2))
    x = np.array(extra).T
    names = [
        ("mean depth on wet ground", np.log(1.15)),
        ("the same cut off at 1 m", np.log(1.15)),
        ("share of wet ground over 0.5 m, 5 points", 0.05),
        ("mean depth, Scotland alone", np.log(1.15)),
        ("Scotland, cut off at 1 m", np.log(1.15)),
        ("middle start over 7 degrees, 300 years", 300),
        ("the same, wet ground alone", 300),
        ("share of them begun before 6,000 years ago, 10 points", 0.1),
    ]
    wider = [
        (n.replace("300", "600"), e * 2)
        if e == 300
        else (f"{n}, 1.3 times", np.log(1.3))
        for n, e in names[:7]
        if e != 0.05
    ]
    wider += [("middle start over 7 degrees, 1,000 years", 1000)]
    wider += [
        (f"Scotland, cut off at 1 m, {e} times", np.log(e)) for e in (1.2, 1.25, 1.4)
    ]
    cols = [x[j] for j in range(8)] + [x[j] for j in (0, 1, 3, 4, 5, 6, 5, 4, 4, 4)]
    a = np.array([y[k, 0] for k in asked])
    print(
        f"  {len(gap)} Britains, as good as {w8.sum() ** 2 / (w8**2).sum():.0f}; spread left of deep bog, all peat, middle start; their mean (5 to 95 %)"
    )
    o, near = np.argsort(x[4]), np.argsort(gap)[:30]
    print(
        "  Scotland's depth cut off at 1 m, cm, 5, 25, 50, 75, 95 %: by nearness "
        + ", ".join(
            f"{100 * np.exp(x[4][o][np.searchsorted(np.cumsum(w8[o]) / w8.sum(), v)]):.0f}"
            for v in (0.05, 0.25, 0.5, 0.75, 0.95)
        )
        + "; the 30 nearest "
        + ", ".join(
            f"{v:.0f}"
            for v in 100
            * np.exp(np.quantile(x[4][near], (0.05, 0.25, 0.5, 0.75, 0.95)))
        )
    )
    rng = np.random.default_rng(4)
    for (name, e), c in zip(names + wider, cols, strict=True):
        ok = np.isfinite(c) & np.isfinite(a).all(0)

        def left(i, c=c, e=e, ok=ok):
            i = i[ok[i]]
            b = w8[i] / w8[i].sum()
            n = 1 / (np.bincount(i, b) ** 2).sum()
            dq, da = c[i] - c[i] @ b, a[:, i] - (a[:, i] @ b)[:, None]
            r2 = ((dq * b) @ da.T) ** 2 / (max(dq**2 @ b, 1e-12) * (da**2 @ b))
            r2 = (
                np.clip(1 - (1 - r2) * (n - 1) / max(n - 2, 1), 0, 1)
                * (dq**2 @ b)
                / (dq**2 @ b + (e / 1.645) ** 2)
            )
            return np.sqrt(1 - r2)

        real = left(np.arange(len(gap)))
        mean = lambda v: np.exp(np.log(np.maximum(v, 1e-3)).mean())  # noqa: E731
        many = [mean(left(rng.integers(len(gap), size=len(gap)))) for _ in range(500)]
        print(
            f"    {name}: "
            + ", ".join(f"{v:.2f}" for v in real)
            + f"; {mean(real):.2f} ({np.quantile(many, 0.05):.2f} to {np.quantile(many, 0.95):.2f})"
        )


if __name__ == "__main__":
    {"counts": counts, "depth": depth, "starts": starts, "real": real, "worth": worth}[
        sys.argv[1]
    ](*sys.argv[2:])
