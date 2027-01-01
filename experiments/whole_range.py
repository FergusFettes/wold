"""Whole Britains over every sourced number at once, on the mended structure, held against maps, pits, borings and dates (whole_range.yaml). Building squares only.

Paths as whole_sample.py; SAMPLE is what that makes. NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1, WOLD_RAW_PATH set. All by `uv run --with scikit-learn python experiments/whole_range.py ...`
grow PREPARED SAMPLE STORE CORES FIRST LAST        the first wave, draws FIRST to LAST, each saved as it comes; draws there already are left
line PREPARED SAMPLE STORE CORES                   R0 over eight leaks on the same ground and clock, for place at like amounts
near PREPARED SAMPLE STORE CORES FILE MANY         the second wave: draws picked by the stand-in on the filter half
tell PREPARED RIVALS OUT STORE-OF-BRITAIN COUNTRIES FOLDER TENTHS SAMPLE STORE POINTS        what each draw gives, and the marks; `check` in its place: the sample beside the saved whole arms"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import contextlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent))

import error_bars as eb  # noqa: E402
import reading  # noqa: E402
import slope_under as su  # noqa: E402

from wold.history import peat  # noqa: E402

INPUTS = {  # least, most, by ratio. Sources in whole_range.yaml
    "leak": (0.02, 5.13, True), "side": (0.09, 6.0, True), "side_under": (0.07, 6.0, True), "thin_days": (50.0, 800.0, True), "deep_days": (3000.0, 100_000.0, True),
    "moss_level": (0.504, 0.921, False), "moss_slope": (0.024, 0.063, False), "moss_rot": (0.06, 0.13, True), "other_rot": (0.32, 0.57, True), "other_warmth": (1.84, 2.35, False), "old_rot": (0.65e-4, 5.5e-4, True), "air_rot": (0.0108, 0.043, True),
    "density": (90.0, 128.0, False), "washed": (1.1, 5.5, False), "thirst_ground": (0.80, 1.20, False), "thirst_bog": (0.75, 1.15, False), "rain": (0.95, 1.15, False), "depth": (0.25, 0.50, False), "young": (1.05, 11.66, True),
    "past": (0.0, 1.5, False), "finer": (0.0, 1.0, False), "warm": (0.0, 1.0, False),
}  # fmt: skip
NAMES, LAST = tuple(INPUTS), ("side", "side_under", "thin_days", "deep_days", "washed", "thirst_ground", "thirst_bog", "rain", "depth", "young", "past", "finer")
CLOCK = {"steps": 10, "years": 10, "every": 200}
R0 = (0.1, 0.2, 0.4, 0.7, 1.2, 2.4, 4.8, 9.6)
MARKS = {"England": (1.4, 3.4), "Wales": (2.5, 4.5), "Scotland": (14.0, 28.0), "slope": (0.39, 0.87), "thinning": (0.10, 0.29), "place": (0.0, np.inf), "dates": (60.0, np.inf)}
SLACK = {"place": 1.9, "dates": 5.6}  # points that stand for half a width where a mark has one end


def values(u):
    """Draws of 0 to 1 as values. `warm`: the lower half keeps the limit of 14.5 degC, the upper has none."""
    out = {}
    for k, x in zip(NAMES, np.asarray(u).T, strict=True):
        lo, hi, ratio = INPUTS[k]
        out[k] = lo * (hi / lo) ** x if ratio else lo + (hi - lo) * x
    return out


def draws(n=4096):
    return qmc.Sobol(len(NAMES), seed=903).random(n)


def one(job):
    name, u, folder, rows, *more = job  # more: the seed, and a leak for each row
    seed, kept, dealt = more[0] if more else 0, not more, more[1] if len(more) > 1 else None
    g, (i, k) = eb.GROUND, rows
    told, n, full = [], len(i), lambda x: np.full(len(i), float(x))
    with contextlib.ExitStack() as held:
        if name.startswith("r0"):
            v = {a: full(b) for a, b in (eb.MIDDLE | {"steady": u}).items()}
            d = eb.grow(g, i, k, v, full(1000), seed, told=told, **CLOCK)
        else:
            w = values(u)
            moss = peat.PLANTS[0][0] * w["moss_level"]
            whole = moss + peat.PLANTS[1][0]
            for a, b in {
                "DENSITY": w["density"], "OXIC": w["air_rot"], "thicken": partial(peat.thicken, rot=w["old_rot"]), "BOG_ROOTS": tuple(x / whole for x in peat.BOG_ROOTS),
                "PLANTS": ((moss / whole, w["moss_rot"], peat.PLANTS[0][2]), (peat.PLANTS[1][0] / whole, w["other_rot"], w["other_warmth"])),
            }.items():  # fmt: skip
                held.enter_context(patch.object(peat, a, b))
            held.enter_context(reading.cores_law(w["moss_slope"]))
            v = {a: full(b) for a, b in (eb.MIDDLE | {a: w[a] for a in LAST} | {"growth": whole, "warm_limit": peat.BLANKET_WARMEST if w["warm"] < 0.5 else 99.0, "steady": w["leak"], "under": 1.0}).items()}
            if dealt is not None:
                v["steady"] = np.asarray(dealt, float)
            d = eb.grow(g, i, k, v, full(1000), seed, told=told, cap=w["depth"], empty="months", by_plant=True, **CLOCK)
    season = np.mean([reading.season(m.mean(0), tas)[0] for m, tas, _ in told[-5:]], 0)
    out = {"start": eb.begun(d, CLOCK["every"]).astype("f4"), "deep": d[-1].astype("f4"), "season": season.astype("f4")}
    if not name.startswith("r0"):  # what goes down through the foot of the peat, mm a day over the year
        way, deep = g["way"][i, k], out["deep"]
        shed = 1000 * w["side_under"] * w["depth"] * (g["tan"][i, k] / (2 * way) + np.pi**2 * w["depth"] / (16 * way**2))
        full_ = np.mean([np.clip(1 - m / np.maximum(deep, peat.LITTER_M)[:, None], 0, 1).mean((0, -1)) for m, *_ in told[-5:]], 0)
        out["down"] = (full_ * np.minimum(v["steady"] + shed, peat.passes(deep, w["thin_days"], w["deep_days"]))).astype("f4")
    if not kept:
        return out
    path = Path(folder) / f"{name}.npz"
    with open(path.with_suffix(".part"), "wb") as f:
        np.savez_compressed(f, u=u, **out)
    path.with_suffix(".part").rename(path)
    return n


def run(ground, sample, folder, cores, jobs):
    t, at = time.time(), np.load(sample)["at"].T
    Path(folder).mkdir(exist_ok=True)
    todo = [(name, u, folder, at) for name, u in jobs if not (Path(folder) / f"{name}.npz").exists()]
    with ProcessPoolExecutor(int(cores), initializer=eb.load, initargs=(ground,)) as pool:
        for j, f in enumerate(as_completed([pool.submit(one, v) for v in todo]), 1):
            f.result()
            if j % 50 == 0 or j == len(todo):
                print(f"{j} of {len(todo)} in {time.time() - t:.0f} s", flush=True)


def full(ground, folder, cores, *names):
    """Draws named, grown on all the ground with over 100 mm to spare, and on all near dated peats, seeds 0, 1 and 2, for `reading.py`'s like."""
    g = eb.load(ground)
    at = np.nonzero(g["there"] & ((g["pr"] - g["sun"]).sum(1) > 100)[:, None])
    bits = np.array_split(np.arange(len(at[0])), 90)
    with ProcessPoolExecutor(int(cores), initializer=eb.load, initargs=(ground,)) as pool:
        for name in names:
            for seed in (0, 1, 2):
                path = Path(folder) / f"full-{name}-{seed}.npz"
                if path.exists():
                    continue
                u = np.load(Path(folder) / f"{name}.npz")["u"]
                got = {k: np.zeros(g["there"].shape, "f4") for k in ("start", "deep", "season")}
                for b, z in zip(bits, pool.map(one, [(f"tmp-{name}-{seed}-{j}", u, folder, (at[0][b], at[1][b]), seed) for j, b in enumerate(bits)]), strict=True):
                    for k in got:
                        got[k][at[0][b], at[1][b]] = z[k]
                np.savez_compressed(path, **got)
                print(path.name, flush=True)


class Told:
    """What a grown Britain gives, on the whole (0) and on each half of the blocks (1 the filter's, 2 the test's)."""

    def __init__(self, rivals, out, store, countries, tenths, ground, sample, points, line=None):
        import whole_sample as ws

        self.ld, self.s, self.g, self.n, _, _, t = ws.setting(ground, rivals, out, store, countries, tenths)
        s, g, z = self.s, self.g, np.load(sample)
        self.z = {k: z[k] for k in z.files}
        r, (sq, k) = self.z["square"], self.z["at"].T
        self.sq, self.k, self.nat, self.r = sq, k, self.z["national"], r
        self.cut = np.where(s.scots[r], 0.5, 0.4)
        nation = np.select([s.england, s.wales], [0, 1], 2)
        spare, steep = (g["pr"] - g["sun"])[self.n].sum(1), self.z["steep"]
        half = self.z["half"]
        self.halves = [np.ones(len(half), bool), half == 0, half == 1]
        self.groups = {name: (lambda c: lambda q: q & s.known & (nation == c))(c) for c, name in enumerate(("England", "Wales", "Scotland"))}
        wet = s.known & s.scots & np.isfinite(t) & (spare >= ws.WET)
        self.wet = [wet & (steep == 1), wet & (steep == 3)]
        self.mapped = [{**{k: 100 * s.deep[f(h)].mean() for k, f in self.groups.items()}, "slope": s.deep[self.wet[1] & h].mean() / s.deep[self.wet[0] & h].mean()} for h in self.halves]
        at = {tuple(v): half[j] for j, v in enumerate(s.g.at)}
        block = {}
        for j, v in enumerate(s.g.at):
            block[v[0] // 50, v[1] // 50] = half[j]
        where = lambda q: np.array([at.get(tuple(g["at"][a]), block.get((g["at"][a][0] // 50, g["at"][a][1] // 50), 0)) for a in q])  # noqa: E731
        self.thin_half, self.date_half = where(sq[self.z["thin"]]), where([g["near"][j][g["near"][j] >= 0][0] if (g["near"][j] >= 0).any() else 0 for j in range(len(g["near"]))])
        self.deg = np.degrees(np.arctan(g["slope"][sq, k]))
        self.spare = (g["pr"] - g["sun"])[sq].sum(1)
        self.real, self.redraws = su.points(points)
        self.truth = s.deep[r]
        self.line = line and sorted([self.placed(np.load(p)["deep"]) for p in line], key=lambda v: v[0][0])

    def placed(self, deep):
        """All deep bog, %, and how far it lies on the map's own by ground, twice the shared over the sum of both, on each half. A fifth tells of its square without lean, which a ranking of squares would not."""
        x, out = (deep[self.nat] >= self.cut) * 1.0, []
        for h in self.halves:
            q = np.flatnonzero((h & self.s.known)[self.r])
            b, shared = (self.z["share"][q] * x[q] * v for v in (1, self.truth[q]))
            out.append((100 * b.sum() / (h & self.s.known).sum(), 200 * shared.sum() / (b.sum() + self.s.deep[h & self.s.known].sum())))
        return out

    def __call__(self, z):
        deep, start, season, share = z["deep"], z["start"], z.get("season"), self.z["share"]
        x, out = (deep[self.nat] >= self.cut) * share, []
        put = self.placed(deep)
        age, near = self.g["near_age"], self.z["place"]
        hit = np.zeros(len(age), bool)
        np.logical_or.at(hit, near, start[self.z["dated"]] > age[near])
        has = (self.g["near"] >= 0).any(1)
        thin = self.z["thin"]
        for j, h in enumerate(self.halves):
            v = {name: 100 * x[f(h)[self.r]].sum() / f(h).sum() for name, f in self.groups.items()}
            a, b = (x[(w & h)[self.r]].sum() / (w & h).sum() for w in self.wet)
            v["slope"] = b / a if a > 1e-3 else np.nan
            p = thin[(deep[thin] >= peat.BOG_M) & (np.ones(len(thin), bool) if j == 0 else self.thin_half == j - 1)]
            e = su.shape(deep[p], self.deg[p]) if len(p) > 20 else np.full(3, np.nan)
            v |= {"thinning": np.exp(e[2]), "thin_off": su.off(e, self.real), "thin_nearer": (su.off(self.redraws, e) < su.off(self.redraws, 0)).mean()}
            v["place"] = put[j][1] - np.interp(put[j][0], *zip(*[w[j] for w in self.line], strict=True)) if self.line else np.nan
            v["dates"] = 100 * hit[has & (np.ones(len(has), bool) if j == 0 else self.date_half == j - 1)].mean()
            out.append(v)
        q, bog, w = self.nat, deep[self.nat] >= peat.BOG_M, share
        hill = (self.spare[q] >= 700) & (self.deg[q] >= 7) & (self.deg[q] < 13)
        mid = lambda a, c: reading.middle(a[c], w[c]) if c.sum() > 9 else np.nan  # noqa: E731
        out[0] |= {"Britain": put[0][0], "store": (w * deep[q]).sum() / self.s.known.sum(), "start": mid(start[q], bog), "start_hill": mid(start[q], bog & (self.deg[q] >= 7)), "depth_wet": np.average(deep[q][self.spare[q] >= 700], weights=w[self.spare[q] >= 700])}
        if season is not None:
            out[0] |= {"water_10": 100 * mid(season[q], bog & hill)}
        return out


def check(*paths):
    """The sample beside the whole, on the saved arms: place's lead, slope and thinning."""
    ground, rivals, out, store, countries, folder, tenths, sample, _, points = paths
    import leak_mix as lm

    t = Told(rivals, out, store, countries, tenths, ground, sample, points)
    s, g, n = t.s, t.g, t.n
    names = [p.stem[8:] for p in sorted(Path(folder).glob("reading-*.npz"))]
    arm = {k: dict(np.load(Path(folder) / f"reading-{k}.npz")) for k in names}
    cut = np.where(s.scots, 0.5, 0.4)[:, None]
    share = {k: (z["deep"][n] >= cut).mean(1) * s.free for k, z in arm.items()}
    r0 = ("R0-0.4", "R0-0.7", "R0-1.2")
    lm.S.update(on=s.known, deep=s.deep, half=(s.deep >= 0.5).astype(float), ties=1e-6 * np.argsort(np.argsort(s.spare)) / len(s.m), right=t.ld.right, r0=[share[k] for k in r0], where={})
    whole = lm.places(([np.arange(len(s.m))], [share[k] for k in names]))[0]
    at = tuple(t.z["at"].T)
    t.line = sorted([t.placed(arm[k]["deep"][at]) for k in r0], key=lambda v: v[0][0])
    P, Y, deg = (g["pr"] - g["sun"]).sum(1), g["tas"].mean(1), np.degrees(np.arctan(g["slope"]))
    ok = (g["sampled"] & (P > 900) & (P < 1700) & (Y > 7) & (Y < 9))[:, None] & g["there"]
    miss = []
    for j, k in enumerate(names):
        few = t({a: arm[k][a][at] for a in ("deep", "start")})[0]
        a, b = (share[k][w].mean() for w in t.wet)
        q = ok & (arm[k]["deep"] >= peat.BOG_M)
        e = np.exp(su.shape(arm[k]["deep"][q], deg[q]))[2]
        miss.append([few["place"] - whole[j][4], np.log(few["slope"] / (b / a)), np.log(few["thinning"] / e)])
        print(f"  {k}: place {few['place']:+.1f} by the sample, {whole[j][4]:+.1f} by the whole; slope {few['slope']:.2f}, {b / a:.2f}; thinning {few['thinning']:.2f}, {e:.2f}")
    print("root mean square: place, points; slope and thinning, by ratio", np.sqrt(np.nanmean(np.array(miss) ** 2, 0)).round(2).tolist())


def whole(t, folder, grown):
    """A reader of the marks on all the ground. R0's line: its saved whole arms at 0.4, 0.7 and 1.2, and the sample's beyond them."""
    s, g, n, on = t.s, t.g, t.n, t.s.known
    cut, every = np.where(s.scots, 0.5, 0.4)[:, None], np.ones(len(on), bool)
    P, Y, deg = (g["pr"] - g["sun"]).sum(1), g["tas"].mean(1), np.degrees(np.arctan(g["slope"]))
    ok = (g["sampled"] & (P > 900) & (P < 1700) & (Y > 7) & (Y < 9))[:, None] & g["there"]
    near, has = g["near"], (g["near"] >= 0).any(1)

    def found(deep):
        b = (deep[n] >= cut).mean(1) * s.free
        return 100 * b[on].mean(), 200 * (b * s.deep)[on].sum() / (b[on].sum() + s.deep[on].sum()), b

    line = [found(np.load(Path(folder) / f"reading-R0-{x}.npz")["deep"])[:2] for x in (0.4, 0.7, 1.2)]
    few = [t.placed(np.load(p)["deep"])[0] for p in Path(grown).glob("r0-*.npz")] if t.line is None else [v[0] for v in t.line]
    line = sorted([*line, *[v for v in few if not min(a for a, _ in line) - 0.5 < v[0] < max(a for a, _ in line) + 0.5]])

    def read(z):
        a, f, b = found(z["deep"])
        q = ok & (z["deep"] >= peat.BOG_M)
        v = {k: 100 * b[h(every)].mean() for k, h in t.groups.items()} | {"slope": b[t.wet[1]].mean() / b[t.wet[0]].mean(), "thinning": np.exp(su.shape(z["deep"][q], deg[q]))[2], "place": f - np.interp(a, *zip(*line, strict=True))}
        return v | {"dates": 100 * (np.where(near[..., None] >= 0, z["start"][np.maximum(near, 0)], 0) > g["near_age"][:, None, None]).any((1, 2))[has].mean()}

    return read


def scored(ground, rivals, out, store, countries, folder, tenths, sample, grown, points):
    """The draws grown on all the ground, by the marks, one by one and together."""
    import whole_joint as wj
    import whole_stand as ws

    t = Told(rivals, out, store, countries, tenths, ground, sample, points)
    read, made = whole(t, folder, grown), wj.simulated()
    for p in sorted(Path(grown).glob("full-*.npz")):
        v = read(np.load(p))
        off = {k: float(ws.miss(k, ws.scaled(k, v[k]), 0, t.mapped)) for k in MARKS}
        x = float(wj.score(v))
        print(f"  {p.stem[5:]}: gap {max(off.values()):.2f}, joint {x:.1f} (chance {wj.chance(x, made):.3f}); " + ", ".join(f"{k} {v[k]:.2f}" + (f" (out by {off[k]:.2f})" if off[k] else "") for k in MARKS))


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    if what == "grow":
        u = draws()
        run(*a[:4], [(f"a{j:04d}", u[j]) for j in range(int(a[4]), int(a[5]))])
    elif what == "line":
        run(*a[:4], [(f"r0-{x}", x) for x in R0])
    elif what == "near":
        run(*a[:4], [(f"b{j:04d}", u) for j, u in enumerate(np.load(a[4])["u"][: int(a[5])])])
    elif what == "closer-grow":
        run(*a[:4], [(f"c{j:04d}", u) for j, u in enumerate(np.load(a[4])["u"])])
    elif what == "full":
        full(*a)
    elif what == "scored":
        scored(*a)
    elif what == "check":
        check(*a)
    else:
        import whole_stand

        whole_stand.main(what, *a)
