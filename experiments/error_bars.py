"""How wide are wold's answers on bog, which input makes them so, and where would one measured leak tell most? (error_bars.yaml). Building squares only.

IN = out/peat-nation-a1ade48-coast/in-sea-open.npz, STORE = out/gb-a1ade48-coast/natural. NUMBA_NUM_THREADS=1.
uv run python experiments/error_bars.py prepare IN STORE OUT.npz                   the ground and air of every fifth of the 7,971 squares and of the squares round dated peats
uv run python experiments/error_bars.py same PREPARED.npz                          this loop beside peat.bogs, digit for digit
uv run python experiments/error_bars.py steps PREPARED.npz                         how much a coarser clock would change
uv run python experiments/error_bars.py grow PREPARED.npz OUT.npz ROWS SEED CORES  the design: each row a fifth by lot, its own draw of every input and its own leak
uv run python experiments/error_bars.py whole PREPARED.npz OUT.npz MEMBERS CORES   whole draws, one for all of Britain, to test the stand-in on
uv run python experiments/error_bars.py arm PREPARED.npz OUT.npz NAME CORES        second round: every fifth at the middle values, NAME in ARMS
FLOORS=two in front of any: the second round's inputs"""

import json
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent))

from wold.engine import Engine, Places  # noqa: E402
from wold.engine.params import CANOPY  # noqa: E402
from wold.history import climate, nation, peat  # noqa: E402

# name: least, most, by ratio or not. Sources in error_bars.yaml
INPUTS = {
    "side": (0.09, 6.0, True), "young": (1.05, 11.66, True), "thirst_ground": (0.80, 1.20, False), "thirst_bog": (0.75, 1.15, False), "rain": (0.95, 1.15, False), "depth": (0.25, 0.50, False),
    "growth": (0.7, 1.4, True), "litter": (0.09, 0.37, True), "washed": (1.1, 5.5, False), "past": (0.0, 1.5, False), "finer": (0.0, 1.0, False), "warm_limit": (13.5, 18.5, False), "thin": (0.03, 1.0, True),
}
TWO = os.environ.get("FLOORS") == "two"  # the second round: peat and mineral ground in a row (peat.SEAL), in place of a shut floor under 0.1 m
if TWO:
    del INPUTS["thin"]
    INPUTS |= {"thin_days": (40.0, 1000.0, True), "deep_days": (3000.0, 100_000.0, True), "bare": (1.1, 1000.0, True)}
NAMES = tuple(INPUTS)
LEAK = (0.01, 30.0)  # mm a day, wide enough that both ends are flat
HILL_M, THIN_M = 200.0, 0.05
UNDER = {1.0: (1, True), 2.0: (1, False), 3.0: (0, True)}  # the soil under peat drains downhill; the peat's own tightness holds


def spread(u, names=NAMES):
    """Even draws of 0 to 1, (rows, inputs), as values."""
    out = {}
    for k, v in zip(names, np.asarray(u).T, strict=True):
        lo, hi, ratio = INPUTS[k]
        out[k] = lo * (hi / lo) ** v if ratio else lo + (hi - lo) * v
    return out


def spread_leak(u):
    return LEAK[0] * (LEAK[1] / LEAK[0]) ** np.asarray(u)


def prepare(path, store, out):
    import csv

    import pan_nation
    import peat_dates
    import peat_sample
    from leak_map import kinds

    from wold.history.guard import BRITAIN
    from wold.store import fetch

    q, f, root = np.load(peat_sample.PICKED), fetch(BRITAIN, "open", store).fields, Path(__file__).parents[1]
    with np.load(path) as z:
        z = {k: z[k] for k in ("at", "p_texture", "k_tas", "k_pr", "k_pet", "k_sun", "change")}
    r = peat_dates.records()
    with open(root / "checks/data/peat_bases_split.csv") as g:
        deal = [v for v in csv.DictReader(g) if v["part"] == "build"]
    near = peat_dates.around(z["at"], r["x"], r["y"])
    base = peat_dates.around(z["at"], *(np.array([float(v[k]) for v in deal]) for k in ("x", "y")))
    s = np.unique(np.r_[q["square"], near[near >= 0], base[base >= 0]])
    at = z["at"][s]
    way, tan, slope, there = pan_nation.parts(store, at)
    codes = {k: np.nan_to_num(f[k][at[:, 0], at[:, 1]]).astype(int) for k in ("rock_unit", "drift_unit")}
    sun, warmth = z["k_sun"][s], z["k_pet"][s]
    lost = (sun == warmth).all(1)
    x, y = at[:, 1] * 1000.0 + 500, (1229 - at[:, 0]) * 1000.0 + 500
    fine = climate.fine_dates(np.moveaxis(z["change"], 1, 0))
    change = np.stack([np.stack([[climate._spread(a, x, y, (0.0, 0.0)) for a in v] for v in c]) for c in (z["change"], np.moveaxis(fine, 0, 1))])  # (usual or finer, 3, dates, 12, squares)
    with open(root / "checks/data/peat_bases_split.csv") as g:
        pass
    ages = {}
    for v in csv.DictReader(open(peat_dates.file("peat-dates/gallego-sala2016-build.csv"))):
        ages.setdefault((v["lon"], v["lat"]), []).append(float(v["age_cal_bp"]))
    np.savez_compressed(
        out, square=s, at=at, sampled=np.isin(s, q["square"]), way=way, tan=tan, slope=slope, there=there, texture=z["p_texture"][s, 0], elevation=np.nan_to_num(f["elevation"][at[:, 0], at[:, 1]]).astype(float),
        kind=kinds(codes["rock_unit"], codes["drift_unit"]), **codes, tas=z["k_tas"][s], pr=z["k_pr"][s], sun=sun, warmth=warmth, change=change.astype("f4"),
        free=np.nan_to_num(f["site_fraction[class]"][at[:, 0], at[:, 1]])[:, 3:].sum(1),
        near=np.where(near >= 0, np.searchsorted(s, near), -1), near_age=peat_dates.calendar(r["oldest_uncal"]), near_place=r["place"],
        base=np.where(base >= 0, np.searchsorted(s, base), -1), base_age=np.array([np.median(ages[v["lon"], v["lat"]]) for v in deal]), base_place=np.array([v["place"] for v in deal]))
    print(f"{len(s):,} squares, {np.isin(s, q['square']).sum():,} of the sample; {there.sum():,} fifths; {lost.sum()} without the grids of sun; {len(near)} dated peats, {len(base)} bases")


def grow(g, i, k, v, leak, seed=0, steps=20, years=20, every=100, told=None, cap=0.0, empty="", by_plant=False):
    """Peat, m, (centuries, rows): the k-th fifths of squares i under inputs v, a value a row, and leaks, mm a day. `peat.bogs` with a layer in all soil; what differs by row is given by row.
    `told`: a list, which is given each century's water, m down (years, rows, 12), its air, and its books, mm a year (rows; rain, caught, evaporated, left by any way).
    `cap`: m; no month's water is read deeper than this or the peat, whichever is deeper (reading.yaml). 0 reads it as it is. `empty`: old peat, on mineral ground too, rots as in air for the share of time in which the
    layer is empty: `months`, every month whose mean is under that depth, whole; `time`, the part of the month that such a mean tells of, from how deep the table stands. `by_plant`: litter as in peat.bogs."""
    n = len(i)
    one, texture = np.ones((n, 1)), g["texture"][i][:, None]
    p = Places([""] * n, ["lower_slope"], one, peat.SOIL_M * one, 100 * one, 0.5 * one, texture, bog=np.zeros(n, bool), plain_m=np.zeros(n), to_channel=g["way"][i, k] * v.get("nearer", 1.0), slope=g["tan"][i, k][:, None],
               perch=v["depth"][:, None], perch_leak=leak[:, None])
    two, given = "bare" in v or "steady" in v, v.get("given", np.zeros(n))
    sealed = lambda h: {"peat_m": 0 * h[..., None], "peat_pass": np.broadcast_to(v["steady"], h.shape)[..., None]} if "steady" in v else {"peat_m": h[..., None], "peat_pass": peat.passes(h, v["thin_days"], v["deep_days"], v["bare"])[..., None]}  # noqa: E731
    hill = 1e6 * v["depth"] * (g["tan"][i, k] / (2 * p.to_channel) + np.pi**2 * v["depth"] / (4 * (2 * p.to_channel) ** 2)) if "under" in v else None

    def below(h, age):
        """Under bog of slope_under.yaml: the steady leak, with what the soil under it sheds downhill when full (`downhill`), and no more than the peat gives (`held`)."""
        if "under" not in v:
            return sealed(h)
        takes = v["steady"] + UNDER[v["under"][0]][0] * side(age)[:, 0] * v.get("side_under", v["side"]) / v["side"] * hill / 1000
        takes = np.minimum(takes, peat.passes(h, v.get("thin_days", peat.SEAL[0]), v.get("deep_days", peat.SEAL[1]))) if UNDER[v["under"][0]][1] else np.broadcast_to(takes, h.shape)
        return {"peat_m": 0 * h[..., None], "peat_pass": np.where(h >= peat.BOG_M, takes, v["steady"])[..., None]}

    if two:
        p = replace(p, **sealed(given))
    high = 1 + (v["rain"] - 1) * np.clip(g["elevation"][i] / HILL_M, 0, 1)
    now = {"tas": g["tas"][i].astype(float), "pr": g["pr"][i] * high[:, None], "pet": g["sun"][i].astype(float)}
    a, w = v["past"], v["finer"]
    c = g["change"][0][..., i] * (1 - w) + g["change"][1][..., i] * w  # (3, dates, 12, rows)
    c = np.stack([c[0] * a, np.exp(np.log(c[1]) * a), np.exp(np.log(c[2]) * a)])

    def air(age):
        warm, wet, dry = (climate._between(b, age).T for b in c)
        return now["tas"] + warm, now["pr"] * wet, now["pet"] * dry

    def side(age):
        old = 1 + (v["young"] - 1) * np.exp(-max(peat.START - max(age, 0), 0.0) / peat.CLOG_ASYMP_YR)
        return (v["side"] * old / (1 + (v["young"] - 1) * np.exp(-peat.START / peat.CLOG_ASYMP_YR)))[:, None]

    e = Engine(replace(p, slab_k=side(peat.START)), ["detailed"], ["simple"], ["off"], cover="grass", **nation.month(steps))
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    was, rng, out = given[None].copy(), np.random.default_rng(seed), []
    if given.any():
        e.reshape(bog=(was >= peat.BOG_M)[..., None], **peat.ground(was, peat.SOIL_M, texture))
    made, k0 = peat.made, peat.LITTER_K
    peat.made, peat.LITTER_K = (lambda t: made(t) * v["growth"]), v["litter"]
    try:
        for age in range(peat.START, 0, -every):
            tas, pr, pet = air(age)
            pet = pet * np.where(was[0] >= peat.BOG_M, v["thirst_bog"], v["thirst_ground"])[:, None]
            m = {"tas": tas, "pr": pr, "pet": pet}
            books, air_share, months = e.books[0].copy(), None, []
            deepest = np.maximum(cap, was[0])[:, None]
            part_empty = np.zeros(n)
            for _ in range(years):
                months.append(e.year(peat.weather(m, 1, rng))["water_depth"][:, :, 0])
                if empty == "time":
                    table = (100 - e.state["table"] / (1000 * e._yield)).reshape(n, 1)
                    part_empty += np.clip((months[-1][0] - deepest) / np.maximum(table - deepest, 1e-3), 0, 1).mean(-1) / years
            months = np.stack(months)
            water = (np.minimum(months, deepest) if cap else months).mean(-1)
            if empty:
                air_share = (part_empty if empty == "time" else (months[:, 0] > deepest).mean((0, -1)))[None]
            if told is not None:
                told.append((months[:, 0], tas, (e.books[0] - books)[:, :4] / years))
            was = np.maximum(peat.thicken(was, water, tas.mean(-1), every, gathers=tas.max(-1) <= v["warm_limit"], exposed=air_share, months=tas if by_plant else None) - v["washed"] / 1000 / peat.DENSITY * every, 0)
            floor = below(was, age - every) if two else {"perch_leak": (leak * (1 - (1 - v["thin"]) * np.minimum(was[0] / THIN_M, 1)))[:, None]}
            e.places = replace(e.places, slab_k=side(age - every), **floor)
            e.reshape(bog=(was >= peat.BOG_M)[..., None], **peat.ground(was, peat.SOIL_M, texture))
            out.append(was[0])
    finally:
        peat.made, peat.LITTER_K = made, k0
    lost = float(np.abs(e.residual()).max())
    if lost > 1e-6 or not np.isfinite(out[-1]).all():
        raise ValueError(f"the books are out by {lost} mm")
    return np.stack(out)


def begun(series, every=100):
    """Years before 1950 of the first century with a bog that has not wholly gone since; 0 where there is none today (bog_mark.start)."""
    j = np.arange(len(series))[:, None]
    first = ((series >= peat.BOG_M) & (j > np.where(series < 0.01, j, -1).max(0))).argmax(0)
    return np.where(series[-1] >= peat.BOG_M, peat.START - every / 2 - every * first, 0.0)


GROUND = None


def load(path):
    global GROUND
    with np.load(path) as z:
        GROUND = {k: z[k] for k in z.files}
    return GROUND


def part(job):
    i, k, v, leak, seed, kw = job
    d = grow(GROUND, i, k, v, leak, seed, **kw)
    return begun(d, kw.get("every", 100)), d[-1]


def spread_out(path, i, k, v, leak, seeds, cores, bit=400, **kw):
    """Start and depth today of many rows. `seeds`: one a row; rows of one seed are worked together."""
    start, deep, jobs = np.zeros(len(i), "f4"), np.zeros(len(i), "f4"), []
    for s in np.unique(seeds):
        on = np.flatnonzero(seeds == s)
        jobs += [(b, int(s)) for b in np.array_split(on, max(1, len(on) // bit))]
    with ProcessPoolExecutor(int(cores), initializer=load, initargs=(path,)) as pool:
        for (b, _), (t, d) in zip(jobs, pool.map(part, [(i[b], k[b], {n: a[b] for n, a in v.items()}, leak[b], s, kw) for b, s in jobs]), strict=True):
            start[b], deep[b] = t, d
    return start, deep


def lot(g, n, rng):
    """Fifths by lot from the 7,971 squares: half evenly, half from those with over 300 mm of rain to spare."""
    ok = g["there"] & g["sampled"][:, None]
    wet = (g["pr"] - g["sun"]).sum(1) > 300
    every, some = np.argwhere(ok), np.argwhere(ok & wet[:, None])
    return np.concatenate([a[rng.integers(len(a), size=m)] for a, m in ((every, n // 2), (some, n - n // 2))]).T


def design(path, out, rows, seed, cores):
    t, g, n = time.time(), load(path), int(rows)
    i, k = lot(g, n, np.random.default_rng([int(seed), 7]))
    u = qmc.Sobol(len(NAMES) + 1, seed=int(seed)).random(n)
    v, leak = spread(u[:, :-1]), spread_leak(u[:, -1])
    start, deep = spread_out(path, i, k, v, leak, np.arange(n) % 40 + 1000 * int(seed), cores, steps=10, years=10)
    np.savez_compressed(out, i=i, k=k, u=u.astype("f4"), start=start, deep=deep)
    print(f"{n:,} rows in {time.time() - t:.0f} s; bog today on {np.mean(start > 0):.1%}")


MEASURED_TILL = (0.01, 0.30)  # mm a day, flows through thick clay till
LAW = ("between", "with_slope")  # the leak's own inputs, beside one for each kind of ground


def ranges(which=0):
    """Middle and deviation of the log leak of each kind in leak_map.KINDS: all its sources (0) or flows alone (1), the least and most as the 5 and 95 % ends."""
    from leak_map import KINDS

    of = {k: v[which] for k, v in KINDS.items()}
    if which and "clayey till" in of:
        of["clayey till"] = MEASURED_TILL
    lo, hi = np.log(np.array(list(of.values()))).T
    return (lo + hi) / 2, (hi - lo) / 2 / 1.645


def law(z, between, with_slope, kind, tan, which=0):
    """Log of the middle leak at fifths of a kind and slope. `z`: how far each kind's middle is off, in deviations."""
    m, s = ranges(which)
    return (m + s * z)[kind] + with_slope * np.maximum(tan, 0)


def members(n, seed):
    """Whole draws: values of INPUTS and of the leak's law, one a member."""
    from scipy.special import ndtri

    u = qmc.Sobol(len(NAMES) + 11, seed=seed).random(n)
    m = len(NAMES)
    return u, spread(u[:, :m]), ndtri(np.clip(u[:, m : m + 9], 1e-4, 1 - 1e-4)), 0.7 + 0.9 * u[:, m + 9], 3 + 2 * u[:, m + 10]


def whole(path, out, many, cores):
    t, g, n, each = time.time(), load(path), int(many), 1500
    u, v, z, between, steep = members(n, 77)
    rng, ok = np.random.default_rng(78), np.argwhere(g["there"] & g["sampled"][:, None])
    i, k = (a.reshape(n, each) for a in ok[rng.integers(len(ok), size=n * each)].T)
    leak = np.stack([np.exp(law(z[j], between[j], steep[j], g["kind"][i[j]], g["slope"][i[j], k[j]], int(TWO)) + between[j] * rng.normal(size=each)) for j in range(n)])
    start, deep = spread_out(path, i.ravel(), k.ravel(), {a: np.repeat(b, each) for a, b in v.items()}, np.clip(leak, *LEAK).ravel(), np.repeat(np.arange(n) + 5000, each), cores, steps=10, years=10)
    start, deep = start.reshape(n, each), deep.reshape(n, each)
    np.savez_compressed(out, u=u, i=i, k=k, leak=leak, start=start, deep=deep)
    share = (start > 0).mean(1)
    print(f"{n} whole draws in {time.time() - t:.0f} s; bog on {np.percentile(100 * share, [5, 50, 95]).round(1)} % of fifths")


MIDDLE = dict(side=0.81, young=peat.CLOG_RATIO, thirst_ground=1.0, thirst_bog=1.0, rain=1.0, depth=0.35, growth=1.0, litter=peat.LITTER_K, washed=peat.WASHED, past=1.0, finer=0.0, warm_limit=peat.BLANKET_WARMEST)
SEALED = dict(zip(("thin_days", "deep_days", "bare"), peat.SEAL, strict=True))
ARMS = {"middle": SEALED, "middle, seed 1": SEALED, "middle, seed 2": SEALED, "spread": SEALED, "bare 1.1": SEALED | {"bare": 1.1}, "bare 1000": SEALED | {"bare": 1000.0}, **{f"bare {x}": SEALED | {"bare": x} for x in (0.3, 2.0, 4.0, 10.0)}, "bare 1.1, seed 1": SEALED | {"bare": 1.1}, "bare 1.1, seed 2": SEALED | {"bare": 1.1},
        **{f"steady {x}": {"steady": x} for x in (0.4, 0.7, 1.1)}, **{f"alike {x}": SEALED | {"bare": 1.1, "leak": x} for x in (0.3, 1.0, 1000.0)}, **{f"steady alike {x}": {"steady": x, "leak": 1000.0} for x in (0.4, 0.7)},
        "bare 1.1, mapped": SEALED | {"bare": 1.1}, "steady 0.7, mapped": {"steady": 0.7}, "bare 1.1, start": SEALED | {"bare": 1.1, "given": 0.3}, "steady 0.7, start": {"steady": 0.7, "given": 0.3},
        "warm": SEALED | {"warm_limit": 99.0}, "shut": {"thin": 1.0}}


def leak_of(g, name):
    """Middle leak of every fifth, mm a day."""
    i, k = np.indices(g["there"].shape)
    out = law(np.zeros(9), 0.0, 4.0, g["kind"][i], g["slope"], 1)
    return np.exp(out + 1.1 * np.random.default_rng(31).normal(size=out.shape) if name == "spread" else out).astype("f4")


def peat_sample_picked():
    import peat_sample

    return peat_sample.PICKED


def arm(path, out, name, cores, ways=None):
    """Every fifth at the middle of every input. `spread`: each soil its own place in the spread of leaks. Arms beside the judged one: a coarser clock, and only squares with 100 mm or more to spare."""
    t, g = time.time(), load(path)
    ok = g["there"] if name == "middle" else g["there"] & ((g["pr"] - g["sun"]).sum(1) > 100)[:, None]
    i, k = np.nonzero(ok)
    leak, v = leak_of(g, name)[i, k].astype(float), {a: np.full(len(i), float(b)) for a, b in (MIDDLE | ARMS[name]).items()}
    leak = v.pop("leak", leak)
    if "mapped" in name:  # every way shortened, or lengthened, as the map's streams stand to the hollows of its square
        w = np.load(ways)
        nearer = np.ones(len(g["square"]))
        nearer[np.searchsorted(g["square"], np.load(peat_sample_picked())["square"])] = w["mapped"] / w["hollow"]
        v["nearer"] = nearer[i]
    clock, seed = {} if name.startswith("middle") else {"steps": 10, "years": 10}, int(name[-1]) if "seed" in name else 0
    start, deep = spread_out(path, i, k, v, leak, np.full(len(i), seed), cores, **clock)
    got = np.zeros((2, *ok.shape), "f4")
    got[:, i, k] = start, deep
    np.savez_compressed(out, start=got[0], deep=got[1], square=g["square"], at=g["at"], sampled=g["sampled"], leak=leak_of(g, name), settings=json.dumps({"arm": name, "seed": seed, "streams": "mapped" if "mapped" in name else "part_to_hollow", "clock": clock or "20 steps, 20 years"} | MIDDLE | ARMS[name]))
    print(f"{name}: {len(i):,} fifths in {time.time() - t:.0f} s; bog on {np.mean(got[0][g['sampled']][g['there'][g['sampled']]] > 0):.1%}", flush=True)


def same(path):
    g, n = load(path), 60
    rng = np.random.default_rng(3)
    i, k = lot(g, n, rng)
    v = {a: np.full(n, b) for a, b in dict(side=0.81, young=peat.CLOG_RATIO, thirst_ground=1.0, thirst_bog=1.0, rain=1.0, depth=0.35, growth=1.0, litter=peat.LITTER_K, washed=3.0, past=1.0, finer=0.0, warm_limit=14.5, thin=1.0).items()}
    leak = np.geomspace(0.05, 2, n)
    mine = grow(g, i, k, v, leak, 0)
    one = np.ones((n, 1))
    p = Places([""] * n, ["lower_slope"], one, peat.SOIL_M * one, 100 * one, 0.5 * one, g["texture"][i][:, None], bog=np.zeros(n, bool), plain_m=np.zeros(n), to_channel=g["way"][i, k], slope=g["tan"][i, k][:, None], perch=0.35 * one, perch_leak=leak[:, None])
    warm, wet, dry = g["change"][0][..., i]
    at = lambda age: {"tas": g["tas"][i].astype(float) + climate._between(warm, age).T, "pr": g["pr"][i].astype(float) * climate._between(wet, age).T, "pet": (g["sun"][i].astype(float) * climate._between(dry, age).T)[None]}  # noqa: E731
    theirs, _ = peat.bogs(p, at, 1, seed=0, washes=3.0, warmest=14.5, side_k=0.81, clogs=peat.CLOG_ASYMP_YR, clog_ratio=peat.CLOG_RATIO, **nation.month(20))
    print(f"{n} fifths, bog on {np.mean(mine[-1] >= 0.1):.0%}; the two loops part by at most {np.abs(mine - theirs[:, 0]).max():.1e} m")


def steps(path):
    g, n = load(path), 1200
    i, k = lot(g, n, np.random.default_rng(5))
    u = qmc.Sobol(len(NAMES) + 1, seed=9).random(n)
    v, leak, got = spread(u[:, :-1]), spread_leak(u[:, -1]), {}
    for name, seed, kw in (("20 steps, 20 years", 0, {}), ("another seed", 1, {}), ("10 steps", 0, {"steps": 10}), ("10 steps, 10 years", 0, {"steps": 10, "years": 10}), ("6 steps, 10 years", 0, {"steps": 6, "years": 10}), ("80 steps", 0, {"steps": 80})):
        t = time.time()
        got[name] = spread_out(path, i, k, v, leak, np.full(n, seed), 7, bit=100, **kw)
        s, d = got[name]
        a, b = got["20 steps, 20 years"]
        both = (s > 0) & (a > 0)
        print(f"{name:20s} bog {np.mean(s > 0):6.1%}, other than the first on {np.mean((s > 0) != (a > 0)):.1%}, start off by {np.median(np.abs(s - a)[both]):.0f} years in the middle, {np.mean(np.abs(s - a)[both]):.0f} mean, depth {np.median(d[both] / b[both]):.2f}; {1000 * 7 * (time.time() - t) / n:.0f} ms of a core a row", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "same": same, "steps": steps, "grow": design, "whole": whole, "arm": arm}[sys.argv[1]](*sys.argv[2:])
