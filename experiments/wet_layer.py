"""Water on a tight layer under ground that wold's maps call tight: a candidate against a line through rain (wet_layer.yaml). Building wells and gauges only.

WOLD_RAW_PATH set, NUMBA_NUM_THREADS=1. The wells' file is in copyright: nothing printed is a single place's value. PATHS = WELLS STORE UNITS LINES, as wet_days.py
uv run python experiments/wet_layer.py depths UNITS LANDIS_FOLDER            how deep the layer lies in the building pits, by kind of ground
uv run python experiments/wet_layer.py rehearse PATHS                        the scorer on made-up wells: could a true candidate pass?
uv run python experiments/wet_layer.py score PATHS
uv run python experiments/wet_layer.py parts PATHS                           after the score: how much of the miss is the leak, the months, the map
uv run python experiments/wet_layer.py rivers PATHS BASINS.npz FLOWS ARM     ARM: none | sourced | LEAK:DEPTH. Some minutes an arm on one core
uv run python experiments/wet_layer.py plains PATHS LEAK:DEPTH               the five floodplains of dry_tubes.yaml: does their water move?"""

import sys
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import wet_days as wd  # noqa: E402

from wold.engine.held import SUBSOIL  # noqa: E402

TIGHT = (*SUBSOIL, "glaciolacustrine", "lacustrine", "marine_estuarine")  # drift, or rock where no drift is mapped
SOURCED_LEAK = 0.3  # mm a day: middle, by factors, of 0.1 to 1 in the subsoil of Irish gleys (Mulqueen 1998, p. 39)
DEPTH = {"clayey_till": 0.30, "till": 0.40, "other_diamicton": 0.28, "soft_clay": 0.32, "tertiary_clay": 0.38, "mercia_mudstone": 0.35, "mudstone_shale": 0.26, "coal_bearing": 0.26}  # m, middles of the building pits that have a layer (`depths`)
ANY_DEPTH = 0.32  # the middle of them all
LEAKS, DEPTHS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0), (0.3, 0.4, 0.5, 0.65, 0.8, 1.0)  # what may be learnt
HOW = {"split_soil": True}


def unit(drift, rock):
    return np.where(drift == "none_mapped", rock, drift)


def layered(p, units, leak: float, depth: float | None = None):
    """The places with a layer under all their land off the river where the ground is named tight; no peat. `depth` None: by kind, from the pits."""
    named = np.isin(units, TIGHT)
    for peat in (p.bog, p.fen):
        if peat is not None:
            named &= ~np.asarray(peat, bool).reshape(len(p.names), -1).any(1)
    on = named[:, None] & ~np.isin(p.habitats, ("riverbank", "floodplain", "water"))
    z = np.array([DEPTH.get(u, ANY_DEPTH) for u in units]) if depth is None else np.full(len(units), depth)
    return replace(p, perch=np.where(on, z[:, None], 0.0), perch_leak=np.where(on, leak, 0.0))


def arm(name: str):
    return None if name == "none" else (SOURCED_LEAK, None) if name == "sourced" else tuple(map(float, name.split(":")))


def depths(units: str, folder: str):
    from perched import by_pit, ground, kept

    from wold.history.guard import BRITAIN
    from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
    from wold.store import fetch

    f = fetch(BRITAIN, "open", units).fields
    at, rows = ground(kept(Path(folder)), f)
    deep, _ = by_pit(rows)
    drift, rock = (np.array(n)[np.nan_to_num(f[k][at[:, 0], at[:, 1]]).astype(int)] for k, n in (("drift_unit", DRIFT_UNITS), ("rock_unit", ROCK_UNITS)))
    u, tight = unit(drift, rock), deep < 999
    on = np.isin(u, TIGHT)
    print(f"{on.sum()} pits on ground named tight, {tight[on].mean():.0%} with a layer; {tight[~on].mean():.0%} of the {(~on).sum()} others. Depth {np.quantile(deep[on & tight], [0.25, 0.5, 0.75]).round()} cm")
    for k, n in Counter(u[on]).most_common():
        if n >= 20:
            print(f"  {k:20s} {n:4d} pits, {tight[u == k].mean():.0%} with a layer, at {np.quantile(deep[(u == k) & tight], [0.25, 0.5, 0.75]).round()} cm")


class Judge:
    """The set with no drain seen on open land, as wet_days.py judged it, and every arm's days there."""

    def __init__(self, wells, store, units, lines):
        self.rows = [r for r in wd.wells(wells, True) if r["land_use"] != "wood" and r["kind"] != "wood"]
        self.s = s = wd.Side(self.rows, store, units, lines)
        self.on = np.array([r["remark"] == "" for r in self.rows])
        self.at = np.array([s.at.index(r["place"]) for r in self.rows])
        self.here = np.unique(self.at[self.on])
        self.square, self.unit = s.square[self.here], unit(s.drift, s.rock)
        self.seen = self.mean(np.array([[float(r["days_within_40cm"]), float(r["days_within_70cm"])] for r in self.rows]))
        year = np.array([int(r["year_from_july"]) - wd.FIRST for r in self.rows])
        rain = s.weather["pr"] * s.g["pr"][None]
        self.rain = self.mean(np.array([[rain[y, i, 6:].sum() + rain[y + 1, i, :6].sum()] for y, i in zip(year, self.at, strict=True)]))[:, 0]
        self.wold = self.told(None)
        self.sourced = self.told(arm("sourced"))
        self.grid = {(k, z): self.told((k, z)) for z in DEPTHS for k in LEAKS}
        rng, blocks = np.random.default_rng(0), [np.flatnonzero(self.square == b) for b in np.unique(self.square)]
        self.again = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]) for _ in range(1000)]

    def mean(self, v):
        return np.stack([v[self.on & (self.at == i)].mean(0) for i in self.here])

    def told(self, a):
        s, p = self.s, self.s.p
        if a is not None:
            s.p = layered(p, self.unit, *a)
        out = self.mean(s.of(self.rows, s.days(**({} if a is None else HOW))[0]))
        s.p = p
        return out

    def line(self, real):
        """A line through each year's rain, learnt in the other squares, as wet_days.py after."""
        out = np.empty(real.shape)
        for i in range(len(real)):
            q = self.square != self.square[i]
            out[i] = [np.clip(np.polyval(np.polyfit(self.rain[q], real[q, j], 1), self.rain[i]), 0, 365) for j in (0, 1)]
        return out

    def learnt(self, real):
        """Leak and depth with the least mean miss over both lines in the other squares; and what was chosen."""
        miss = {k: np.abs(v - real).mean(1) for k, v in self.grid.items()}
        out, chosen = np.empty(real.shape), []
        for b in np.unique(self.square):
            best = min(miss, key=lambda k: miss[k][self.square != b].mean())
            out[self.square == b] = self.grid[best][self.square == b]
            chosen.append(best)
        return out, Counter(chosen), min(miss, key=lambda k: miss[k].mean())

    def beside(self, v, real, base):
        """Mean miss, less the line's, and the share of redrawn squares in which it is less, at both lines."""
        d = np.abs(v - real) - np.abs(base - real)
        draws = np.array([d[q].mean(0) for q in self.again])
        return np.abs(v - real).mean(0), d.mean(0), np.quantile(draws, [0.05, 0.95], 0), (draws < 0).mean(0)


def tell(j: Judge, real, arms):
    base = j.line(real)
    from scipy.stats import spearmanr

    print("  within 40 | 70 cm: right within 45 days; mean miss; less the line through rain's (90 % by squares), and the share of redraws where it is less; lean; likeness of rank")
    for name, v in {"the line through rain": base, **arms}.items():
        m, d, q, s = j.beside(v, real, base)
        print(f"  {name:32s} " + " | ".join(f"{np.mean(np.abs(v - real)[:, k] <= wd.RIGHT):4.0%} {m[k]:4.0f} {d[k]:+4.0f} ({q[0, k]:+4.0f} to {q[1, k]:+4.0f}) {s[k]:4.0%} {(v - real)[:, k].mean():+4.0f} {spearmanr(v[:, k], real[:, k]).statistic:+.2f}" for k in (0, 1)))


def rehearse(j: Judge):
    """Made-up wells: a true layer of 1 mm a day at 0.5 m, with a miss of each place's own. How often would the learnt arm meet the mark?"""
    print(f"{len(j.here)} places, {np.isin(j.unit[j.here], TIGHT).sum()} named tight, off the river or on it")
    for size in (15, 30, 45, 60):
        met, better = 0, []
        for seed in range(40):
            real = np.clip(j.grid[1.0, 0.5] + np.random.default_rng(seed).normal(0, size, j.seen.shape), 0, 365)
            m, d, _, s = j.beside(j.learnt(real)[0], real, j.line(real))
            met += (s >= 0.9).all()
            better.append(d)
        print(f"  own miss {size} days: mark met in {met} of 40, mean miss less the line's {np.mean(better, 0).round(0)}")


def score(j: Judge):
    out, chosen, whole = j.learnt(j.seen)
    print(f"{len(j.here)} places in {len(np.unique(j.square))} squares. Learnt (leak, depth), by squares left out: {dict(chosen)}; on all of them {whole}")
    tell(j, j.seen, {"wold as it is": j.wold, "sourced": j.sourced, "learnt": out, f"told only, {whole} on all": j.grid[whole]})
    on = np.isin(j.unit[j.here], TIGHT) & ~np.isin(j.s.land[j.here], ("riverbank", "floodplain"))
    base = j.line(j.seen)
    for name, q in (("on the layer", on), ("not", ~on)):
        print(f"  {name}, {q.sum()} places: mean miss, line {np.abs(base - j.seen)[q].mean(0).round(0)}, sourced {np.abs(j.sourced - j.seen)[q].mean(0).round(0)}, learnt {np.abs(out - j.seen)[q].mean(0).round(0)}, wold {np.abs(j.wold - j.seen)[q].mean(0).round(0)}")
    print("  mean miss over both lines by leak (across) and depth (down)")
    print("        " + "".join(f"{k:6.1f}" for k in LEAKS))
    for z in DEPTHS:
        print(f"   {z:4.2f} " + "".join(f"{np.abs(j.grid[k, z] - j.seen).mean():6.0f}" for k in LEAKS))


def in_bursts(j: Judge, leak, depth, seed, cut=10):
    """The rows' days with each month run as `cut` short ones, its rain dealt to its days in bursts (as wet_days.step), and the water kept at the end of each. The same months' totals."""
    from wold.engine import Engine, core
    from wold.engine import water as eq
    from wold.engine.core import EMPTY_MM, STEPS

    s, rng = j.s, np.random.default_rng(seed)
    n, days, years = np.arange(len(s.at)), 30, wd.LAST - wd.FIRST + 1
    mean = {k: s.g[k].astype(float) for k in ("tas", "pr", "pet")}
    e = Engine(layered(s.p, j.unit, leak, depth), ["detailed"], ["simple"], ["off"], cover="grass", steps=STEPS | {"detailed": 4}, **HOW)
    was, held, table = (core.DAYS, eq.DAYS), [], []
    core.DAYS, eq.DAYS = was[0] / cut, was[1] / cut
    try:
        for y in range(-3, years):
            for m in range(12):
                t = mean["tas"][:, m] + (s.weather["tas"][y, :, m] if y >= 0 else 0)
                pr, pet = (mean[k][:, m] * (s.weather[k][y, :, m] if y >= 0 else 1) for k in ("pr", "pet"))
                burst = (rng.gamma(0.5, 2, days) * (rng.random(days) < 0.5)).reshape(cut, -1).sum(1) + 1e-9  # one weather for all places
                for b in burst / burst.sum():
                    e.month(t[None], (pr * b)[None], (pet / cut)[None])
                    if y >= 0:
                        held.append(e.state["held"][0, n, s.hab].copy())
                        table.append(e.state["table"][0].copy())
    finally:
        core.DAYS, eq.DAYS = was
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    held, table = np.stack(held, 1), np.stack(table, 1)
    deep = np.maximum(s.p.height[n, s.hab][:, None] - table / (1000 * e._yield[:, None]), 0)
    base = e._base[n, s.hab][:, None]
    z = np.where((base > 0) & (held > EMPTY_MM), np.minimum(base - held / (1000 * e._held_yield[n, s.hab][:, None]), deep), deep)
    d = wd.count(z[:, 6 * cut : -6 * cut].reshape(len(n), years - 1, -1))
    return j.mean(s.of(j.rows, d))


def parts(j: Judge):
    """After the score. Each fault taken away in turn, by an answer no rule could know, so each is the most that mending it could give."""
    (leak, depth), real = j.learnt(j.seen)[2], j.seen
    now, base = j.grid[leak, depth], j.line(real)
    off = ~np.isin(j.s.land[j.here], ("riverbank", "floodplain"))
    named = np.isin(j.unit[j.here], TIGHT) & off
    size = lambda v: np.abs(v - real).mean(0).round(0).tolist()  # noqa: E731
    print(f"  mean miss within 40 | 70 cm: the line {size(base)}, learnt {size(now)}, {leak} mm a day at {depth} m")
    units, j.unit = j.unit, np.full(len(j.unit), "till")
    every = j.told((leak, depth))
    j.unit = units
    either = np.where((np.abs(every - real).sum(1) <= np.abs(j.wold - real).sum(1))[:, None], every, j.wold)
    print(f"  the map: a layer under all {off.sum()} places off the river, for {named.sum()} named tight {size(every)}; under those that want one and no others {size(either)}")
    far = np.array([np.abs(v - real).sum(1) for v in j.grid.values()])
    own = np.array(list(j.grid.values()))[far.argmin(0), np.arange(len(real))]
    print(f"  the leak and depth: each place its own best of the {len(j.grid)} pairs {size(own)}; on the {named.sum()} with a layer {np.abs(own - real)[named].mean(0).round(0)} for {np.abs(now - real)[named].mean(0).round(0)}")
    which = np.array([list(j.grid)[i][0] for i in far.argmin(0)])[named]
    print("     the leaks they pick, a quarter, middle, three quarters:", np.quantile(which, [0.25, 0.5, 0.75]))
    gusty = np.stack([in_bursts(j, leak, depth, k) for k in range(3)])
    print(f"  the months: rain by the day, water kept each 3 days, same leak and depth {size(gusty.mean(0))} ({[size(v) for v in gusty]}); it moves a place's days by {(gusty.mean(0) - now).mean(0).round(0)} in the mean, {np.abs(gusty.mean(0) - now).mean(0).round(0)} in size")
    for k, z in ((1.0, 0.5), (2.0, 0.5), (1.0, 0.65), (0.7, 0.8), (3.0, 0.5)):
        print(f"     and with {k} mm a day at {z} m {size(in_bursts(j, k, z, 0))}, by the month {size(j.grid[k, z])}")


def rivers(paths, basins, flows, name):
    import engine_rivers as er
    import rivers_data as rd

    import wold.engine
    from wold import cards
    from wold import rivers as wr
    from wold.history.guard import BRITAIN
    from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
    from wold.store import fetch

    er.STORE, er.NETWORK, er.BASINS, rd.FLOWS, er.FLOWS = Path(paths[1]), Path(paths[3]), Path(basins), Path(flows), Path(flows)
    f, a, raw = fetch(BRITAIN, "open", paths[2]).fields, arm(name), []
    drift, rock = (np.array(n)[np.nan_to_num(f[k]).astype(int)] for k, n in (("drift_unit", DRIFT_UNITS), ("rock_unit", ROCK_UNITS)))
    engine, to_year = wold.engine.Engine, wr.to_year

    def with_layer(p, *args, **kw):
        r, c = np.array([n.split("_") for n in p.names], int).T
        u = unit(drift[r, c], rock[r, c])
        print(f"  {np.isin(u, TIGHT).mean():.0%} of squares named tight")
        steep = np.tan(np.radians(np.nan_to_num(f["slope"][r, c].astype(float))))  # the check hands over places without one, and only the layer asks for it
        return engine(p, *args, **kw) if a is None else engine(layered(replace(p, slope=np.repeat(steep[:, None], p.area.shape[1], 1)), u, *a), *args, **kw, **HOW)

    wold.engine.Engine = with_layer

    class Kept:
        """The scaled months, which also keep the unscaled ones by basin when the check gathers its squares."""

        __array_ufunc__ = None

        def __init__(self, m, y):
            self.m, self.scaled = m, to_year(m, y)

        def __rmatmul__(self, w):
            raw.append(w @ self.m)
            return w @ self.scaled

    wr.to_year = Kept
    er.land_of = lambda ids, part="build": None
    root = Path(er.__file__).parent
    r = er.run("full", cards.Data(root / "data", "build"))
    ids, real = er.rivers_of("build")
    import csv

    km2 = {q["id"]: float(q["area_km2"]) for q in csv.DictReader(open(root / "data/river_gauges.csv"))}
    seen = rd.months("build", ids).mean(1) * 31.557e6 / np.array([km2[i] for i in ids]) / 1000  # mm a year
    made = raw[0].sum(1)
    q = raw[0] / raw[0].mean(1, keepdims=True)
    dry = np.array([int(i) in {int(b["id"]) for b in csv.DictReader(open(root / "data/below_towns.csv")) if b["dry"] == "1"} for i in ids])
    print(name, {k: v for k, v in r.items() if k in ("value", "n")}, {k: r["parts"][k] for k in ("winter_over_summer_times_out", "within_1.5", "nothing_in_summer", "april_over_measured", "october_over_measured")})
    for t, on in (("all", dry | ~dry), ("under 800 mm of rain", dry), ("over 800 mm", ~dry)):
        low = lambda v, on=on: v[on][:, 5:8].mean(1)  # noqa: E731
        print(f"  {t}, {on.sum()}: year, mm, less measured, middle {np.median((made - seen)[on]):+.0f}, middle size {np.median(np.abs(made - seen)[on]):.0f}; months out {np.median(np.abs(q - real)[on].mean(1)):.3f};"
              f" June to August over the year's mean, made {np.median(low(q)):.2f}, measured {np.median(low(real)):.2f}, middle miss {np.median(np.abs(low(q) - low(real))):.3f}; lowest month {np.median(q[on].min(1)):.2f} for {np.median(real[on].min(1)):.2f}")


def plains(paths, name):
    from silt_water import SITES

    from wold.engine import Engine
    from wold.engine.core import STEPS
    from wold.engine.site import read
    from wold.history.start import to_channel
    from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
    from wold.store import fetch

    for site, ((x0, y0, x1, y1), high, *_) in SITES.items():
        box = [x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000]
        f, g = fetch(box, "open", paths[1]).fields, fetch(box, "open", paths[2]).fields
        r, c = np.nonzero((high is None) | ((np.abs(f["elevation"] - (high or 0)) <= 15) & (np.nan_to_num(f["site_fraction[class]"][..., 2]) > 0.05)))
        p, k = read([paths[1]] * len(r), [(f"{i}_{j}", (x0 + j) * 1000 + 500, (y1 - i) * 1000 - 500) for i, j in zip(r, c, strict=True)])
        p = replace(p, to_channel=to_channel(paths[3], np.c_[1230 - y1 + r, x0 + c]), slope=np.repeat(np.tan(np.radians(np.nan_to_num(k["slope"].astype(float))))[:, None], p.area.shape[1], 1))
        u = unit(*(np.array(n)[np.nan_to_num(g[q][r, c]).astype(int)] for q, n in (("drift_unit", DRIFT_UNITS), ("rock_unit", ROCK_UNITS))))
        water = []
        for place, how in ((p, {}), (layered(p, u, *arm(name)), HOW)):
            e = Engine(place, ["detailed"], ["simple"], ["off"], cover="grass", bog=False, steps=STEPS, **how)
            for _ in range(8):
                y = e.year({q: k[q].astype(float)[None] for q in ("tas", "pr", "pet")})["water_depth"][0, :, p.habitats.index("floodplain")]
            water.append(y)
        print(f"  {site}: {len(r)} squares, {np.isin(u, TIGHT).mean():.0%} named tight; the floodplain's water moves by at most {np.nanmax(np.abs(water[1] - water[0])):.3f} m in any month of the average year")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    what, rest = sys.argv[1], sys.argv[2:]
    if what == "depths":
        depths(*rest)
    elif what == "rivers":
        sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
        rivers(rest[:4], *rest[4:7])
    elif what == "plains":
        plains(rest[:4], rest[4])
    else:
        {"rehearse": rehearse, "score": score, "parts": parts}[what](Judge(*rest[:4]))
