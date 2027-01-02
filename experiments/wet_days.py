"""Days a year with water within 40 and 70 cm of the ground: wold beside tubes in English mineral soil, 1963 to 1973 (wet_days.yaml). Build half only.

WOLD_RAW_PATH set, NUMBA_NUM_THREADS=1. The wells' file is in copyright: nothing printed here is a single place's value.
uv run python experiments/wet_days.py step                    how months become days, on made-up daily water. No well, no map
uv run python experiments/wet_days.py ground WELLS STORE UNITS LINES   the ground, and wold's own days. The wells' days are dropped as the file is read
uv run python experiments/wet_days.py score WELLS STORE UNITS LINES    beside the wells; `rehearse` in its place: the same on made-up wells; `after`: beside a line through rain"""

import csv
import sys
import warnings
from collections import Counter
from dataclasses import replace

import h5py
import numpy as np

LINES_CM = (40, 70)
FIRST, LAST = 1961, 1973  # damp is mapped from 1961, wind from 1969: before that the wind is the average's
MISPRINT = "106"
LEAKS = {"tight end": (0.04,), "leaky end": (4.0, 27.0, 120.0)}  # mm a day, perched.py's two ends
LADDER = (0.04, 0.2, 0.5, 1.0, 2.0, 5.0)
LAYER_M = (0.35, 0.8)  # held.PERCH_DEPTH_M; and one under both lines, assumed
SURFACE, GROUND_WATER, RED, REST = "held from above", "fed from below", "red", "gleyic and brown"
KIND = {**dict.fromkeys("123456", SURFACE), "7": RED, "8": RED, "9": "wood", "10": GROUND_WATER, "11": GROUND_WATER, "12": GROUND_WATER, "13": REST, "14": REST}


def wells(path, judged: bool):
    """The rows but the misprint. Without `judged` the days are dropped here."""
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["row"] != MISPRINT]
    if any(r["part"] != "build" for r in rows):
        raise ValueError("a row that is not of the build half")
    for r in rows:
        r["kind"], r["place"] = KIND[r["group"].rstrip("ab")], (float(r["x"]), float(r["y"]))
        if not judged:
            for k in [k for k in r if k.startswith("days_")]:
                del r[k]
    return rows


# ---- from months to days --------------------------------------------------------------------------


def daily(ends: np.ndarray, per: int = 30) -> np.ndarray:
    """A store at `per` even times in each month, from what it holds as each month ends (months last; the first is the start), in straight lines."""
    f = (np.arange(per) + 0.5) / per
    return (ends[..., :-1, None] * (1 - f) + ends[..., 1:, None] * f).reshape(*ends.shape[:-1], -1)


def count(depth: np.ndarray) -> np.ndarray:
    """Days a year, of 365, with water at or above each line; `depth`, m, over one year on the last axis."""
    return np.stack([365 * np.mean(depth <= cm / 100, -1) for cm in LINES_CM], -1)


def bucket(rain, thirst, layer, leak, side, soil_mm=100.0, sy=0.07, near_table=None):
    """Made-up water over a layer, day by day: the mm of it as each day ends. Soil fills, the rest stands on the layer, leaks and seeps. `near_table`, days: one store that drains by itself, no layer."""
    full, soil, held, out = 1000 * sy * layer, soil_mm, 0.0, np.empty(len(rain))
    for d, (p, e) in enumerate(zip(rain, thirst, strict=True)):
        use = min(e, held + soil + p)
        soil += p - use
        if soil < 0:
            held, soil = held + soil, 0.0
        spill = max(soil - soil_mm, 0.0)
        soil, held = soil - spill, max(held, 0.0) + spill
        held = held * np.exp(-1 / near_table) if near_table else max(min(held, full) - leak, 0.0) * np.exp(-1 / side)
        out[d] = held
    return out


def step():
    rng, years = np.random.default_rng(8), 40
    month = np.repeat(np.arange(12 * years), 30)
    season = np.cos(2 * np.pi * (np.arange(12) - 0.5) / 12)  # most in January
    got = {}
    for wet_mm in (600, 750, 1000):
        for name, layer, leak, side, table in [(f"layer {z} m, leak {k}", z, k, 60.0, None) for z in LAYER_M for k in (0.04, 0.5, 2.0, 5.0)] + [("a table under the soil", 0, 0, 0, 45.0)]:
            fall = wet_mm / 12 * (1 + 0.12 * season[np.arange(12 * years) % 12]) * rng.gamma(4, 1 / 4, 12 * years)
            thirst = np.repeat(np.maximum(44 - 38 * season, 3)[np.arange(12 * years) % 12] / 30, 30)
            gusty = rng.gamma(0.5, 2, len(month)) * (rng.random(len(month)) < 0.5)
            gusty *= (fall / np.maximum(np.bincount(month, gusty), 1e-9))[month]
            depth = (lambda h, z=layer: np.where(h > 1e-6, z - h / 70, 9.0)) if table is None else (lambda h: 1.6 - h / 70)
            runs = [bucket(p, thirst, layer or 1.6, leak, side, near_table=table) for p in (gusty, fall[month] / 30)]
            truth = count(depth(runs[0]).reshape(years, -1))
            told = count(depth(daily(np.r_[0.0, runs[1][29::30]])).reshape(years, -1))
            seen = depth(runs[0])
            read = np.cumsum(rng.integers(7, 15, len(seen) // 7))
            read = read[read < len(seen)]
            book = count(np.interp(np.arange(len(seen)), read, np.minimum(seen[read], 1.0)).reshape(years, -1))
            got[wet_mm, name] = (truth.mean(0), (told - truth), (book - truth))
    print("made-up daily water, 40 years each. Days within 40 | 70 cm; wold's way from month ends less the truth, mean and mean size; the book's way, a reading each 7 to 14 days, the same")
    for (mm, name), (t, a, b) in got.items():
        say = lambda v: " | ".join(f"{v[:, i].mean():+4.0f} {np.abs(v[:, i]).mean():3.0f}" for i in (0, 1))  # noqa: E731
        print(f"  {mm:4d} mm, {name:24s} {t[0]:4.0f} | {t[1]:4.0f}   months {say(a)}   readings {say(b)}")
    for i, what in enumerate(("months to days", "readings to days")):
        v = np.stack([x[1 + i] for x in got.values()])
        print(f"  {what}: mean {v.mean((0, 1)).round(0)}, mean size {np.abs(v).mean((0, 1)).round(0)}; of one ground over its years, at most {np.abs(v.mean(1)).max(0).round(0)}")


# ---- wold's side ----------------------------------------------------------------------------------


def years_at(x, y, dtr):
    """Each month of FIRST to LAST beside the average of 1981 to 2010 on the Met Office's 5 km grid, at the nearest land: warmth over it, rain and evaporation as shares."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree

    from wold.sources import Raw
    from wold.sources.climate import DAYS, penman_monteith

    raw, v, at = Raw.default(download=False), {}, None
    span = [*range(FIRST, LAST + 1), *range(1981, 2011)]
    for name in ("tas", "rainfall", "sun", "pv", "sfcWind"):
        for year in span:
            if name == "sfcWind" and year < 1969:
                v.setdefault(name, []).append(np.full((12, len(x)), np.nan))
                continue
            with h5py.File(raw.get("hadukgrid_monthly", f"ceda/haduk-5km/{name}/{name}_hadukgrid_uk_5km_mon_{year}01-{year}12.nc")) as f:
                e, n, a = f["projection_x_coordinate"][:], f["projection_y_coordinate"][:], f[name][:].astype(float)
            if at is None:
                land = np.argwhere((np.abs(a) < 1e10).all(0))
                far, k = cKDTree(np.c_[e[land[:, 1]], n[land[:, 0]]]).query(np.c_[x, y])
                if far.max() > 10_000:
                    raise ValueError("a place over 10 km from the grid's land")
                at = land[k].T
                lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(e[at[1]], n[at[0]])[1]
            v.setdefault(name, []).append(a[:, at[0], at[1]])
    v = {k: np.moveaxis(np.stack(a), 1, 2) for k, a in v.items()}  # (years, places, 12)
    n = LAST - FIRST + 1
    v["sfcWind"][:n] = np.where(np.isnan(v["sfcWind"][:n]), v["sfcWind"][n:].mean(0), v["sfcWind"][:n])
    if not all((np.isfinite(a) & (np.abs(a) < 1e10)).all() for a in v.values()):
        raise ValueError("a gap in the weather")
    pet = penman_monteith(v["tas"], dtr, v["sun"] / DAYS, v["pv"] / 10, v["sfcWind"], lat, np.zeros(len(x)))
    share = lambda a: a[:n] / a[n:].mean(0)  # noqa: E731
    return {"tas": v["tas"][:n] - v["tas"][n:].mean(0), "pr": share(v["rainfall"]), "pet": share(pet)}


class Side:
    """The ground of each place and wold's days there, with no well read."""

    def __init__(self, rows, store, units, lines, evaporation="sun"):
        from wold.engine.site import read_cells
        from wold.grid import Grid
        from wold.history.guard import BRITAIN
        from wold.history.start import to_channel
        from wold.sources import Raw
        from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
        from wold.sources.terrain import os_terrain50
        from wold.store import fetch

        self.at = sorted({r["place"] for r in rows})
        x, y = np.array(self.at).T
        r, c = (1229 - y // 1000).astype(int), (x // 1000).astype(int)
        self.p, self.g = read_cells(store, BRITAIN, r, c, evaporation=evaporation)
        slope = np.tan(np.radians(np.nan_to_num(self.g["slope"].astype(float))))
        self.p = replace(self.p, to_channel=to_channel(lines, np.c_[r, c]), slope=np.repeat(slope[:, None], self.p.area.shape[1], 1))
        named = fetch(BRITAIN, "open", units).fields  # the store by the sun was cut before these two were kept
        self.g |= {k: named[k][r, c] for k in ("drift_unit", "rock_unit")}
        name = lambda k, names: np.array(names)[np.nan_to_num(self.g[k]).astype(int)]  # noqa: E731
        self.drift, self.rock = name("drift_unit", DRIFT_UNITS), name("rock_unit", ROCK_UNITS)
        self.soil = self.p.texture[:, self.p.habitats.index("lower_slope")]
        self.square = np.array([int(a // 20_000) * 1000 + int(b // 20_000) for a, b in self.at])
        self.hab, raw = np.zeros(len(x), int), Raw.default(download=False)
        for i in range(len(x)):  # the kind of land whose share of the square, from the lowest up, holds the place's height
            x0, y0 = x[i] // 1000 * 1000, y[i] // 1000 * 1000
            z = os_terrain50(raw, Grid("EPSG:27700", 50, x0, y0, x0 + 1000, y0 + 1000))
            here = np.nanmean(z[int((y0 + 1000 - y[i] - 50) // 50) : int((y0 + 1000 - y[i] - 50) // 50) + 2, int((x[i] - 50 - x0) // 50) : int((x[i] - 50 - x0) // 50) + 2])
            a = np.where(np.isin(self.p.habitats, ("water", "riverbank", "steep")), 0.0, self.p.area[i])
            order = [h for h in np.argsort(self.p.height[i]) if a[h] > 0]
            k = np.searchsorted(np.cumsum(a[order]) / a.sum(), np.nanmean(z < here))
            self.hab[i] = order[min(k, len(order) - 1)]
        self.land = np.array(self.p.habitats)[self.hab]
        self.weather = years_at(x, y, self.g["dtr"].astype(float))
        from wold import held_up

        self.held_up = np.nan_to_num(held_up(self.g["drift_unit"], self.g["rock_unit"], self.g["pr"], self.g["pet"]))

    def days(self, soil="detailed", steps=20, cover="grass", parts=None, **options):
        """(parts, places, July years from FIRST, lines): days on the place's kind of land; with `parts` (share, depth, leak), on free ground and then on each part."""
        from wold.engine import Engine
        from wold.engine.core import EMPTY_MM, STEPS
        from wold.engine.site import parted

        p = self.p if parts is None else parted(self.p, parts)
        e = Engine(p, [soil], ["simple"], ["off"], cover=cover, steps=STEPS | {soil: steps}, **options)
        mean = {k: self.g[k].astype(float) for k in ("tas", "pr", "pet")}
        for _ in range(10):
            e.year({k: v[None] for k, v in mean.items()})
        ends = {k: [e.state[k].copy()] for k in ("held", "table")}
        for y in range(LAST - FIRST + 1):
            now = {"tas": mean["tas"] + self.weather["tas"][y]} | {k: mean[k] * self.weather[k][y] for k in ("pr", "pet")}
            out = e.year({k: v[None] for k, v in now.items()}, keep=True)["months"]
            for k in ends:
                ends[k] += list(np.moveaxis(out[k], -1, 0))
        if np.abs(e.residual()).max() > 1e-7:
            raise ValueError("the books do not balance")
        held, table = (daily(np.moveaxis(np.stack(ends[k]), 0, -1)[0]) for k in ("held", "table"))  # (places, [habitats,] days)
        H, n = len(self.p.habitats), np.arange(len(self.at))
        res = []
        for k in range(p.area.shape[1] // H):
            h = self.hab + k * H
            deep = np.maximum(p.height[n, h][:, None] - table / (1000 * e._yield[:, None]), 0)
            floor = e._base[n, h][:, None] > 0
            over = np.stack([[0.0] * held.shape[-1] if e._base[i, j] <= 0 else e._base[i, j] - held[i, j] / (1000 * e._held_yield[i, j]) for i, j in zip(n, h, strict=True)])
            z = np.where(floor & (held[n, h] > EMPTY_MM), np.minimum(over, deep), deep)
            res.append(count(z[:, 180:-180].reshape(len(n), LAST - FIRST, -1)))
        return np.stack(res)

    def of(self, rows, d):
        """The rows' own places and years out of (places, years, lines)."""
        return np.array([d[self.at.index(r["place"]), int(r["year_from_july"]) - FIRST] for r in rows])


def arms(s: Side) -> dict:
    """Days by arm, (places, years, lines): wold as it is, and with a layer under the share of ground that `held_up` gives, or under all of it."""
    out = {"wold": s.days()[0], "wold, as the release steps": s.days("simple", 4)[0], "wold under trees": s.days(cover="forest")[0]}
    share, dry = s.held_up, ~np.isin(s.land, ("riverbank", "floodplain"))
    for z in LAYER_M:
        for name, leaks in LEAKS.items():
            d = s.days(parts=[(share / len(leaks), z, k) for k in leaks])
            w = np.where(dry, share, 0.0)[:, None, None]
            out[f"layer {z} m, {name}"] = (1 - w) * d[0] + w * d[1:].mean(0)
        for k in LADDER:
            d = s.days(parts=[(np.ones(len(share)), z, k)])
            out[f"all on a layer {z} m, {k} mm a day"] = np.where(dry[:, None, None], d[1], d[0])  # river's ground has no layer
    return out


def ahead(v, yes) -> float:
    a, b = v[yes][:, None], v[~yes][None]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def by(names, v=None):
    n = Counter(names)
    few = sum(c for c in n.values() if c < 5)
    show = {k: c if v is None else f"{c}: {np.median(v[np.asarray(names) == k], 0).round(0)}" for k, c in n.most_common() if c >= 5}
    return show | ({"fewer than five each": few} if few else {})


def ground(rows, s: Side):
    print(f"{len(rows)} site-years at {len(s.at)} places, the misprint out; {len(set(s.square))} squares of 20 km")
    first = {r["place"]: r for r in rows}
    print("  the book's kinds, places:", by([first[a]["kind"] for a in s.at]))
    for what, v in (("kind of land", s.land), ("rock", s.rock), ("drift", s.drift), ("drift, or rock where none", np.where(s.drift == "none_mapped", s.rock, s.drift)), ("topsoil", s.soil), ("mapped as peat", s.g["cover"] == "peat")):
        print(f"  {what}:", by(v.tolist()))
    print("  the share held_up gives, by the book's kinds:", {k: v for k, v in by([first[a]["kind"] for a in s.at], 100 * s.held_up).items()})
    kinds = np.array([first[a]["kind"] for a in s.at])
    up, down = kinds == SURFACE, kinds == GROUND_WATER
    signs = {"held_up": s.held_up, "height over the stream": s.p.height[np.arange(len(s.at)), s.hab], "not river's ground": (s.land != "floodplain").astype(float), "slope": s.p.slope[:, 0]}
    print("  the chance that a place held from above ranks over one fed from below, by what wold has:", {k: round(ahead(v[up | down], up[up | down]), 2) for k, v in signs.items()})
    print("  land of the two:", {k: by(s.land[kinds == k].tolist()) for k in (SURFACE, GROUND_WATER)})
    print(f"  rain {np.quantile(s.g['pr'].sum(1), [0.1, 0.5, 0.9]).round(0)} mm, evaporation {np.quantile(s.g['pet'].sum(1), [0.1, 0.5, 0.9]).round(0)}; height over the stream {np.quantile(s.p.height[np.arange(len(s.at)), s.hab], [0.1, 0.5, 0.9]).round(1)} m")
    y = np.array([int(r["year_from_july"]) for r in rows])
    print(f"  years {y.min()} to {y.max()}, all with weather; without wind of their own {np.mean(y < 1969):.0%} of rows")
    wet = s.weather["pr"].mean((1, 2))
    print("  rain of the calendar years over the average:", dict(zip(range(FIRST, LAST + 1), wet.round(2).tolist(), strict=True)))
    print("wold's own days in the rows' years, a tenth, middle, nine tenths, within 40 | 70 cm; places never wet within 70")
    for name, d in arms(s).items():
        v = s.of(rows, d)
        q = np.quantile(v, [0.1, 0.5, 0.9], 0).round(0)
        print(f"  {name:38s} {q[:, 0]} | {q[:, 1]}   {np.mean(v[:, 1] < 1):.0%}")
    v = s.of(rows, s.days()[0])
    print("  as it is, by kind of land:", by([s.land[s.at.index(r["place"])] for r in rows], v))


RIGHT = 45  # days; the most that the step from months to days makes by itself on one ground
FEW = 5


def guess(seen, square, names=None):
    """One number for each place, the middle of the places in other squares: of all of them, or of those with its own name where there are FEW or more."""
    out = np.empty(seen.shape)
    for i in range(len(seen)):
        other = square != square[i]
        same = other if names is None else other & (names == names[i])
        out[i] = np.median(seen[same if same.sum() >= FEW else other], 0)
    return out


def score(rows, s: Side, seen=None):
    from scipy.stats import spearmanr

    seen = np.array([[float(r["days_within_40cm"]), float(r["days_within_70cm"])] for r in rows]) if seen is None else seen
    told = {k: s.of(rows, v) for k, v in arms(s).items()}
    remark, kind = np.array([r["remark"] for r in rows]), np.array([r["kind"] for r in rows])
    at = np.array([s.at.index(r["place"]) for r in rows])
    wood = np.array([r["land_use"] == "wood" or r["kind"] == "wood" for r in rows])
    sets = {"no drain seen, open land": ~wood & (remark == ""), "drained or subsoiled": ~wood & np.isin(remark, ("Drained", "Subsoiled")), "wood": wood}
    print("rows marked Drained?, in no set:", int(np.sum(~wood & (remark == "Drained?"))))
    rng, unit = np.random.default_rng(0), np.where(s.drift == "none_mapped", s.rock, s.drift)
    for title, on in sets.items():
        here = np.unique(at[on])
        if len(here) < FEW:
            print(f"\n{title}: {on.sum()} rows, {len(here)} places, too few to tell")
            continue
        mean = lambda v, on=on, here=here: np.stack([v[on & (at == i)].mean(0) for i in here])  # noqa: E731
        real, square, what = mean(seen), s.square[here], np.array([kind[on & (at == i)][0] for i in here])
        say = {"one number": guess(real, square), "one a drift or rock": guess(real, square, unit[here]), "one a topsoil": guess(real, square, s.soil[here])} | {k: mean(v) for k, v in told.items()}
        blocks = [np.flatnonzero(square == b) for b in np.unique(square)]
        again = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]) for _ in range(1000)]
        print(f"\n{title}: {on.sum()} rows, {len(here)} places in {len(blocks)} squares. Measured, a quarter, middle, three quarters: {np.quantile(real, [0.25, 0.5, 0.75], 0).round(0).T.tolist()} days within 40 and 70 cm")
        print("  within 40 | 70 cm: right within 45 days; mean miss, and less that of one number (90 % by squares); lean; likeness of rank")
        base = np.abs(say["one number"] - real)
        for k, v in say.items():
            miss, cell = np.abs(v - real), []
            for j in (0, 1):
                d = miss[:, j] - base[:, j]
                lo, hi = np.quantile([d[q].mean() for q in again], [0.05, 0.95])
                rank = spearmanr(v[:, j], real[:, j]).statistic if np.ptp(v[:, j]) > 0 else np.nan
                cell.append(f"{np.mean(miss[:, j] <= RIGHT):4.0%} {miss[:, j].mean():4.0f} {d.mean():+4.0f} ({lo:+4.0f} to {hi:+4.0f}) {(v - real)[:, j].mean():+5.0f} {rank:+.2f}")
            print(f"  {k:38s} {cell[0]} | {cell[1]}")
        if title != "no drain seen, open land":
            continue
        print("  by the book's kinds, places: middle days, measured and told; mean miss")
        for g in (SURFACE, GROUND_WATER, RED, REST):
            q = what == g
            if q.sum() >= FEW:
                print(f"   {g}, {q.sum()} places, measured {np.median(real[q], 0).round(0)}; within 70 less within 40, middle {np.median((real[:, 1] - real[:, 0])[q]):.0f}")
                for k, v in say.items():
                    print(f"      {k:38s} {np.median(v[q], 0).round(0)}  miss {np.abs(v - real)[q].mean(0).round(0)}")
        for name, v in (("kind of land", s.land[here]), ("drift or rock", unit[here]), ("topsoil", s.soil[here])):
            print(f"  measured, by {name}:", by(v.tolist(), real))
            print("     wold less measured:", by(v.tolist(), say["wold"] - real))
        for j, cm in enumerate(LINES_CM):
            print(f"  likeness of rank with days within {cm} cm:", {k: round(float(spearmanr(v[here], real[:, j]).statistic), 2) for k, v in {"held_up": s.held_up, "rain": s.g["pr"].sum(1), "slope": s.p.slope[:, 0], "height over stream": s.p.height[np.arange(len(s.at)), s.hab]}.items()})
        many = [i for i in here if np.sum(on & (at == i)) >= 2]
        off = lambda v, on=on, many=many: np.concatenate([v[on & (at == i)] - v[on & (at == i)].mean(0) for i in many])  # noqa: E731
        print(f"  wet and dry years at one place, {len(many)} places with two or more: mean size of a year's departure {np.abs(off(seen)).mean(0).round(0)} days; likeness of departures told",
              {k: np.round([np.corrcoef(off(v)[:, j], off(seen)[:, j])[0, 1] if np.ptp(off(v)[:, j]) > 0 else np.nan for j in (0, 1)], 2).tolist() for k, v in told.items() if "topsoil" not in k})


def after(rows, s: Side):
    """Written after the score was read. Is a layer nearer than a line through rain, learnt in the other squares; and does it matter that it lies only under ground named tight?"""
    from scipy.stats import spearmanr

    from wold.engine.held import LETS_DOWN

    seen = np.array([[float(r["days_within_40cm"]), float(r["days_within_70cm"])] for r in rows])
    at = np.array([s.at.index(r["place"]) for r in rows])
    on = np.array([r["land_use"] != "wood" and r["kind"] != "wood" and r["remark"] == "" for r in rows])
    here = np.unique(at[on])
    mean = lambda v: np.stack([v[on & (at == i)].mean(0) for i in here])  # noqa: E731
    real, square = mean(seen), s.square[here]
    year = np.array([int(r["year_from_july"]) - FIRST for r in rows])
    share = s.weather["pr"] * s.g["pr"][None]  # mm, (years, places, 12)
    own = np.array([share[y, i, 6:].sum() + share[y + 1, i, :6].sum() for y, i in zip(year, at, strict=True)])  # July to June
    usual, own_mean = s.g["pr"].sum(1)[here], mean(own[:, None])[:, 0]

    def line(x):
        out = np.empty(real.shape)
        for i in range(len(real)):
            q = square != square[i]
            for j in (0, 1):
                out[i, j] = np.clip(np.polyval(np.polyfit(x[q], real[q, j], 1), x[i]), 0, 365)
        return out

    river = np.isin(s.land, ("riverbank", "floodplain"))
    named = np.isin(np.where(s.drift == "none_mapped", s.rock, s.drift), list(LETS_DOWN)) & ~river
    free = s.days()[0]
    say = {"one number": guess(real, square), "a line through the usual rain": line(usual), "a line through the years' own rain": line(own_mean)}
    print(f"{len(here)} places; off the river's ground {np.sum(~river[here])}, named tight {named[here].sum()}")
    for z in LAYER_M:
        for k in (0.2, 0.5, 1.0):
            d = s.days(parts=[(np.ones(len(s.at)), z, k)])[1]
            for what, q in (("all off the river", ~river), ("named tight", named)):
                say[f"layer {z} m, {k}, {what}"] = mean(s.of(rows, np.where(q[:, None, None], d, free)))
    rng, blocks = np.random.default_rng(0), [np.flatnonzero(square == b) for b in np.unique(square)]
    again = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]) for _ in range(1000)]
    base = np.abs(say["a line through the years' own rain"] - real)
    print("  within 40 | 70 cm: right within 45 days, mean miss, and less that of the line through the years' own rain (90 % by squares), likeness of rank")
    for name, v in say.items():
        miss = np.abs(v - real)
        cell = []
        for j in (0, 1):
            d = miss[:, j] - base[:, j]
            lo, hi = np.quantile([d[q].mean() for q in again], [0.05, 0.95])
            cell.append(f"{np.mean(miss[:, j] <= RIGHT):4.0%} {miss[:, j].mean():4.0f} {d.mean():+4.0f} ({lo:+4.0f} to {hi:+4.0f}) {spearmanr(v[:, j], real[:, j]).statistic:+.2f}")
        print(f"  {name:38s} {cell[0]} | {cell[1]}")
    many = [i for i in here if np.sum(on & (at == i)) >= 2]
    off = lambda v: np.concatenate([v[on & (at == i)] - v[on & (at == i)].mean(0) for i in many])  # noqa: E731
    print("  likeness of a year's departure at one place with that year's rain:", np.round([np.corrcoef(off(own), off(seen)[:, j])[0, 1] for j in (0, 1)], 2).tolist())


def rehearse(rows, s: Side):
    """The scorer on made-up wells: one arm's own days with noise. That arm must come out best."""
    v = s.of(rows, s.days(parts=[(np.ones(len(s.at)), 0.8, 0.5)])[1])
    score(rows, s, np.clip(v + np.random.default_rng(1).normal(0, 15, v.shape), 0, 365))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if sys.argv[1] == "step":
        step()
    else:
        ROWS = wells(sys.argv[2], sys.argv[1] in ("score", "after"))
        {"ground": ground, "rehearse": rehearse, "score": score, "after": after}[sys.argv[1]](ROWS, Side(ROWS, *sys.argv[3:6]))
