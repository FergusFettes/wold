"""What the late Dutch table asks of the engine (experiments/table_first.yaml). `wells`, `tubes` and `forest` need the option `table_first`, which was not merged: branch feat/table-first, commit 46532d6.

uv run python experiments/table_first.py sun      # evaporation by the sun, by Makkink and by warmth, and what each makes of the table
uv run python experiments/table_first.py climb    # the table gives only what water can climb to the middle of the roots
uv run python experiments/table_first.py ridges   # the slow drain slower on wide ridges
uv run python experiments/table_first.py wells    # the engine itself at the opened Dutch wells, both arms, by warmth and by sun
uv run python experiments/table_first.py tubes STORE    # the engine at the five British floodplains of silt_water.py (WOLD_RAW_PATH set)
uv run python experiments/table_first.py forest STORE   # closed forest on low ground at the twelve places of water_budget.py
"""

import csv
import itertools
import re
import sys
import warnings
from collections import defaultdict
from functools import partial
from pathlib import Path

import numba as nb
import numpy as np
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).parent))
import dutch_table as dt
import dutch_table_get as get
import one_store as one
import standing_table as st

from wold.engine import Engine
from wold.engine import water as eq
from wold.engine.core import STEPS
from wold.engine.params import TEXTURES, VALUE
from wold.sources.climate import penman_monteith, steam

FIRST = 1988


def stations() -> tuple[np.ndarray, np.ndarray]:
    """Places of KNMI's stations and their months of warmth, its daily range, hours of sun, damp (kPa) and wind (m/s), (stations, years, 12, 5); a month needs 25 days of each."""
    place, day = {}, defaultdict(lambda: np.zeros((dt.N, 12, 5, 2)))
    for path in sorted(get.OUT.glob("knmi_sun_*.csv")):
        for row in open(path):
            if m := re.match(r"# (\d{3})\s+([\d.]+)\s+([\d.]+)\s+", row):
                place[int(m[1])] = float(m[2]), float(m[3])
            elif not row.startswith("#") and row.strip():
                f = [v.strip() for v in row.split(",")]
                t, low, high, sun, _q, damp, wind = (float(v) if v else np.nan for v in f[2:9])
                v = np.array([t / 10, (high - low) / 10, max(sun, 0.0) / 10 if sun == sun else np.nan, steam(t / 10) * damp / 100, wind / 10])
                a, ok = day[int(f[0])][int(f[1][:4]) - FIRST, int(f[1][4:6]) - 1], np.isfinite(v)
                a[ok, 0] += v[ok]
                a[ok, 1] += 1
    ids = [s for s in day if s in place]
    a = np.stack([day[s] for s in ids])
    mean = np.where(a[..., 1] >= 25, a[..., 0] / np.maximum(a[..., 1], 1), np.nan)
    return np.array(Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True).transform(*np.array([place[s] for s in ids]).T)).T, mean


def by_sun(x, y, up) -> np.ndarray:
    """wold's evaporation "sun" at each well, mm a month, (wells, years, 12), from the nearest station that has all five."""
    at, v = stations()
    lat = Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True).transform(x, y)[1]
    far = np.hypot(np.asarray(x)[:, None] - at[:, 0], np.asarray(y)[:, None] - at[:, 1])
    order, whole = np.argsort(far, 1), np.isfinite(v).all(-1)
    out = np.empty((len(far), dt.N, 12, 5))
    for i, o in enumerate(order):
        first = np.argmax(whole[o], 0)
        out[i] = v[o[first], np.arange(dt.N)[:, None], np.arange(12)[None]]
    if not np.isfinite(out).all():
        raise ValueError("a month with no station")
    return penman_monteith(*np.moveaxis(out, -1, 0), np.repeat(lat[:, None], dt.N, 1), np.repeat(np.asarray(up)[:, None], dt.N, 1))


def opened():
    """`one_store.opened`, with evaporation by the sun as `sun`."""
    one.NEEDS = (*one.NEEDS, *(k for k in ("x_rd", "y_rd") if k not in one.NEEDS))
    d, seen, wold = one.opened()
    kept = get.OUT / "table_first_sun.npy"
    if not kept.exists():
        np.save(kept, by_sun(d["x_rd"], d["y_rd"], d["ground_m_nap"]))
    d["sun"] = np.load(kept)
    return d, seen, wold


RULES = {"slice 2's rule": ("even", one.BUCKET_FIRST), "table first": ("even", one.TABLE_FIRST), "table first, by the curve": ("Rawls", one.TABLE_FIRST)}


def best(d, seen, values, run) -> tuple[dict, str]:
    """Each square's wells said with the numbers best on the others."""
    made = [run(*v) for v in values]
    error = np.array([np.abs(m["year"] - seen["year"]).mean(1) for m in made])
    pick = st.left_square(d["square"], error)
    return {k: np.array([made[p][k][i] for i, p in enumerate(pick)]) for k in ("year", "swing")}, f"all: {values[int(np.argmin(error.mean(1)))]}; picks {sorted({values[p] for p in pick})}"


def sun():
    d, seen, wold = opened()
    on, sq = np.ones(len(d["square"]), bool), d["square"]
    print("mm a month, mean over 500 wells, 1988 to 2024")
    for name, k in (("warmth", "pet"), ("sun", "sun"), ("Makkink", "ev")):
        v = d[k].mean((0, 1))
        print(f"  {name:8s}", v.round().astype(int).tolist(), f"year {v.sum():.0f}; Feb to May {v[1:5].sum():.0f}; Jul to Dec {v[6:].sum():.0f}; share of the year in Jul to Dec {v[6:].sum() / v.sum():.2f}")
    print("  years, correlation with Makkink:", {k: round(float(np.corrcoef(d[k].sum(-1).mean(0), d["ev"].sum(-1).mean(0))[0, 1]), 2) for k in ("pet", "sun")})
    arms = one.simple(d, seen) | {"wold": wold}
    for name, m in arms.items():
        one.say(name, m, seen, sq, arms["line"])
    for held in (True, False):
        print("drains as frozen in slice 2" if held else "drains set again, squares left out")
        for name, (curve, order) in RULES.items():
            for air, k in (("warmth", "pet"), ("Makkink", "ev"), ("sun", "sun")):
                w = one.Wells(d | {"pet": d[k]}, on, curve=curve)
                m, note = (w.go(order, **st.FROZEN)[0], "") if held else best(d, seen, GRID, lambda c, a, w=w, order=order: w.go(order, c, a)[0])
                one.say(f"{name}; {air}", m, seen, sq, arms["line"], note)


GRID = list(itertools.product((600, 800, 1000, 1300, 1600), (0.0, 0.1, 0.2, 0.3)))


def climb():
    """In slice 3's column, not the engine: water climbs to the foot of the soil, or to the middle of the roots, by the root curve wold has. And how fast each soil lifts it."""
    middle = float(np.log(0.5) / np.log(VALUE["root_beta"]) / 100)
    print(f"middle of the roots {middle:.2f} m down. mm a day lifted to it from a level at 0.5, 0.75, 1, 1.25 and 1.5 m")
    for t in ("sand", "loamy_sand", "sandy_loam", "silt_loam", "clay_loam", "clay"):
        hb, lam, ks, _ = TEXTURES[t]
        print(f"  {t:11s}", [round(eq.rise_max(x - middle, ks, hb, lam), 1) for x in (0.5, 0.75, 1.0, 1.25, 1.5)])
    d, seen, _ = opened()
    on, sq = np.ones(len(d["square"]), bool), d["square"]
    line = one.simple(d, seen)["line"]
    for air, k in (("warmth", "pet"), ("sun", "sun")):
        for name, order, roots in (("soil first", one.BUCKET_FIRST, 1.45), ("table first, to the soil's foot", one.TABLE_FIRST, 1.45), ("soil first, to the middle of the roots", one.BUCKET_FIRST, middle),
                                   ("table first, to the middle of the roots", one.TABLE_FIRST, middle)):
            m, flux = one.Wells(d | {"pet": d[k]}, on, curve="even", roots=roots).go(order, **st.FROZEN)
            one.say(f"{name}; {air}", m, seen, sq, line, f"evaporation {flux.sum(1).mean(0)[4]:.0f} mm a year")


def ridges():
    """Days of the slow drain as `W` squared over 2 T, W half the way between main waters; and as `standing_table.Wells.strip`, which knows how far the well itself lies."""
    d, seen, wold = opened()
    on, sq = np.ones(len(d["square"]), bool), d["square"]
    arms = one.simple(d, seen) | {"wold": wold}
    w = one.Wells(d | {"pet": d["ev"]}, on, curve="Rawls")
    high = d["over_main"] > 3
    q = lambda v: np.percentile(v, [10, 50, 90]).round().tolist()  # noqa: E731
    print("half the way between main waters, m, 10, 50 and 90 %: high", q(w.half[high]), "low", q(w.half[~high]), "| well to main water: high", q(w.x[high]), "low", q(w.x[~high]))
    ways = {"one number for all": lambda t: 1000 * 100 / t, "as the ridge's width squared": lambda t: np.maximum(w.half**2 / (2 * t), 1.0), "as a strip, by the well's own place": w.strip}
    for name, m in arms.items():
        one.say(name, m, seen, sq, arms["line"])
        one.by_height("", m, seen, d, arms["line"])
    for name, days in ways.items():
        ts = (42, 62, 77, 100, 125, 167) if "one" in name else (10, 20, 40, 80, 150, 300, 600, 1200)
        m, note = best(d, seen, list(itertools.product(ts, (0.0, 0.1, 0.2, 0.3))), lambda t, a, days=days: w.go(one.TABLE_FIRST, days(t), a)[0])
        one.say(name, m, seen, sq, arms["line"], note)
        one.by_height("", m, seen, d, arms["line"])


ARMS = {"as now": "off", "as written": "foot", "by reach": "roots"}


def wells():
    """The table of the cell, as `dutch_table.wold` reads it, and with the water its floodplain holds where the well lies on that."""
    first_list = get.LIST, dt.KEPT
    every, _, _ = opened()
    get.LIST, dt.KEPT = first_list  # `opened` ends on the second list
    sq, made, n = every["square"], defaultdict(list), 0
    for ready in (dt.ready, st.fresh):
        d, _ = ready()
        q = st.off_clay(d)
        for air in ("warmth", "sun"):
            pet = d["pet"].copy()
            if air == "sun":
                pet[q] = every["sun"][n : n + q.sum()]
            for name, first in ARMS.items():
                dt.Engine = partial(Engine, table_first=first)
                for floor in (False, True):
                    out = dt.wold(d | {"pet": pet}, q, floor=floor)
                    if out["residual"] > 1e-7:
                        raise ValueError("the books do not balance")
                    made[f"{name}; {air}" + ("; held water" if floor else "")].append(dt.summary(out["depth"]))
        n += q.sum()
    seen = dt.summary(every["seen"])
    line = one.simple(every, seen)["line"]
    one.say("line", line, seen, sq, line)
    now = None
    for floor in ("", "; held water"):
        for k in [k for k in made if k.endswith("held water") == bool(floor)]:
            m = {f: np.concatenate([v[f] for v in made[k]]) for f in ("year", "swing")}
            err = np.abs(m["year"] - seen["year"]).mean(1)
            now = err if k.startswith("as now; warmth") else now
            one.say(k, m, seen, sq, line, "less as now, warmth {:+.3f} ({:+.3f} to {:+.3f})".format(*dt.drawn(err - now, sq)))


TUBES = {"Boxford": (0.18, 0.11), "Robberby": (0.3, 0.15), "Tarland": (0.9, 0.7), "Invercauld": (0.77, 0.64), "Carlisle": (0.78, 0.37)}  # summer and winter, m (floodplain_level.yaml)


def _squares(name):
    """A site's squares and its recorded weather, as `silt_water.main` takes them."""
    from silt_water import SITES

    from wold.engine import Record, Weather
    from wold.engine.site import read
    from wold.sources import Raw
    from wold.sources.records import terraclimate
    from wold.store import fetch

    (x0, y0, x1, y1), high, at, (first, last), _ = SITES[name]
    f = fetch([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000], "open", sys.argv[2]).fields
    r, c = np.nonzero((high is None) | ((np.abs(f["elevation"] - (high or 0)) <= 15) & (np.nan_to_num(f["site_fraction[class]"][..., 2]) > 0.05)))
    p, g = read([sys.argv[2]] * len(r), [(f"{i}_{j}", (x0 + j) * 1000 + 500, (y1 - i) * 1000 - 500) for i, j in zip(r, c, strict=True)])
    w = terraclimate(Raw.default(download=False), *at)
    on = (w["years"] >= first) & (w["years"] <= last)
    rec = Record.of([{k: v[on] for k, v in w.items() if isinstance(v, np.ndarray) and len(v) == len(on)}])
    years = len(rec.years)
    return p, [Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(years)[None], np.zeros(1, int), ["simple"]).year(y) for y in range(years)]


def tubes():
    from silt_water import held

    missed = defaultdict(list)
    for name, seen in TUBES.items():
        p, years = _squares(name)
        h = p.habitats.index("floodplain")
        print(f"{name}, {len(p.area)} squares, {sorted(set(p.texture[:, h]))}. measured summer {seen[0]:.2f}, winter {seen[1]:.2f}")
        for arm, first in ARMS.items():
            for steps in (20, 4):
                e = Engine(held(p)[0], ["detailed"], ["simple"], ["off"], cover="grass", bog=False, table_first=first, steps=STEPS | {"detailed": steps})
                out = [e.year(y, keep=True) for y in years][-2 if name != "Boxford" else -3 :]
                d = np.stack([y["months"]["deep"][0, :, h] for y in out])
                s, t = (np.median(d[..., m].mean((0, 2))) for m in ([4, 5, 6, 7, 8], [11, 0, 1]))
                missed[arm, steps].append((abs(s - seen[0]), abs(t - seen[1])))
                print(f"  {arm:11s} {steps:2d} steps  summer {s:5.2f}  winter {t:5.2f}  books {np.abs(e.residual()).max():.0e}")
    for k, v in missed.items():
        print(k, "mean miss: summer {:.2f}, winter {:.2f}, both {:.2f}".format(*np.mean(v, 0), np.mean(v)))


def forest():
    """At the twelve places of water_budget.py, all recorded years. `simple`: the stream lends all that is asked. `lent`: nothing comes from upstream, so it lends only what the place itself gives."""
    from wold.engine import Record, Weather
    from wold.engine.site import read
    from wold.sources import Raw
    from wold.sources.records import terraclimate

    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open())]
    p, f = read([sys.argv[2]] * len(points), points)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    rec = Record.of([terraclimate(Raw.default(download=False), *to.transform(x, y)) for _, x, y in points])
    n = len(rec.years)
    w = Weather(f["tas"], f["pr"], f["pet"], rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
    got = {}
    for table in ("simple", "lent"):
        for arm, first in ARMS.items():
            e = Engine(p, ["detailed"], [table], ["off"], cover="forest", table_first=first)
            drew, asked, lent = 0.0, 0.0, 0.0
            for y in range(n):
                c = w.year(y)
                out = e.year(c | ({"flow": np.zeros(c["pr"].shape)} if table == "lent" else {}), keep=True)["months"]
                drew, asked, lent = drew + out["evap"][0].sum(-1) / n, asked + out["want"][0].sum(-1) / n, lent + np.maximum(-e.sent[0], 0).sum(-1) / n
            if np.abs(e.residual()).max() > 1e-7:
                raise ValueError("the books do not balance")
            got[table, arm] = drew, asked, lent
    print(f"closed forest, {n} recorded years. mm a year drawn: as now, as written, by reach; share of what is asked; and what the stream lends the whole place")
    for kind in ("valley_floor", "floodplain", "riverbank"):
        k = p.habitats.index(kind)
        for table in ("simple", "lent"):
            for j, name in enumerate(p.names):
                if p.area[j, k] > 0:
                    d, a, s = (np.array([got[table, arm][i][(j, k) if i < 2 else j] for arm in ARMS]) for i in range(3))
                    print(f"  {kind:13s}{table:7s}{name:14s}{p.texture[j, k]:12s}{p.height[j, k]:5.1f} m up", d.round().astype(int).tolist(), (d / a).round(2).tolist(), "lends", s.round().astype(int).tolist())


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    nb.set_num_threads(2)
    globals()[sys.argv[1]]()
