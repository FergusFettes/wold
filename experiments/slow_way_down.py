"""The slow way down: ground between the foot of the roots and the water table lets go by its own weight, at K(wetness) (experiments/slow_way_down.yaml).
No river, no well. What comes in at the top is what leaves wold's own soil.

uv run python experiments/slow_way_down.py weather     # three places from TerraClimate, 1950 on
uv run python experiments/slow_way_down.py stores      # how far one store, or a few, are from the fine column
uv run python experiments/slow_way_down.py forecast    # the boxes: what the rule says, by month, nothing measured beside it
uv run python experiments/slow_way_down.py compare     # the forecast beside the measured boxes
uv run python experiments/slow_way_down.py cells       # does the size of the cells matter?
uv run python experiments/slow_way_down.py britz       # 60 mm in a day on 5 m of sand
uv run python experiments/slow_way_down.py wold        # what it would do to rivers' summers and to the table, by depth
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np

from wold.engine.params import DAYS, TEXTURES
from wold.sources import Raw
from wold.sources.records import terraclimate

# Water the pores can give and take: effective porosity, Rawls, Brakensiek and Miller 1983 table 2, the table of wold's conductivities
HOLDS = {"sand": 0.417, "loamy_sand": 0.401, "sandy_loam": 0.412, "loam": 0.434, "silt_loam": 0.486, "clay_loam": 0.309, "silty_clay": 0.423, "clay": 0.385}
PLACES = {"Askov": (9.11, 55.47), "Brandis": (12.61, 51.33), "St. Arnold": (7.39, 52.21)}
SOIL_M = 1.0  # wold's soil, whose foot is the foot of the roots
# name: (place, texture, cover, depth m, first year, last year)
BOXES = {
    "Askov, 1 m": ("Askov", "sandy_loam", "grass", 1.0, 1962, 1972),
    "Brandis loess, 3 m": ("Brandis", "silt_loam", "grass", 3.0, 1981, 2010),
    "Brandis till, 3 m": ("Brandis", "clay_loam", "grass", 3.0, 1981, 2010),
    "Brandis till, if sandy": ("Brandis", "sandy_loam", "grass", 3.0, 1981, 2010),
    "Brandis sand, 3 m": ("Brandis", "sand", "grass", 3.0, 1981, 2010),
    "St. Arnold oak and beech, 3.5 m": ("St. Arnold", "sand", "forest", 3.5, 1966, 2006),
    "St. Arnold pine, 3.5 m": ("St. Arnold", "sand", "forest", 3.5, 1966, 2006),
    "St. Arnold grass, 3.5 m": ("St. Arnold", "sand", "grass", 3.5, 1966, 2007),
}
CELL_MM = 50.0


def curve(texture):
    """Ks mm a day, the power of wetness in K = Ks S^m, what the pores hold, bubbling pressure mm, and the pore index: the curve of `rise_max`, told by wetness."""
    hb, lam, ks, _ = TEXTURES[texture]
    return ks, 3 + 2 / lam, HOLDS[texture], hb * 1000, lam


@nb.njit(cache=True)
def _drain(inflow, cells, room, ks, m, wet):
    """Outflow by the day, mm, of a pile of stores of `room` mm each, each letting go ks (w / room)^m to the next. Implicit in each store, so any step is stable; what does not fit passes on at once."""
    w = np.full(cells, wet * room)
    out = np.empty(len(inflow))
    for d in range(len(inflow)):
        q = inflow[d]
        for c in range(cells):
            have = w[c] + q
            x = min(w[c], have)
            for _ in range(60):  # Newton: past the first step it comes down on the answer from above, as the curve bends one way
                go = ks * (x / room) ** m
                step = (x + go - have) / (1 + m * go / max(x, 1e-12))
                x = min(x - step, have)
                if abs(step) < 1e-9:
                    break
            w[c] = min(x, room)
            q = have - w[c]
        out[d] = q
    return out


def column(inflow, texture, depth, cells=0, turns=1, before=None):
    """Outflow by the day at the foot of `depth` m of ground. `cells` 0: the fine column. `turns`: how often the record is run before it counts, to settle."""
    if depth <= 0:
        return inflow.copy()
    ks, m, holds, _, _ = curve(texture)
    n = cells or max(int(round(depth * 1000 / CELL_MM)), 1)
    run = np.concatenate([inflow] * (turns + 1))
    return _drain(run, n, holds * depth * 1000 / n, ks, m, ((before or inflow.mean()) / ks) ** (1 / m))[-len(inflow) :]


@nb.njit(cache=True)
def _box(inflow, n, dz, ks, m, holds, hb, lam, wet, shut):
    """The same with the pull of dry pores (Richards' equation, wetness-based, explicit), over a drained foot: water leaves only where the lowest ground is all but full. mm a day."""
    s, out = np.full(n, wet), np.empty(len(inflow))
    q = np.empty(n + 1)
    for d in range(len(inflow)):
        left, gone = 1.0, 0.0
        while left > 1e-12:
            top = 1e-9
            for i in range(n):
                top = max(top, ks * hb / (lam * holds) * s[i] ** (m - 1 / lam - 1), ks * m * s[i] ** (m - 1) * dz / holds / 2)
            dt = min(left, 0.4 * dz * dz / (2 * top))
            q[0] = inflow[d]
            for i in range(1, n):
                a, b = s[i - 1], s[i]
                k = ks * max(a, b) ** m
                q[i] = k * (1 + (hb * a ** (-1 / lam) * -1 + hb * b ** (-1 / lam)) / dz)
            foot = s[n - 1]
            q[n] = max(ks * foot**m * (1 + (hb - hb * foot ** (-1 / lam)) / (dz / 2)), 0.0) if shut else ks * foot**m
            for i in range(n):
                s[i] = min(max(s[i] + (q[i] - q[i + 1]) * dt / (dz * holds), 1e-3), 1.0)
            gone += q[n] * dt
            left -= dt
        out[d] = gone
    return out


def box(inflow, texture, depth, shut=True, dz=100.0):
    if depth <= 0:
        return inflow.copy()
    ks, m, holds, hb, lam = curve(texture)
    run = np.concatenate([inflow[: 365 * 4], inflow])
    return _box(run, int(round(depth * 1000 / dz)), dz, ks, m, holds, hb, lam, (inflow.mean() / ks) ** (1 / m), shut)[-len(inflow) :]


def above(place, cover, texture, first, last):
    """What leaves wold's own soil by month, (years, 12) mm."""
    from wold.engine import Engine, Places

    w = terraclimate(Raw.default(), *PLACES[place])
    on = (w["years"] >= first - 5) & (w["years"] <= last)
    one = np.ones((1, 1))
    e = Engine(Places(["box"], ["lower_slope"], one, SOIL_M * one, 1000 * one, 0 * one, np.full((1, 1), texture)), ["fine"], ["off"], ["off"], cover=cover)
    out = []
    for k in np.flatnonzero(on):
        for m in range(12):
            before = e.books[0, 0, 3]
            e.month(*(np.array([[w[v][k, m]]]) for v in ("tas", "pr", "pet")))
            out.append(e.books[0, 0, 3] - before)
    return np.array(out).reshape(-1, 12)[5:], w["pr"][on][5:]


def by_day(months):
    """Months as days, each month's water spread evenly over `DAYS` (30.4) days: 365 days a year."""
    edge = np.arange(13) * 365 / 12
    share = np.array([[max(min(edge[m + 1], d + 1) - max(edge[m], d), 0) for m in range(12)] for d in range(365)]) / (365 / 12)
    return (months @ share.T).ravel()


def by_month(days):
    edge = np.arange(13) * 365 / 12
    share = np.array([[max(min(edge[m + 1], d + 1) - max(edge[m], d), 0) for m in range(12)] for d in range(365)])
    return days.reshape(-1, 365) @ share


def summer(months):
    """June to August, by month, over a twelfth of the year's."""
    v = months.reshape(-1, 12).mean(0)
    return v[5:8].mean() / v.mean()


def weather():
    for p in PLACES:
        w = terraclimate(Raw.default(), *PLACES[p])
        on = (w["years"] >= 1966) & (w["years"] <= 2006)
        print(f"{p}: {w['years'][0]} to {w['years'][-1]}; 1966 to 2006 rain {w['pr'][on].sum(1).mean():.0f}, evaporation asked {w['pet'][on].sum(1).mean():.0f} mm a year")


def stores():
    off, _ = above("St. Arnold", "grass", "sand", 1981, 2010)
    days = by_day(off)
    print("month by month, mean year, how far from the fine column, over the mean month; then June to August")
    for tex in ("sand", "sandy_loam", "silt_loam"):
        for depth in (1.0, 2.0, 5.0, 15.0):
            fine = by_month(column(days, tex, depth, turns=2)).mean(0)
            line = [f"{tex:10s} {depth:4.0f} m, fine {summer(fine):.2f} |"]
            for n in (1, 2, 4, 8):
                v = by_month(column(days, tex, depth, n, turns=2)).mean(0)
                line.append(f"{n}: {np.abs(v - fine).mean() / fine.mean():.2f}, {summer(v):.2f} |")
            print(" ".join(line))


def one_box(what):
    place, tex, cover, depth, first, last = what
    off, _ = above(place, cover, tex, first, last)
    days, deep = by_day(off), depth - SOIL_M
    arms = {"at once": off, "own weight": by_month(column(days, tex, deep)), "one store": by_month(column(days, tex, deep, 1)), "with pull, free foot": by_month(box(days, tex, deep, False)),
            "with pull, held foot": by_month(box(days, tex, deep))}
    lines = [f"{tex}, {deep} m under the soil; wold's soil lets out {off.sum(1).mean():.0f} mm a year"]
    return lines + [f"      {k:22s} June to August {summer(v):.2f} of a mean month, May to October {v.mean(0)[4:10].mean() / v.mean():.2f}, summed {v.sum(1).mean():.0f} mm; by month {(v.mean(0) / v.mean()).round(1)}" for k, v in arms.items()]


def forecast():
    with ProcessPoolExecutor(4) as ex:
        for name, lines in zip(BOXES, ex.map(one_box, BOXES.values()), strict=True):
            print("\n".join([f"{name}: {lines[0]}", *lines[1:]]))


# June to August over a mean month, but May to October for the grass; and mm a year. From the librarian's page summer-water-1, mostly read off charts
MEASURED = {"Askov, 1 m": (0.08, 344), "Brandis loess, 3 m": (0.1, 57), "Brandis till, 3 m": (0.3, 120), "Brandis sand, 3 m": (0.5, 187),
            "St. Arnold oak and beech, 3.5 m": (0.4, 287), "St. Arnold pine, 3.5 m": (0.4, 215), "St. Arnold grass, 3.5 m": (0.45, 420)}


def beside(what):
    name, scaled = what
    place, tex, cover, depth, first, last = BOXES[name]
    off, _ = above(place, cover, tex, first, last)
    if scaled:
        off = off * MEASURED[name][1] / off.sum(1).mean()
    look = (lambda v: v.mean(0)[4:10].mean() / v.mean()) if name == "St. Arnold grass, 3.5 m" else summer
    days, deep = by_day(off), depth - SOIL_M
    return [look(v) for v in (off, by_month(column(days, tex, deep)), by_month(box(days, tex, deep)))]


def compare():
    """The forecast beside the boxes; then again with the box's own water a year in place of wold's, a look taken after."""
    with ProcessPoolExecutor(4) as ex:
        for scaled in (False, True):
            print("with each box's own yearly water" if scaled else "as forecast", "| measured, at once, own weight, over a wet foot")
            got = dict(zip(MEASURED, ex.map(beside, [(k, scaled) for k in MEASURED]), strict=True))
            for k, v in got.items():
                print(f"  {k:32s} {MEASURED[k][0]:.2f} |", " ".join(f"{x:.2f}" for x in v))
            for i, arm in enumerate(("at once", "own weight", "over a wet foot")):
                off = [abs(v[i] - MEASURED[k][0]) for k, v in got.items()]
                loess, till, sand = (got[f"Brandis {t}, 3 m"][i] for t in ("loess", "till", "sand"))
                print(f"  {arm:16s} mean miss {np.mean(off):.2f}, within 0.15: {sum(o <= 0.15 for o in off)} of 7; sand over till over loess: {bool(sand > till > loess)}")


def storm(q, steady):
    """The box over a wet foot, settled for four years at `steady` mm a day before the storm."""
    return box(np.concatenate([np.full(1460, steady), q]), "sand", 4.0)[1460:] - steady


def britz():
    ks, m, holds, _, _ = curve("sand")
    for year in (50.0, 100.0, 200.0):
        for lost in (0.0, 30.0):
            q = np.full(365, year / 365)
            q[100] += 60 - lost
            out = column(q, "sand", 4.0, turns=0, before=year / 365) - year / 365
            for how, out in (("own weight", out), ("over a wet foot", storm(q, year / 365))):
                more = np.flatnonzero(out[100:] > 0.1 * out[100:].max())
                print(f"{how}, {year:.0f} mm a year before, {lost:.0f} mm of the storm kept by the soil: first seepage {more[0]} days, peak {out[100:].argmax()} days, half through {np.searchsorted(np.cumsum(np.maximum(out[100:], 0)), np.maximum(out[100:], 0).sum() / 2)} days")


def table(v):
    """What one store of 45 days holds, by the day, fed `v` mm a day."""
    s, out, keep = v.mean() * 45, np.empty(len(v)), np.exp(-1 / 45)
    for _ in range(2):
        for d, q in enumerate(v):
            s = s * keep + q * 45 * (1 - keep)
            out[d] = s
    return out


def one_depth(what):
    tex, depth, days = what
    base, lines = by_month(table(days)).mean(0), []
    for name, v in (("own weight", column(days, tex, depth, turns=3)), ("over a wet foot", box(days, tex, depth))):
        s = by_month(table(v)).mean(0)
        lines.append(f"{tex:10s} {depth:4.0f} m under the soil, {name:16s}: comes in, June to August {summer(by_month(v)):.2f}; leaves the table {summer(s):.2f}; swing {np.ptp(s) / np.ptp(base):.2f} of today's; highest in month {s.argmax() + 1}, lowest in {s.argmin() + 1}")
    return lines


def wold():
    off, _ = above("St. Arnold", "grass", "sand", 1991, 2010)
    days = by_day(off)
    with ProcessPoolExecutor(4) as ex:
        for lines in ex.map(one_depth, [(t, d, days) for d in (10.0, 5.0, 2.0, 1.0) for t in ("sand", "sandy_loam", "silt_loam", "clay_loam")]):
            print("\n".join(lines))


def finer(what):
    tex, dz = what
    off, _ = above("Brandis", "grass", tex, 2001, 2010)
    return tex, dz, summer(by_month(box(by_day(off), tex, 2.0, True, dz)))


def cells():
    """Does the size of the cells matter? Boxes over a wet foot, ten years."""
    with ProcessPoolExecutor(4) as ex:
        for tex, dz, v in ex.map(finer, [(t, z) for z in (50.0, 100.0, 200.0) for t in ("sand", "sandy_loam", "silt_loam")]):
            print(f"{tex:10s} cells of {dz:.0f} mm: June to August {v:.3f}")


if __name__ == "__main__":
    assert abs(DAYS - 365 / 12) < 0.1
    {"weather": weather, "stores": stores, "forecast": forecast, "britz": britz, "wold": wold, "cells": cells, "compare": compare}[sys.argv[1]]()
