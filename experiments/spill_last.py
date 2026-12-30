"""Soil over a leaking layer: does it spill before it leaks, and how much of the odds is the fault and how much weather? Synthetic (spill_last.yaml, issue 140).

uv run python experiments/spill_last.py [table|bursts|peat|pressure|crossing]     each under a minute"""

import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from wold.engine import Engine, Places
from wold.engine import core as c
from wold.engine import water as w
from wold.engine.core import STEPS

ONE, SOILS, LEAKS, WINTER = np.ones((1, 1)), ("sandy_loam", "loam", "clay_loam", "clay"), (0.05, 0.2, 0.5, 1, 2), [11, 0, 1]
CLIMATES = ((1200, 480), (1800, 450))  # rain and evaporation asked, mm a year
WET = {1200: 0.5, 1800: 0.6}  # share of days with rain, prior
STAYS = 0.5  # chance that a day keeps the luck of the day before, prior
MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def demand(year):
    return year / 12 * (1 - 0.85 * np.cos(2 * np.pi * (np.arange(12) + 0.5) / 12))


@contextmanager
def by_day():
    """The engine's own code with a day where it has a month: rain, evaporation and thaw are then a day's, and `steps` are steps a day. It runs uncompiled, so for single places."""
    with patch.multiple(c, DAYS=1.0, _months=c._months.py_func), patch.multiple(w, DAYS=1.0, CW=w.CW / c.DAYS, simple=w.simple.py_func, over_layer=w.over_layer.py_func):
        yield


def place(soil, leak, **more):
    return Places(["a"], ["mid_slope"], ONE, 0.6 * ONE, 20 * ONE, 0 * ONE, np.full((1, 1), soil), to_channel=np.array([130.0]), slope=0.1 * ONE,
                  **({"perch": 0.6 * ONE, "perch_leak": leak * ONE} | more))


def even(p, steps, rain, asks, years=6, **how):
    e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": steps}, **how)
    sky = {"tas": np.full((1, 1, 12), 8.0), "pr": np.full((1, 1, 12), rain / 12), "pet": demand(asks)[None, None]}
    for _ in range(years):
        d = e.year(sky)["water_depth"][0, 0, 0]
    assert np.abs(e.residual()).max() < 1e-7
    return d


def showers(rain, years, seed):
    """Days of rain, mm, that come in spells; every month keeps the total that even rain gives it."""
    rng, out, luck = np.random.default_rng(seed), [], 0.5
    for days in np.tile(MONTH, years):
        v = np.zeros(days)
        while not v.any():
            for i in range(days):
                luck = luck if rng.random() < STAYS else rng.random()
                v[i] = rng.exponential() if luck < WET[rain] else 0.0
        out.append(v * rain / 12 / v.sum())
    return np.concatenate(out)


def daily(p, steps, pr, asks, years, spin=2, **how):
    """Depth by month, and share of days with water over the layer, mean of the years after `spin`, from days of rain."""
    of = np.repeat(np.arange(12), MONTH)
    pet = np.tile((demand(asks) / MONTH)[of], years)
    with by_day():
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": steps}, **how)
        *_, deep = e._run(*(v[None, None] for v in (np.full(pet.shape, 8.0), pr, pet)))
    assert np.abs(e.residual()).max() < 1e-7
    deep = deep[0, 0, 0].reshape(years, 365)[spin:]
    return np.array([[x[:, of == m].mean() for m in range(12)] for x in (deep, deep < 0.6)])


def winter(d):
    return d[WINTER].mean()


def table():
    print("mean depth to water, m, year / December to February, by steps a month; even rain")
    for name, how in (("as it is", {}), ("spill_last", {"spill_last": True})):
        far = []
        for rain, asks in CLIMATES:
            for soil in SOILS:
                for leak in LEAKS:
                    got = [even(place(soil, leak), n, rain, asks, **how) for n in (4, 20, 320)]
                    far.append(abs(winter(got[0]) - winter(got[-1])))
                    print(f"{name:10s} {rain} {soil:10s} leak {leak:<4}", "  ".join(f"{d.mean():5.2f} / {winter(d):5.2f}" for d in got))
        print(f"{name}: the furthest that 4 steps lie from 320 in winter, {max(far):.3f} m")


def _burst(job):
    rain, asks, soil, leak = job
    p, years = place(soil, leak), 12
    was, new, true = (winter(even(p, n, rain, asks, spill_last=on)) for n, on in ((4, False), (4, True), (320, True)))
    draws = [showers(rain, years, s) for s in range(4)]
    wet, lump = (np.array([[winter(v) for v in daily(p, n, d, asks, years, spill_last=on)] for d in draws]) for n, on in ((8, True), (1, False)))
    d, on = wet.T
    return (f"{rain} {soil:10s} leak {leak:<4} {was:6.2f} {new:6.2f} {true:6.2f} {d.mean():6.2f} ({d.min():.2f} to {d.max():.2f}) {lump[:, 0].mean():6.2f}"
            f" | fault {was - true:+6.2f} weather {d.mean() - true:+6.2f} | days with water {on.mean():4.0%}, old rule by the day {lump[:, 1].mean():4.0%}")


def bursts():
    flat = np.repeat(np.tile(1200 / 12 / MONTH, 6), np.tile(MONTH, 6))
    print("the daily driver on even rain, against the engine at 320 steps a month, mean of the year and winter, m; leak 2, 1200 mm")
    for soil in SOILS:
        a, b = daily(place(soil, 2), 8, flat, 480, 6, spill_last=True)[0], even(place(soil, 2), 320, 1200, 480, spill_last=True)
        print(f"  {soil:10s} {a.mean():.3f} and {b.mean():.3f}; {winter(a):.3f} and {winter(b):.3f}")
    print("depth in December to February, m: 4 steps as it is; 4 steps, spill_last; 320 steps, all of even rain. Then days of showers, spill_last at 8 steps a day (four draws of 10 years), and the old rule at one step a day")
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(_burst, [(*k, s, q) for k in CLIMATES for s in SOILS for q in LEAKS if q >= 0.5]):
            print(line, flush=True)


def peat():
    """Loose peat has no leaking layer, but the same order: rain spills before the peat sheds."""
    print("open bog, depth to water, m, year / December to February, by steps a month")
    for thick, far, slope in ((1.0, 1000, 0.0), (1.0, 100, 0.02), (0.5, 100, 0.1), (0.3, 50, 0.2)):
        p = Places(["a"], ["mid_slope"], ONE, thick * ONE, 20 * ONE, 0 * ONE, np.full((1, 1), "silt_loam"), to_channel=np.array([float(far)]), slope=slope * ONE, bog=np.array([True]))
        for rain, asks in CLIMATES:
            for name, how in (("as it is", {}), ("spill_last", {"spill_last": True})):
                got = [even(p, n, rain, asks, **how) for n in (4, 20, 80, 320)]
                print(f"  {thick} m, {far} m to a channel, slope {slope}, {rain} mm, {name:10s}", "  ".join(f"{d.mean():.3f} / {winter(d):.3f}" for d in got))


def pressure():
    print("with pressure_leak, depth in December to February, m, at 4 and 320 steps")
    for rain, asks in CLIMATES:
        for soil in SOILS:
            for leak in LEAKS:
                got = [winter(even(place(soil, leak), n, rain, asks, pressure_leak=True, **how)) for how in ({}, {"spill_last": True}) for n in (4, 320)]
                print(f"  {rain} {soil:10s} leak {leak:<4} as it is {got[0]:6.2f} {got[1]:6.2f}   spill_last {got[2]:6.2f} {got[3]:6.2f}")


def crossing():
    """The largest leak that keeps winter water within 0.4 m, as hill_ground_engine.py asks, over the winter's spare rain."""
    leaks = np.geomspace(0.5, 10, 60)
    print("the largest leak with winter water within 0.4 m, mm a day, by steps a month")
    for rain, asks in CLIMATES:
        for soil in SOILS:
            top = [max((q for q in leaks if winter(even(place(soil, q), n, rain, asks, **how)) <= 0.4), default=0) for how in ({}, {"spill_last": True}) for n in (4, 20)]
            print(f"  {rain} {soil:10s} as it is {top[0]:.2f} {top[1]:.2f}   spill_last {top[2]:.2f} {top[3]:.2f}")


if __name__ == "__main__":
    {f.__name__: f for f in (table, bursts, peat, pressure, crossing)}[sys.argv[1]]()
