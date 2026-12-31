"""Water in an undrained clay field at Hinxworth, Hertfordshire, October 1856 to May 1857, by the day (hinxworth.yaml). Building: one hole in one field.

uv run python experiments/hinxworth.py forecast RAIN.csv STORE DISTRICT.txt      half a minute; RAIN by the morning it was read, DISTRICT the Met Office's monthly rain of East Anglia from 1836
uv run python experiments/hinxworth.py score RAIN.csv STORE DISTRICT.txt         against the hole; written after the forecast was committed (99fabb4)
uv run python experiments/hinxworth.py roots RAIN.csv STORE DISTRICT.txt         does the hole tell where roots drink? looked at after
uv run python experiments/hinxworth.py steps RAIN.csv STORE DISTRICT.txt         does the length of a step matter?"""

import csv
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np
from spill_last import by_day
from split_soil import ROOTS

from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.engine.params import TEXTURES, VALUE
from wold.engine.site import read

ONE, HOLE_M, NEAR_M = np.ones((1, 1)), 1.52, 0.3
AT = ("Hinxworth", 523500.0, 240500.0)  # the village's square; the field's own place is not given
SOIL_M, SLOPE, HEIGHT_M, WAY_M = 1.45, 0.016, 7.0, 800.0  # the square's lower slope; its slope, 0.9 degrees; middle of the nine squares round it, 280 to 1540 m
FROM, FIRST, LAST = dt.date(1855, 1, 1), dt.date(1856, 9, 30), dt.date(1857, 5, 30)  # monthly rain to FIRST, then the gauge, whose morning reading belongs to the day before
LAYERS, LEAKS, ASKS, BEFORE = (0.20, 0.31, 0.55), (0.04, 0.2, 1.0), (0.8, 1.0, 1.2), (0.8, 1.0, 1.2)  # perched.py's three depths, m; mm a day; evaporation, and rain of April to September 1856, over the middle
ARMS = {"as it is": {}, "spill_last": {"spill_last": True}, "split_soil": {"split_soil": True}, "both": {"spill_last": True, "split_soil": True}}
DAYS = [FROM + dt.timedelta(i) for i in range((LAST - FROM).days + 1)]


# Inches from the surface to the water in the hole of field 33, each morning from 27 November 1856 to 28 February 1857; column 14 of the printed tables, Drainage of Land, pp. 279 to 285
HOLE = (36, 34, 34, 33.5,
        33, 31, 30, 30, 29, 29.5, 29, 28.5, 28, 28, 28, 27.5, 6, 7, 7, 10, 10.5, 11, 12, 13, 13, 14, 16, 16, 16, 16, 16, 16, 16, 15, 15,
        14, 14, 14, 14, 13.5, 15, 14.5, 15, 15, 5, 5, 4, 5, 6, 9, 12, 12, 12, 12, 12.5, 12, 10, 9, 10, 10, 10, 12, 12, 12, 12, 11,
        12, 12, 13, 14, 14, 14, 12, 12, 12, 13, 14, 14, 14, 14.5, 15, 15, 15, 15.5, 15.5, 15.5, 16, 17, 17.5, 18, 18, 18, 18, 18)  # fmt: skip
READ = dt.date(1856, 11, 27)


@cache
def weather(gauge, store, district):
    """Days of rain and of evaporation asked, mm. Rain before the gauge is East Anglia's of that month, by the square's mean year over East Anglia's of 1981 to 2010, even through the month."""
    f = read([store], [AT])[1]
    rows = [line.split() for line in open(district) if line[:4].isdigit()]
    east = {(int(r[0]), m + 1): float(r[m + 1]) for r in rows for m in range(12) if len(r) > 12 and int(r[0]) < 2011}
    of = float(np.sum(f["pr"])) / np.mean([sum(east[y, m] for m in range(1, 13)) for y in range(1981, 2011)])
    seen = {dt.date.fromisoformat(r["read_on_morning_of"]) - dt.timedelta(1): float(r["rain_mm"]) for r in csv.DictReader(open(gauge))}
    long = lambda d: ((d.replace(day=28) + dt.timedelta(4)).replace(day=1) - dt.timedelta(1)).day  # noqa: E731
    rain = np.array([seen[d] if d >= FIRST else east[d.year, d.month] * of / long(d) for d in DAYS])
    return rain, np.array([float(f["pet"][0][d.month - 1]) / long(d) for d in DAYS])


def sky(paths, asks, before):
    rain, pet = weather(*paths)
    summer = np.array([dt.date(1856, 4, 1) <= d < FIRST for d in DAYS])
    return np.where(summer, before * rain, rain), asks * pet


def told(depth):
    """Day after 30 September when water first stands within 0.3 m (inf for never), the middle depth of January, the fall from 13 to 28 February and the depth it falls from, m; a hole sees no deeper than its foot."""
    d = dict(zip(DAYS, np.minimum(depth, HOLE_M), strict=True))
    first = next(((k - FIRST).days for k in DAYS if k > FIRST and d[k] <= NEAR_M), np.inf)
    then, last = d[dt.date(1857, 2, 13)], d[dt.date(1857, 2, 28)]
    return first, np.median([v for k, v in d.items() if (k.year, k.month) == (1857, 1)]), last - then, then


def soil(paths, layer, leak, asks, before, steps=4, drink=None, **how):
    rain, pet = sky(paths, asks, before)
    held = {} if layer is None else {"perch": layer * ONE, "perch_leak": leak * ONE}
    p = Places(["33"], ["lower_slope"], ONE, SOIL_M * ONE, HEIGHT_M * ONE, 0 * ONE, np.array([["clay"]]), to_channel=np.array([WAY_M]), slope=SLOPE * ONE, **held)
    with by_day():
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": steps}, **how)
        if drink:
            e.top_roots = np.broadcast_to(np.asarray(ROOTS[drink](e), float), e.top_roots.shape).copy()
        *_, deep = e._run(*(v[None, None] for v in (np.full(rain.shape, 5.0), rain, pet)))
    assert np.abs(e.residual()).max() < 1e-7
    return deep[0, 0, 0]


def bucket(paths, asks, before):
    """The simple rule to beat: rain less evaporation fills one bucket, what roots can draw first and then the pores that drain, from the foot of the soil up. Nothing leaks or runs sideways."""
    rain, pet = sky(paths, asks, before)
    roots, pores = VALUE["awc_mm_m"] * SOIL_M, 1000 * TEXTURES["clay"][3] * SOIL_M
    w, out = roots, []
    for r, e in zip(rain, pet, strict=True):
        w = min(max(w + r - e, 0.0), roots + pores)
        out.append(SOIL_M * (1 - max(w - roots, 0.0) / pores))
    return np.array(out)


def _work(job):
    arm, paths, *rest = job
    if arm == "bucket":
        return told(bucket(paths, *rest))
    if arm == "no layer":
        return told(soil(paths, None, None, *rest))
    return told(soil(paths, *rest, **ARMS[arm]))


def day(n):
    return "never" if not np.isfinite(n) else (FIRST + dt.timedelta(int(round(n)))).strftime("%-d %b")


def line(v):
    first, january, fall, then = (np.sort(x) for x in np.array(v, float).T)
    at = lambda x, q: x[round(q * (len(x) - 1))]  # noqa: E731  no mean of a date and never
    return " | ".join([f"{day(at(first, 0.5)):>6s} ({day(at(first, 0.1))} to {day(at(first, 0.9))}), never in {np.mean(~np.isfinite(first)):.0%}",
                       *(f"{at(x, 0.5):+.2f} ({at(x, 0.1):+.2f} to {at(x, 0.9):+.2f})" for x in (january, fall)), f"gone from the hole by 13 February in {np.mean(then >= HOLE_M):.0%}"])


def forecast(*paths):
    rain, pet = weather(*paths)
    print("district rain scaled to the square, April to September 1856, mm:", round(sum(r for r, d in zip(rain, DAYS, strict=True) if dt.date(1856, 4, 1) <= d < FIRST)), " evaporation asked, October to February:", round(sum(p for p, d in zip(pet, DAYS, strict=True) if d >= dt.date(1856, 10, 1) and d < dt.date(1857, 3, 1))))
    print("first day within 0.3 m | middle depth in January, m | fall from 13 to 28 February, m: middle of the runs (a tenth to nine tenths)")
    own = list(product(ASKS, BEFORE))
    with ProcessPoolExecutor(4) as pool:
        print(f"{'bucket':34s}", line(list(pool.map(_work, [("bucket", paths, *o) for o in own]))))
        print(f"{'wold, no layer (the release)':34s}", line(list(pool.map(_work, [("no layer", paths, *o) for o in own]))))
        for arm in ARMS:
            jobs = list(product(LAYERS, LEAKS, ASKS, BEFORE))
            got = list(pool.map(_work, [(arm, paths, *j) for j in jobs], chunksize=6))
            print(f"{'layer, ' + arm:34s}", line(got), flush=True)
            for i, what in ((0, "layer at"), (1, "leak"), (2, "evaporation x"), (3, "summer rain x")):
                for k in sorted({j[i] for j in jobs}):
                    print(f"   {what + ' ' + str(k):31s}", line([g for g, j in zip(got, jobs, strict=True) if j[i] == k]))


def _read(job):
    """`told`, for the days on which the hole was read, and the mean miss over them all, m."""
    arm, paths, *rest = job
    d = bucket(paths, *rest) if arm == "bucket" else soil(paths, None, None, *rest) if arm == "no layer" else soil(paths, *rest, **ARMS[arm])
    return _by_hole(np.minimum(d, HOLE_M)[DAYS.index(READ) :][: len(HOLE)])


def _by_hole(d):
    on, seen = [READ + dt.timedelta(i) for i in range(len(HOLE))], np.array(HOLE) * 0.0254
    first = next(((k - FIRST).days for k, v in zip(on, d, strict=True) if v <= NEAR_M), np.inf)
    return first, np.median([v for k, v in zip(on, d, strict=True) if k.month == 1]), d[-1] - d[on.index(dt.date(1857, 2, 13))], np.abs(d - seen).mean()


def score(*paths):
    assert READ + dt.timedelta(len(HOLE) - 1) == dt.date(1857, 2, 28)
    seen = _by_hole(np.array(HOLE) * 0.0254)
    print(f"the hole: {day(seen[0])}, January {seen[1]:.2f} m, February fall {seen[2]:.2f} m")
    print("arm: middle of the runs | miss of the middles: days, m in January, m of fall | mean miss over all 94 mornings, middle run (looked at after)")
    own, all_ = list(product(ASKS, BEFORE)), list(product(LAYERS, LEAKS, ASKS, BEFORE))
    with ProcessPoolExecutor(4) as pool:
        for arm in ("bucket", "no layer", *ARMS):
            v = np.array(list(pool.map(_read, [(arm, paths, *j) for j in (own if arm in ("bucket", "no layer") else all_)], chunksize=6)))
            a = np.sort(v, 0)[len(v) // 2]
            print(f"{arm:11s} {day(a[0]):>6s} {a[1]:.2f} {a[2]:.2f} | {a[0] - seen[0]:+.0f} {a[1] - seen[1]:+.2f} {a[2] - seen[2]:+.2f} | {a[3]:.2f}", flush=True)
            if arm == "both":
                for i, what in ((0, "layer at"), (1, "leak")):
                    for k in sorted({j[i] for j in all_}):
                        b = np.sort(v[[j[i] == k for j in all_]], 0)[13]
                        print(f"   {what} {k:<5} {day(b[0]):>6s} {b[1]:.2f} {b[2]:.2f} | {b[3]:.2f}")


def _drink(job):
    paths, drink, *rest = job
    d = np.minimum(soil(paths, *rest, drink=drink, **ARMS["both"]), HOLE_M)
    on = lambda a, b: np.mean([v < HOLE_M for k, v in zip(DAYS, d, strict=True) if a <= k < b])  # noqa: E731
    return *_by_hole(d[DAYS.index(READ) :][: len(HOLE)]), on(dt.date(1856, 5, 1), dt.date(1856, 10, 1)), on(dt.date(1856, 12, 1), dt.date(1857, 3, 1))


def roots(*paths):
    print("both options, by where roots drink: first day, January m, fall m, mean miss m, middles | days with water on the layer, May to September 1856 and December to February, means")
    with ProcessPoolExecutor(4) as pool:
        for drink in ROOTS:
            v = np.array(list(pool.map(_drink, [(paths, drink, *j) for j in product(LAYERS, LEAKS, ASKS, BEFORE)], chunksize=6)))
            a = np.sort(v, 0)[len(v) // 2]
            print(f"  {drink:18s} {day(a[0])} {a[1]:.2f} {a[2]:.2f} {a[3]:.2f} | {v[:, 4].mean():.0%} {v[:, 5].mean():.0%}")


def steps(*paths):
    for arm, how in ARMS.items():
        print(arm, *(f"{n} a day: {day(a)} {b:.3f} {c:.3f}" for n in (1, 4, 24) for a, b, c, _ in [told(soil(paths, 0.31, 0.2, 1.0, 1.0, n, **how))]), sep="   ")


if __name__ == "__main__":
    {"forecast": forecast, "score": score, "roots": roots, "steps": steps}[sys.argv[1]](*sys.argv[2:])
