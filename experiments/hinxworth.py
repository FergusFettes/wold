"""Water in an undrained clay field at Hinxworth, Hertfordshire, October 1856 to May 1857, by the day (hinxworth.yaml). Building: one hole in one field.

uv run python experiments/hinxworth.py forecast RAIN.csv STORE DISTRICT.txt      half a minute; RAIN by the morning it was read, DISTRICT the Met Office's monthly rain of East Anglia from 1836
uv run python experiments/hinxworth.py steps RAIN.csv STORE DISTRICT.txt         does the length of a step matter?"""

import csv
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product

import numpy as np
from spill_last import by_day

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


def soil(paths, layer, leak, asks, before, steps=4, **how):
    rain, pet = sky(paths, asks, before)
    held = {} if layer is None else {"perch": layer * ONE, "perch_leak": leak * ONE}
    p = Places(["33"], ["lower_slope"], ONE, SOIL_M * ONE, HEIGHT_M * ONE, 0 * ONE, np.array([["clay"]]), to_channel=np.array([WAY_M]), slope=SLOPE * ONE, **held)
    with by_day():
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": steps}, **how)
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


def steps(*paths):
    for arm, how in ARMS.items():
        print(arm, *(f"{n} a day: {day(a)} {b:.3f} {c:.3f}" for n in (1, 4, 24) for a, b, c, _ in [told(soil(paths, 0.31, 0.2, 1.0, 1.0, n, **how))]), sep="   ")


if __name__ == "__main__":
    {"forecast": forecast, "steps": steps}[sys.argv[1]](*sys.argv[2:])
