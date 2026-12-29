"""One slow and one fast store for even rain on a flat hill: does one fast rate serve both of the engine's steps? Synthetic; see two_clocks.yaml.

    uv run python experiments/groundwater/two_clocks.py [checks|forecast|common|limit|hills|ladder]     all of them without a word
"""

import sys

import numpy as np
from mound_length import DEEP, soil
from rain_memory import RATE, left
from scipy.optimize import brentq, linprog

from wold.engine.core import STEPS
from wold.engine.params import DAYS
from wold.physics import Hillslope

LENGTH = 300.0  # m, stream to divide
K, SY = soil("loam")
PACE = K * DEEP / SY / LENGTH**2  # one day in the hill's own time
SHORT, LONG = DAYS / STEPS["detailed"], DAYS / STEPS["simple"]  # the peat step and the map step, days
AGES = (0.0, SHORT, LONG, 30.0, 365.0)  # days since the storm when the step begins
SLOW = 8 / np.pi**2  # the slow shape's share of even rain
MARK = 0.10
GRIDS = (400, 800, 1600)


def true(age, step, pace=PACE):
    """Share of the rain that leaves in the step."""
    return left(age, pace) - left(np.asarray(age, float) + step, pace)


def store(share, rate, age, step):
    return -share * np.exp(-rate * np.asarray(age, float)) * np.expm1(-rate * step)


def two(fast, age, step, pace=PACE):
    return store(SLOW, RATE * pace, age, step) + store(1 - SLOW, fast, age, step)


def fitted(step, pace=PACE):
    """The fast rate that gives fresh rain's outflow over this step."""
    want = true(0.0, step, pace).item()
    return brentq(lambda k: two(k, 0.0, step, pace).item() - want, 1e-9, 1e4, xtol=1e-14, rtol=1e-13)


def errors(fast, ages=AGES, pace=PACE):
    """Error over outflow, ages by the two steps."""
    return np.array([two(fast, ages, h, pace) / true(ages, h, pace) - 1 for h in (SHORT, LONG)]).T


def best(ages, pace=PACE, columns=(0, 1)):
    """The fast rate with the least worst error: a sweep, then finer sweeps about the best."""
    rates = np.geomspace(1e-7, 1e3, 4001)
    for _ in range(4):
        worst = [np.abs(errors(k, ages, pace)[:, list(columns)]).max() for k in rates]
        i = int(np.argmin(worst))
        rates = np.geomspace(rates[max(i - 1, 0)], rates[min(i + 1, rates.size - 1)], 201)
    return rates[100], np.abs(errors(rates[100], ages, pace)[:, list(columns)]).max()


def checks():
    hill = Hillslope(LENGTH, K, DEEP, SY)
    print(f"loam {LENGTH:.0f} m: slow clock {1 / hill.late_rate:.1f} days, {1 / (RATE * PACE):.1f} by the series; slow share {SLOW:.6f}")
    print("cells, crowded towards the stream; worst outflow off the series; slow shape's rate and share found from the late decay; budget; lowest head over the first; change from the last grid")
    was = None
    times = np.unique([t for a in AGES for t in (a, a + SHORT, a + LONG)])
    late = np.array([3.0, 4.0]) / hill.late_rate
    for n in GRIDS:
        edges = LENGTH * np.linspace(0, 1, n + 1) ** 2
        r = hill.drain(edges, np.ones(n), np.r_[times, late])
        at = dict(zip(times, r.drained / (SY * LENGTH), strict=False))
        got = np.array([[at[a + h] - at[a] for h in (SHORT, LONG)] for a in AGES])
        want = np.array([true(AGES, h) for h in (SHORT, LONG)]).T
        m = r.stored[-2:] / (SY * LENGTH)
        rate = np.log(m[0] / m[1]) / (late[1] - late[0])
        budget = np.abs(r.stored + r.drained - SY * LENGTH).max() / (SY * LENGTH)
        change = "" if was is None else f"{np.abs(got / was - 1).max():.1e}"
        print(f"  {n:5} {np.abs(got / want - 1).max():.1e}  {rate / hill.late_rate:.6f} {m[0] * np.exp(rate * late[0]):.6f}  {budget:.1e} {r.head_m.min():.1e}  {change}")
        assert budget < 1e-7 and r.head_m.min() >= 0
        was = got


def forecast():
    a, b = fitted(SHORT), fitted(LONG)
    print(f"fast rate from the {SHORT} day step {a:.6f} a day ({1 / a:.1f} days), from the {LONG} day step {b:.6f} ({1 / b:.1f} days); ratio {a / b:.4f}")
    print("storm's age days, step days: share of the rain that leaves in it, %; error of the first, of the second, of the slow store alone, % of outflow")
    for j, h in enumerate((SHORT, LONG)):
        for i, age in enumerate(AGES):
            alone = store(SLOW, RATE * PACE, age, h) / true(age, h).item() - 1
            print(f"  {age:7} {h:6}  {100 * true(age, h).item():.5f}  {100 * errors(a)[i, j]:+8.2f} {100 * errors(b)[i, j]:+8.2f} {100 * alone:+8.2f}")


def common():
    print("fast rates that keep within 10 %, clock in days: storm's age, for the peat step, for the map step")
    rates = np.geomspace(1e-7, 1e3, 40001)
    good = np.array([np.abs(errors(k)) <= MARK for k in rates])
    for i, age in enumerate(AGES):
        row = []
        for j in (0, 1):
            on = np.flatnonzero(good[:, i, j])
            runs = np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if on.size else []
            row.append(" and ".join(f"{1 / rates[r[-1]]:.1f} to {1 / rates[r[0]]:.1f}" for r in runs) or "none")
        print(f"  {age:7}  {row[0]:36}  {row[1]}")
    print("rates that pass every age:", {name: int(good[..., cols].reshape(rates.size, -1).all(1).sum()) for name, cols in (("both steps", [0, 1]), ("peat step", [0]), ("map step", [1]))})
    every = np.r_[0, np.geomspace(0.01, 365, 400)]
    for name, ages, cols in (
        ("both steps, five ages", AGES, (0, 1)), ("both steps, fresh rain alone", AGES[:1], (0, 1)), ("peat step, five ages", AGES, (0,)), ("map step, five ages", AGES, (1,)),
        ("both steps, ages to 30 days", AGES[:4], (0, 1)), ("both steps, every age to 365 days", every, (0, 1)),
    ):  # fmt: skip
        k, worst = best(ages, columns=cols)
        e = errors(k, ages)
        print(f"  best for {name}: {1 / k:.2f} days, worst {100 * worst:.2f} %")
        if len(ages) <= 5:
            print("     ", "; ".join(f"{a:.4g} d {100 * v[0]:+.1f} {100 * v[1]:+.1f}" for a, v in zip(ages, e, strict=True)))
    k, _ = best(AGES)
    age = every[np.abs(errors(k, every)).max(1).argmax()]
    print(f"  the five ages' best, tried on every age: {100 * np.abs(errors(k, every)).max():.1f} % at {age:.4g} days")


def limit():
    print("early on the strip loses 2 sqrt(p h / pi), the stores (A r + B k) h: so k = (2 sqrt(p / (pi h)) - A r) / B. Step days: fitted k, by the limit, times sqrt(h)")
    for h in (0.001, 0.01, 0.1, SHORT, LONG, 30.5):
        k = fitted(h)
        print(f"  {h:7} {k:.6f} {(2 * np.sqrt(PACE / (np.pi * h)) - SLOW * RATE * PACE) / (1 - SLOW):.6f} {k * np.sqrt(h):.6f}")
    r = np.sqrt(LONG / SHORT)
    print(f"  steps {LONG / SHORT:.0f} to 1: rates sqrt of that apart, {r:.4f}. Fit on the short and the long is {100 * (r - 1):.1f} % over; the other way {100 * (1 / r - 1):.1f} %; shared out, {100 * (r - 1) / (r + 1):.1f} % either way")


def hills():
    print("other hills, slow clock in days: rates' ratio; best worst error % over both steps, fresh rain alone, then the five ages; its fast clock in days")
    for clock in (3, 5, 10, 30, 100, 1000, 10000, 35760):
        pace = 1 / (RATE * clock)
        ages = [a for a in AGES if true(a, SHORT, pace).item() > 1e-9]  # an emptied hill has no outflow to judge by
        k, worst = best(ages, pace)
        print(f"  {clock:6}  {fitted(SHORT, pace) / fitted(LONG, pace):.3f}  {100 * best(AGES[:1], pace)[1]:6.2f} {100 * worst:6.2f}  {1 / k:9.3f}  ages used {len(ages)}")
    edge = brentq(lambda c: best(AGES, 1 / (RATE * c))[1] - MARK, 12, 60, xtol=0.01)
    print(f"  one fast rate passes all five ages up to a slow clock of {edge:.1f} days: {LENGTH * np.sqrt(edge * RATE * PACE):.1f} m of this loam")


def ladder():
    """Several fast stores, rates in even ratio, shares by linear programme so that they add up to the rest of the rain."""
    ages = np.r_[0, np.geomspace(0.05, 365, 60)]
    want = np.r_[true(ages, SHORT), true(ages, LONG)]
    slow = np.r_[store(SLOW, RATE * PACE, ages, SHORT), store(SLOW, RATE * PACE, ages, LONG)] / want

    def solve(rates):
        a = np.array([np.r_[store(1.0, k, ages, SHORT), store(1.0, k, ages, LONG)] / want for k in rates]).T
        n = len(rates)
        one = np.ones((len(want), 1))
        got = linprog(np.r_[np.zeros(n), 1], np.vstack([np.hstack([a, -one]), np.hstack([-a, -one])]), np.r_[1 - slow, slow - 1], [np.r_[np.ones(n), 0]], [1 - SLOW], method="highs")
        return got.fun, got.x[:n]

    print("fast stores beside the slow one, shares free, every age to 365 days, both steps: worst error %; clocks days and shares %")
    for n in (1, 2, 3, 4, 5):
        lo, hi = np.log([0.05, 5000.0])
        a, b = np.linspace(lo, hi, 13), np.linspace(lo, hi, 13)
        for _ in range(4):
            tried = [(solve(np.exp(-np.linspace(x, y, n)))[0], x, y) for x in a for y in b if y >= x and (n > 1 or y == b[0] or x == y)]
            _, x, y = min(tried)
            da, db = a[1] - a[0], b[1] - b[0]
            a, b = np.linspace(x - da, x + da, 9), np.linspace(y - db, y + db, 9)
        if n == 1:  # one rate, all of the rest: no share to choose
            worst, clocks, shares = best(ages)[1], [1 / best(ages)[0]], [1 - SLOW]
        else:
            clocks = np.exp(np.linspace(x, y, n))
            worst, shares = solve(1 / clocks)
        print(f"  {n}  {100 * worst:6.2f}  ", ", ".join(f"{c:.3g} d {100 * s:.2f}" for c, s in zip(clocks, shares, strict=True)))


if __name__ == "__main__":
    ways = {"checks": checks, "forecast": forecast, "common": common, "limit": limit, "hills": hills, "ladder": ladder}
    for word in sys.argv[1:] or ways:
        ways[word]()
