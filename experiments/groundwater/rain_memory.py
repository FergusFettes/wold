"""Do the water in a hill and yesterday's drainage tell tomorrow's, whatever storms came before? Synthetic; see rain_memory.yaml.

    uv run python experiments/groundwater/rain_memory.py [checks|pairs|curve|fresh|hills]     all of them without a word
"""

import sys

import numpy as np
from clay_band import K0, LENGTH, THICK, YIELD
from same_clock import D, hull

from wold.physics import Hillslope

HILL = Hillslope(LENGTH, K0, THICK, YIELD)
SINGLES, TWO = (2.0, 3.0, 5.0), (1.0, 10.0)  # days ago
DEPTH = 0.010  # m of rain in the single storm
STEPS = (0.1, 0.01, 0.001)  # days between ages in the sweep
GRIDS = (200, 400, 800)
PACE = D / LENGTH**2  # one day in units of the hill's own time
RATE = np.pi**2 / 4  # slowest decay in those units

ODD = 2 * np.arange(40) + 1.0


def left(age, pace=PACE):
    """Share of even rain still in the hill after this many days: the sine series, or while the divide has not felt the stream the square root."""
    s = pace * np.atleast_1d(np.asarray(age, float))
    return np.where(s < 0.01, 1 - 2 * np.sqrt(s / np.pi), np.exp(-RATE * s[:, None] * ODD**2) @ (8 / (np.pi * ODD) ** 2))


def point(age, pace=PACE):
    """Yesterday's and tomorrow's drainage over the water left now, for one storm this many days ago."""
    age = np.atleast_1d(np.asarray(age, float))
    now = left(age, pace)
    # Rain inside the last day has drained only since it fell.
    return left(np.maximum(age - 1, 0), pace) / now - 1, 1 - left(age + 1, pace) / now


def width(y, z):
    """Highest less lowest tomorrow over all mixtures, along yesterday. Mixtures by surviving water fill the hull of the curve."""
    order = np.lexsort((z, y))
    low, high = hull(y[order], z[order], 1), hull(y[order], z[order], -1)
    at = np.union1d(low[:, 0], high[:, 0])
    return at, np.interp(at, *low.T), np.interp(at, *high.T)


def share_recent(age):
    """Part of today's water that must be the one-day-old storm's, for yesterday's drainage to be the single storm's."""
    ys, (y1, y10) = point(age)[0], point(TWO)[0]
    return ((ys - y10) / (y1 - y10)).item()


def run(storms, n):
    """Rain day by day through the library's solver. storms: {days ago: m of rain}. Returns water now, yesterday's and tomorrow's drainage, worst budget, lowest head."""
    edges = np.linspace(0, LENGTH, n + 1)
    head, fallen, gone, worst, low = np.zeros(n), 0.0, 0.0, 0.0, 0.0
    seen = {}
    times = sorted({*storms, 1.0, 0.0, -1.0}, reverse=True)
    for t, nxt in zip(times, [*times[1:], None], strict=True):
        seen[t] = gone
        head = head + storms.get(t, 0.0) / YIELD
        fallen += storms.get(t, 0.0) * LENGTH
        now = YIELD * head.sum() * LENGTH / n
        worst, low = max(worst, abs(now + gone - fallen)), min(low, head.min())
        if t == 0:
            water = now
        if nxt is not None:
            step = HILL.drain(edges, head, [t - nxt])
            head, gone = step.head_m[0], gone + step.drained[0]
    return water, seen[0.0] - seen[1.0], seen[-1.0] - seen[0.0], worst / fallen, low


def histories(age):
    w = share_recent(age)
    water = DEPTH * left(age).item()
    still = left(TWO)
    return {age: DEPTH}, {TWO[0]: water * w / still[0], TWO[1]: water * (1 - w) / still[1]}


def checks():
    worst = low = 0.0
    seen = {}
    for n in GRIDS:
        for age in SINGLES:
            for k, storms in enumerate(histories(age)):
                assert min(storms.values()) >= 0
                *seen[n, age, k], budget, least = run(storms, n)
                worst, low = max(worst, budget), min(low, least)
    print(f"rain unaccounted for, at most {worst:.1e} of it; lowest head {low:.1e} m")
    for n in GRIDS:
        match = max(np.abs(np.array(seen[n, a, 0][:2]) / seen[n, a, 1][:2] - 1).max() for a in SINGLES)
        series = max(abs(seen[n, a, 0][2] / seen[n, a, 0][0] - point(a)[1].item()) for a in SINGLES)
        gap = [100 * (seen[n, a, 1][2] / seen[n, a, 1][0] - seen[n, a, 0][2] / seen[n, a, 0][0]) for a in SINGLES]
        print(f"  {n:4} cells: both readings match within {match:.1e}; tomorrow off the series by {series:.1e}; pairs differ by", " ".join(f"{g:.5f}" for g in gap), "points")
    assert worst < 1e-7 and low >= 0

    r1, r3 = RATE * PACE, 9 * RATE * PACE
    y, z = point([15.0, 20.0, 30.0, 60.0])
    print(f"one shape alone: yesterday e^r - 1 = {np.expm1(r1):.7f}, tomorrow 1 - e^-r = {-np.expm1(-r1):.7f}; the curve at 60 days {y[-1]:.7f} {z[-1]:.7f}")
    print(f"it is neared along the slope e^-(r1 + r3) = {np.exp(-r1 - r3):.6f}; the curve from 15 to 20 days {(z[0] - z[1]) / (y[0] - y[1]):.6f}")
    rng = np.random.default_rng(51)
    y, z = point(np.linspace(1, 30, 291))
    at, lo, hi = width(y, z)
    out = 0.0
    for _ in range(20000):
        pick, w = rng.integers(0, y.size, 6), rng.dirichlet(np.full(6, 0.3))
        a, b = w @ y[pick], w @ z[pick]
        out = max(out, b - np.interp(a, at, hi), np.interp(a, at, lo) - b)
    print(f"20,000 random mixtures of six storms, seed 51: outside the hull by at most {out:.1e}")
    assert out < 1e-9


def pairs():
    print("one storm of 10 mm against two, 1 and 10 days ago: mm of each; water now l/m; yesterday l/m; tomorrow l/m each; gap in points of the water now, and of tomorrow's drainage")
    for age in SINGLES:
        one, two = histories(age)
        a, b = run(one, 800), run(two, 800)
        print(
            f"  {age:.0f} days: {1000 * two[1.0]:.3f} and {1000 * two[10.0]:.3f} mm  {1000 * a[0]:.2f}  {1000 * a[1]:.3f} {1000 * b[1]:.3f}  {1000 * a[2]:.3f} {1000 * b[2]:.3f}"
            f"  {100 * (b[2] - a[2]) / a[0]:+.3f} points  {b[2] / a[2] - 1:+.2%}"
        )


def curve():
    y, z = point([1, 1.5, 2, 3, 5, 10, 20, 30])
    print("days ago, yesterday, tomorrow, as shares of the water now")
    for row in zip((1, 1.5, 2, 3, 5, 10, 20, 30), y, z, strict=True):
        print("  {:4} {:.5f} {:.5f}".format(*row))
    for step in STEPS:
        ages = np.linspace(1, 30, round(29 / step) + 1)
        y, z = point(ages)
        at, lo, hi = width(y, z)
        i = (hi - lo).argmax()
        k = (z - np.interp(y, [y[-1], y[0]], [z[-1], z[0]])).argmax()
        w = (y[k] - y[-1]) / (y[0] - y[-1])
        print(
            f"  ages every {step}: widest {100 * (hi - lo)[i]:.5f} points, at yesterday {at[i]:.5f}; best guess {50 * (hi - lo)[i]:.5f}, {((hi - lo) / (hi + lo)).max():.2%} of tomorrow's drainage;"
            f" one storm {ages[k]:.3f} days ago against 1 and 30, {w:.3f} of the water from the late one"
        )
    a = run({ages[k]: DEPTH}, 800)
    water = DEPTH * left(ages[k]).item()
    two = {1.0: water * w / left(1).item(), 30.0: water * (1 - w) / left(30).item()}
    b = run(two, 800)
    print(f"  rained out day by day: 10 mm {ages[k]:.3f} days ago, or", ", ".join(f"{1000 * v:.2f} mm {d:.0f} ago" for d, v in two.items()), f"; yesterday {a[1] / a[0]:.5f} {b[1] / b[0]:.5f}, tomorrow {a[2] / a[0]:.5f} {b[2] / b[0]:.5f}")
    print(f"  by storage alone: tomorrow runs from {z.min():.5f} to {z.max():.5f}, {100 * np.ptp(z):.3f} points, best guess {50 * np.ptp(z):.3f}, {np.ptp(z) / (z.max() + z.min()):.1%} of tomorrow's")


def fresh():
    print("youngest storm allowed, days; widest gap in points; best guess's error, points and of tomorrow's; there: yesterday, lowest and highest tomorrow")
    for young in (1.0, 0.75, 0.5, 0.25, 0.1, 0.01, 0.0):
        y, z = point(np.union1d(np.linspace(young, 30, 6001), np.geomspace(max(young, 1e-6), 1, 800)))
        at, lo, hi = width(y, z)
        gap = hi - lo
        i = gap.argmax()
        print(f"  {young:5} {100 * gap[i]:7.3f} {50 * gap[i]:7.3f} {(gap / (hi + lo)).max():6.1%}   {at[i]:.4f} {lo[i]:.4f} {hi[i]:.4f}   storage alone {50 * np.ptp(z):.3f}")


    # The two ends of the widest gap: rain this minute and a day ago, or one old storm.
    y1, late = point(1.0)[0].item(), point(30.0)[0].item()
    w = late / y1
    a, b = run({1.0: DEPTH * w / left(1).item(), 0.0: DEPTH * (1 - w)}, 800), run({30.0: DEPTH / left(30).item()}, 800)
    print(f"  rained out: {1000 * DEPTH * w / left(1).item():.2f} mm a day ago and {1000 * DEPTH * (1 - w):.2f} just now, or {1000 * DEPTH / left(30).item():.0f} mm 30 days ago; yesterday {a[1] / a[0]:.4f} {b[1] / b[0]:.4f}, tomorrow {a[2] / a[0]:.4f} {b[2] / b[0]:.4f}")


def hills():
    print("other hills: one day in units of L^2 / D; slowest time days; widest gap in points, ages 1 to 30, both readings, then storage alone; then ages from 0")
    for pace in (0.001, 0.004, 0.01, 0.04, 0.1, 0.2, 0.4, 1.0, 2.0):
        row = []
        for young in (1.0, 0.0):
            y, z = point(np.union1d(np.linspace(young, 30, 3001), np.geomspace(max(young, 1e-6), 3, 600)), pace)
            _, lo, hi = width(y, z)
            row.append(f"{100 * (hi - lo).max():7.3f} {100 * np.ptp(z):7.3f}")
        print(f"  {pace:6} {1 / (RATE * pace):8.2f}  ", " | ".join(row))


if __name__ == "__main__":
    ways = {"checks": checks, "pairs": pairs, "curve": curve, "fresh": fresh, "hills": hills}
    for word in sys.argv[1:] or ways:
        ways[word]()
