"""Skip the quiet days: showers put down at a stroke, and long steps between them. Does thin peat keep its time? Synthetic; see rain_events.yaml.

    uv run python experiments/groundwater/rain_events.py [stroke|survive|same|events|signs|hard|years|half]     all of them without a word

Hills, histories, orders and rule are those of rain_order.py. A month's end always ends a step, for its rain and demand are its own.
"""

import sys
import time
from functools import cache

import numpy as np
from empty_bog import HILLS, change, ground
from mound_slope import DAYS, FIRST, PET, engine, rains, rules, side_by_side, sky, stride
from rain_days import MARK, RULE, SEEDS, TABLE, THICK
from rain_order import ORDERS, SHARES, YEARS, lots, put, shares_of

from wold.engine.core import SHED_MM, _depth, _full, _shed

BIG, SMALL = ORDERS[1:3]
MONTHS = 12 * YEARS


@cache
def showers(share, seed, order):
    """For each month its showers, (start day, days long, share of the month's rain). The 31st day of a pair is half in each."""
    out = []
    for row in put(lots(share, seed), order):
        first = [(d, 1.0 if d < 30 else 0.5, row[d] * (1 if d < 30 else 0.5)) for d in range(31) if row[d] > 0]
        second = [(max(d - 30.5, 0.0), 1.0 if d > 30 else 0.5, row[d] * (1 if d > 30 else 0.5)) for d in range(30, 61) if row[d] > 0]
        for some in (first, second):
            total = sum(s[2] for s in some)
            out.append([(a, n, v / total) for a, n, v in some])
    return out


def cut(gap, longest, first):
    """A quiet spell in steps of up to `longest` days; with `first`, that long after the last shower and each twice the one before."""
    if gap <= 1e-12:
        return []
    if not first:
        n = max(int(np.ceil(gap / longest - 1e-9)), 1)
        return [gap / n] * n
    steps, left, h = [], gap, first
    while left > 1e-9:
        h1 = min(h, longest)
        if left < 1.5 * h1:
            h1 = left
        steps.append(h1)
        left -= h1
        h *= 2
    return steps


def calendar(share, seed, order, strokes, longest=np.inf, first=0.0):
    """Steps and rain by month. `strokes` 0: a step for each shower with its rain even through it. Else so many deposits at a stroke, each at the middle of its part."""
    rows = []
    for month in showers(share, seed, order):
        steps, now = [], 0.0
        for a, n, v in month:
            if strokes == 0:
                steps += [(h, 0.0) for h in cut(a - now, longest, first)]
                steps += [(h, v * h / n) for h in cut(n, longest, 0.0)]
                now = a + n
            else:
                for i in range(strokes):
                    at = a + n * (i + 0.5) / strokes
                    steps += [(h, 0.0) for h in cut(at - now, longest, first)]
                    steps.append((0.0, v / strokes))
                    now = at
        steps += [(h, 0.0) for h in cut(DAYS - now, longest, first)]
        rows.append(steps)
    most = max(map(len, rows))
    parts, falls = np.zeros((MONTHS, most)), np.zeros((MONTHS, most))
    for m, steps in enumerate(rows):
        parts[m, : len(steps)], falls[m, : len(steps)] = np.array(steps).T
    assert np.abs(parts.sum(1) - DAYS).max() < 1e-9 and np.abs(falls.sum(1) - 1).max() < 1e-12
    return parts / DAYS, falls


def water(hill, seed, how):
    e = engine(ground(hill, THICK, TABLE))
    out, _, lost = stride(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, rains(hill[0], seed, YEARS).ravel(), PET, *sky(e), *how, THICK)
    assert abs(lost) < 1e-7
    return out[:, 12 * FIRST :].reshape(len(out), -1, 12)


def grew(v):
    g = 1000 * np.array(change(v, THICK, RULE))
    assert abs(g[0] + g[1] - g[2]) < 1e-9
    return g


def stroke():
    print("linear store, drained at k S: what is left at the shower's end, even shower over a stroke at the middle of each of n parts: k T; n 1, 2, 4 by hand, 2 sinh(kT/2n) / (kT/n); stepped; 1 + (kT)^2 / 24")
    for kt in (0.1, 0.3, 1.0, 3.0):
        hand = [2 * np.sinh(kt / 2 / n) / (kt / n) for n in (1, 2, 4)]
        s, m = 0.0, 100000
        for _ in range(m):
            s = s * np.exp(-kt / m) + 1 / m * np.exp(-kt / m / 2)
        stepped = [s / sum(np.exp(-kt * (1 - (i + 0.5) / n)) / n for i in range(n)) for n in (1, 2, 4)]
        print(f"  {kt}  ", " ".join(f"{v:.5f}" for v in hand), "  ", " ".join(f"{v:.5f}" for v in stepped), f"  {1 + kt**2 / 24:.5f}")
    print("the bog's own k, a day, as d(shed) / d(water), by mm short of full, and (k 1 day)^2 / 24 in %")
    for h in HILLS:
        e = engine(ground(h, THICK, TABLE))
        base, sy, loose, fall, seep = (x[0, 0] for x in (e._base, e._held_yield, e._loose, e._fall, e._seep))
        full = _full(base, sy, loose)
        row = []
        for short in (0, 5, 10, 20, 30, 40, 60):
            a, b = ((_shed(full - short - d, 1e-5, base, sy, loose, fall) / 1e-5 + (full - short - d) / seep) for d in (0.0, 0.1))
            k = (a - b) / 0.1
            row.append(f"{short} ({_depth(full - short, base, sy, loose):.2f} m) {k:.3f} {100 * k * k / 24:.2f}")
        print("  ", *h, "; ".join(row))


def survive():
    """One shower on bog that was filled and then left some days. Water left a day after the shower's end, by a stroke less by an even shower in 64 steps."""
    print("July; days dry before; soil's lack and the store's water, mm; then for showers of 5, 20, 40, 80 mm: water kept of the shower a day after, mm, even; by one stroke less even; over the surface, even and stroke; by the shower in one step less even")
    for h in HILLS[1:]:
        e = engine(ground(h, THICK, TABLE))
        cap = e.cap[..., 0, 0].item()
        for wait in (0, 1, 3, 10, 30, 60):

            def run(p, way, h=h, wait=wait, e=e):
                # filled over a day; the wait; the shower; the day after
                n = 128
                rows = [([1 / n] * n, [400 / n] * n), ([max(wait, 1e-9) / 4 / max(wait, 1)] * (4 * max(wait, 1)), [0.0] * (4 * max(wait, 1)))]
                rows.append({"even": ([1 / 64] * 64, [p / 64] * 64), "stroke": ([1 / 128] * 64 + [0.0] + [1 / 128] * 64, [0.0] * 64 + [p] + [0.0] * 64), "step": ([1.0], [p])}[way])
                rows.append(([1 / 64] * 64, [0.0] * 64))
                most = max(len(a) for a, _ in rows)
                parts, falls = (np.array([x[i] + [0.0] * (most - len(x[i])) for x in rows]) for i in (0, 1))
                out, _, _ = stride(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, np.ones(4), np.full(12, PET[6]), np.zeros(12), np.full(12, 99.0), parts / DAYS, falls, THICK)
                return out

            dry = run(0.0, "even")
            row = []
            for p in (5.0, 20.0, 40.0, 80.0):
                got = {w: run(p, w) for w in ("even", "stroke", "step")}
                kept = {w: p - (v - dry)[5:8, 2:].sum() for w, v in got.items()}
                row.append(f"{kept['even']:5.1f} {kept['stroke'] - kept['even']:+6.2f} {got['even'][6, 2]:4.1f} {got['stroke'][6, 2]:4.1f} {kept['step'] - kept['even']:+6.2f}")
            print("  ", *h, f"{wait:3} d  {cap - dry[11, 1]:5.1f} {dry[10, 1]:5.1f}  ", " | ".join(row))


def same():
    share, seed = 0.5, 0
    a = water(HILLS[2], seed, shares_of(put(lots(share, seed), BIG), 1))
    b = water(HILLS[2], seed, calendar(share, seed, BIG, 0, 0.5))
    print(f"this calendar in half days, which are even over a month, against rain_order's: {np.abs(a - b).max():.0e}")


# name: strokes a shower (0: even through its steps), longest step in days, first step after a shower
WAYS = {
    "quarter day": (0, 0.25, 0),
    "one and one": (0, np.inf, 0),
    "1 stroke, one step": (1, np.inf, 0),
    "1 stroke, 4 d": (1, 4, 0),
    "1 stroke, 2 d": (1, 2, 0),
    "1 stroke, 1 d": (1, 1, 0),
    "1 stroke, 1/2 d": (1, 0.5, 0),
    "1 stroke, 1/4 d": (1, 0.25, 0),
    "1 stroke, 1/16 d": (1, 1 / 16, 0),
    "2 strokes, one step": (2, np.inf, 0),
    "2 strokes, 1/16 d": (2, 1 / 16, 0),
    "4 strokes, one step": (4, np.inf, 0),
    "4 strokes, 1/16 d": (4, 1 / 16, 0),
    "1, doubling to 2 d": (1, 2, 1 / 8),
    "even, 1 d": (0, 1, 0),
    "even, 1/2 d": (0, 0.5, 0),
}
TRUTH = (0, 1 / 16, 0)


@cache
def runs(way, shares=SHARES):
    """Growth and share empty, (hills, keys), steps a month and moves of shed water a month, and seconds of stepping."""
    keys = [(s, o, i) for s in shares for o in (BIG, SMALL) for i in SEEDS]
    how = {k: calendar(k[0], k[2], k[1], *way) for k in keys}
    water(HILLS[0], 0, how[keys[0]])
    began = time.perf_counter()
    got = side_by_side(lambda j: water(HILLS[j[0]], j[1][2], how[j[1]]), [(i, k) for i in range(3) for k in keys])
    took = time.perf_counter() - began
    steps = np.mean([((p > 0) | (f > 0)).sum(1).mean() for p, f in how.values()])
    moves = steps + np.mean([v[5].mean() for v in got]) / SHED_MM
    table = np.array([[*grew(v), 100 * v[8].mean(), v[6].sum(1).mean()] for v in got]).reshape(3, len(keys), 5)
    yearly = np.array([[1000 * change(v[:, [y]], THICK, RULE)[2] for y in range(YEARS - FIRST)] for v in got]).reshape(3, len(keys), -1)
    return table, yearly, steps, moves, took


def events():
    print(f"against even showers in steps of 1/16 day, 72 runs of 80 years (3 hills, 3 shares wet, 2 orders, 4 histories) and their 18 means over histories: worst miss of growth, mm a year, of runs, of means; runs within {MARK}; by litter and by old peat at worst; worst miss of the time empty, points of %, and mean; runs and means whose sign differs; miss of big less small at worst; steps a month; steps and moves of shed water at most; seconds; mm a year over the surface at most")
    truth = runs(TRUTH)[0]
    far = truth.reshape(3, 3, 2, 4, 5).mean(3)
    print("  the truth: growth, big and small before long, by hill and 0.7, 0.5, 0.3 wet: " + "; ".join(" ".join(f"{far[h, s, 0, 2]:+.3f} {far[h, s, 1, 2]:+.3f}" for s in range(3)) for h in range(3)) + f"; steps a month {runs(TRUTH)[2]:.0f}, {runs(TRUTH)[4]:.1f} s")
    for name, way in WAYS.items():
        got, _, steps, moves, took = runs(way)
        d = got - truth
        mean = got.reshape(3, 3, 2, 4, 5).mean(3)
        dm = mean - far
        gap = np.abs((dm[:, :, 0] - dm[:, :, 1])[..., 2]).max()
        print(
            f"  {name:20} {np.abs(d[..., 2]).max():.4f} {np.abs(dm[..., 2]).max():.4f} {(np.abs(d[..., 2]) <= MARK).sum():3}  {np.abs(d[..., 0]).max():.4f} {np.abs(d[..., 1]).max():.4f}"
            f"   {np.abs(d[..., 3]).max():.2f} {d[..., 3].mean():+.3f}   {((got[..., 2] < 0) != (truth[..., 2] < 0)).sum():2} {((mean[..., 2] < 0) != (far[..., 2] < 0)).sum():2}  {gap:.4f}   {steps:6.1f} {moves:6.1f} {took:5.2f}  {got[..., 4].max():.1f}"
        )


def signs():
    """The turns from growth to loss that the order alone brings, and the runs a way of stepping gets on the wrong side of nought."""
    truth = runs(TRUTH)[0][..., 2]
    big, small = truth.reshape(3, 3, 2, 4).transpose(2, 0, 1, 3)
    turned = (big > 0) & (small < 0)
    print(f"runs in which big before long grows and small before long loses: {turned.sum()} of {turned.size}, by hill and share wet {turned.sum(-1).tolist()}. For each way: those kept, others made; then the true growth, mm, of every run whose sign it changes")
    for name, way in WAYS.items():
        got = runs(way)[0][..., 2]
        a, b = got.reshape(3, 3, 2, 4).transpose(2, 0, 1, 3)
        mine = (a > 0) & (b < 0)
        print(f"  {name:20} {(mine & turned).sum():2} {(mine & ~turned).sum():2}  ", " ".join(f"{v:+.4f}" for v in truth[(got < 0) != (truth < 0)]))


def hard():
    print("far drier than what the ways were compared on, 0.1 and 0.2 of days wet: worst miss of growth over 48 runs, mm a year; runs within the mark; worst miss of the time empty, points of %; signs changed; steps a month; mm a year over the surface at most, true and by this way")
    shares = (0.2, 0.1)
    truth = runs(TRUTH, shares)[0]
    print(f"  growth from {truth[..., 2].min():+.3f} to {truth[..., 2].max():+.3f}, empty up to {truth[..., 3].max():.1f} %")
    for name in ("quarter day", "one and one", "1 stroke, one step", "1 stroke, 4 d", "1 stroke, 2 d", "1 stroke, 1 d", "1 stroke, 1/16 d", "2 strokes, 1/16 d", "even, 1 d", "even, 1/2 d"):
        got, _, steps, *_ = runs(WAYS[name], shares)
        d = np.abs(got - truth)
        print(f"  {name:20} {d[..., 2].max():.4f} {(d[..., 2] <= MARK).sum():2}  {d[..., 3].max():.2f}  {((got[..., 2] < 0) != (truth[..., 2] < 0)).sum()}  {steps:6.1f}  {truth[..., 4].max():.1f} {got[..., 4].max():.1f}")


def years():
    print("single years: % within the mark, worst miss mm, % whose sign differs, of which with a true growth over 0.01 mm from nought")
    truth = runs(TRUTH)[1]
    for name, way in WAYS.items():
        got = runs(way)[1]
        turned = (got < 0) != (truth < 0)
        print(f"  {name:20} {100 * np.mean(np.abs(got - truth) <= MARK):5.1f} {np.abs(got - truth).max():.3f} {100 * turned.mean():.2f} {100 * (turned & (np.abs(truth) > 0.01)).mean():.2f}")


def half():
    print("even showers in steps of 1/4, 1/8, 1/16, 1/32 day: worst of the 72 runs from the last, growth mm, % empty")
    last = runs((0, 1 / 32, 0))[0]
    for n in (4, 8, 16):
        d = np.abs(runs((0, 1 / n, 0))[0] - last)
        print(f"  1/{n:2}  {d[..., 2].max():.4f} {d[..., 3].max():.4f}")


if __name__ == "__main__":
    ways = {"stroke": stroke, "survive": survive, "same": same, "events": events, "signs": signs, "hard": hard, "years": years, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
