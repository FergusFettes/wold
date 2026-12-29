"""The same showers on the same days, big ones before long droughts or small ones: does thin peat grow the same? Synthetic; see rain_order.yaml.

    uv run python experiments/groundwater/rain_order.py [orders|alone|swap|half|main]     all of them without a word

Hills, peat, drains and rule are those of rain_days.py. A shower is a wet day and its gap the dry days up to the next one. The last shower of a month, whose gap may run into the next, stays as drawn in every order.
"""

import sys
from itertools import product

import numpy as np
from empty_bog import HILLS, change, ground
from mound_slope import DAYS, FIRST, PET, engine, rains, rules, side_by_side, sky, stride
from rain_days import MARK, RULE, SEEDS, TABLE, THICK

from wold.engine.core import _full
from wold.history import peat

YEARS, SHARES, FINE = 90, (0.7, 0.5, 0.3), 8  # with 10 left out; share of days wet; steps in half a day
ORDERS = ("drawn", "big before long", "small before long", "long gaps early", "long gaps late")


def lots(share, seed):
    """Raw amounts by day, two months of 30.5 days to a row; the 31st day lies half in each. Every month has a wet day."""
    rng, n = np.random.default_rng(100 + seed), 6 * YEARS
    days = rng.random((n, 61)) < share
    days[np.arange(n), rng.integers(0, 30, n)] |= ~days[:, :30].any(1)
    days[np.arange(n), rng.integers(31, 61, n)] |= ~days[:, 31:].any(1)
    return days * rng.exponential(1.0, days.shape)


def put(mm, order):
    """The month's showers but its last in another order. The first two keep every date and change amounts; the last two keep each shower with its gap and change dates."""
    out = mm.copy()
    if order == "drawn":
        return out
    for row, new in zip(mm, out, strict=True):
        for a, b in ((0, 31), (31, 61)):
            at = a + np.flatnonzero(row[a:b])
            if at.size < 3:
                continue
            gaps, size = np.diff(at) - 1, row[at[:-1]]
            if order.endswith("before long"):
                rank = np.argsort(gaps, kind="stable")  # shortest first; of equal gaps, the earlier
                by = np.sort(size) if order.startswith("big") else np.sort(size)[::-1]
                new[at[:-1][rank]] = by
            else:
                rank = np.argsort(-gaps if order.endswith("early") else gaps, kind="stable")
                new[at[:-1]] = 0
                new[at[0] + np.r_[0, np.cumsum(gaps[rank] + 1)[:-1]]] = size[rank]
    return out


def shares_of(mm, fine=FINE):
    """What `stride` takes: even steps, and the share of each month's rain in each."""
    by = np.repeat(mm.ravel(), 2 * fine).reshape(12 * YEARS, -1)
    return np.full(61 * fine, 1 / (61 * fine)), by / by.sum(1, keepdims=True)


def water(hill, seed, how, table=TABLE):
    e = engine(ground(hill, THICK, table))
    out, _, lost = stride(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, rains(hill[0], seed, YEARS).ravel(), PET, *sky(e), *how, THICK)
    assert abs(lost) < 1e-7
    return out[:, 12 * FIRST :].reshape(len(out), -1, 12)


def by_bucket(hill, seed, mm):
    """Share of time a bucket is empty by hand, sum of [g - min(P, C) / E]+, each shower alone; and the gaps and wet days of each month, which all orders share."""
    e = engine(ground(hill, THICK, TABLE))
    c = _full(e._base[0, 0], e._held_yield[0, 0], e._loose[0, 0])
    pr = rains(hill[0], seed, YEARS).ravel()
    half = np.repeat(mm.ravel(), 2).reshape(12 * YEARS, 61)
    real = (half / half.sum(1, keepdims=True) * pr[:, None]).reshape(-1, 2).sum(1)
    at = np.flatnonzero(real)
    gap = np.diff(np.r_[at, real.size]) - 1
    month = np.minimum((at / DAYS).astype(int) % 12, 11)
    lasts = np.minimum(real[at], c) / (PET[month] * e._open.item() / DAYS)
    kept = at >= 366 * FIRST
    return np.maximum(gap - lasts, 0)[kept].sum() / (366 * (YEARS - FIRST))


def grew(v, way=RULE):
    return 1000 * np.array(change(v, THICK, way))


def orders():
    print("80 years x 4 histories. Share of days wet, hill; for each order: growth mm a year, its change from the drawn = by litter, by old peat; % of time empty, and by the bucket; mm a year sideways. Then the least worst miss of any rule on rain, wet days and gaps: half the spread, means of the histories and worst history")
    for share in SHARES:
        raw = {s: lots(share, s) for s in SEEDS}
        laid = {(o, s): put(raw[s], o) for o in ORDERS for s in SEEDS}
        for s in SEEDS:  # the same amounts, days wet and gaps in every month
            for o in ORDERS[1:]:
                a, b = raw[s], laid[(o, s)]
                for x, y in ((a[:, :31], b[:, :31]), (a[:, 31:], b[:, 31:])):
                    assert np.array_equal(np.sort(x), np.sort(y))
                if o.endswith("long"):
                    assert np.array_equal(a > 0, b > 0)
                assert np.array_equal(np.sort(np.diff(np.flatnonzero(a))), np.sort(np.diff(np.flatnonzero(b))))
        gaps = np.concatenate([np.diff(np.flatnonzero(raw[s])) - 1 for s in SEEDS])
        print(f"  {share} wet; gaps over 5, 10, 20 days in a year: " + ", ".join(f"{(gaps > g).sum() / (4 * YEARS):.2f}" for g in (5, 10, 20)))
        for h in HILLS:
            keys = [(o, s) for o in ORDERS for s in SEEDS]
            got = dict(zip(keys, side_by_side(lambda k, h=h, laid=laid: water(h, k[1], shares_of(laid[k])), keys), strict=True))
            g = {k: grew(v) for k, v in got.items()}
            print("   hill", *h)
            for o in ORDERS:
                m, base = (np.mean([g[(x, s)] for s in SEEDS], 0) for x in (o, "drawn"))
                d = m - base
                empty, hand = np.mean([got[(o, s)][8].mean() for s in SEEDS]), np.mean([by_bucket(h, s, laid[(o, s)]) for s in SEEDS])
                print(f"      {o:18} {m[2]:+.4f}  {d[2]:+.4f} = {d[0]:+.4f} {d[1]:+.4f}   {100 * empty:6.2f} {100 * hand:6.2f}   {np.mean([got[(o, s)][5].sum(1).mean() for s in SEEDS]):.1f}")
            for name, some in (("amounts moved", ORDERS[:3]), ("dates moved", (ORDERS[0], *ORDERS[3:])), ("all", ORDERS)):
                each = np.array([[g[(o, s)][2] for o in some] for s in SEEDS])
                mean = np.ptp(each.mean(0)) / 2
                print(f"      least worst miss, {name:14} {mean:.4f} {'passes' if mean <= MARK else 'FAILS'}  {np.ptp(each, axis=1).max() / 2:.4f}")
            yearly = [np.array([grew(got[(o, s)][:, [y]])[2] for s in SEEDS for y in range(YEARS - FIRST)]) for o in ORDERS[1:3]]
            print(f"      big less small, single years: {100 * np.mean(np.abs(yearly[0] - yearly[1]) / 2 <= MARK):.0f} % within the mark; big grows more in {100 * np.mean(yearly[0] > yearly[1] + 1e-9):.0f} %, less in {100 * np.mean(yearly[0] < yearly[1] - 1e-9):.0f} %")


def story(hill, month, rain, start):
    """Days the store is empty through `rain`, mm a day, after it was filled ("full") or left to dry 100 days ("dry"); and water left at the end, mm."""
    e = engine(ground(hill, THICK, TABLE))
    n, fine = len(rain), 8
    wait = 0 if start == "full" else int(np.ceil(100 / n))
    falls = np.zeros((wait + 2, n * fine))
    falls[0, -1 if start == "full" else 0] = 400.0
    falls[-1] = np.repeat(np.asarray(rain, float), fine) / fine
    parts = np.full(n * fine, 1 / fine / DAYS)
    m = wait + 2
    out, _, lost = stride(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, np.ones(m), np.full(12, PET[month]), np.zeros(12), np.full(12, 99.0), parts, falls, THICK)
    assert abs(lost + falls.sum() - m) < 1e-7  # `stride` books 1 mm a month here, and `falls` brings what it says
    return out[8, -1] * DAYS


def alone():
    e = engine(ground(HILLS[0], THICK, TABLE))
    c = _full(e._base[0, 0], e._held_yield[0, 0], e._loose[0, 0])
    sizes = (2, 5, 10, 20, 40, 80, 120, 160, 240)
    print(f"one shower and 120 days without: days with water in the store; mm of the shower {sizes}. By hand min(P, C) / E with C {c:.0f} mm; then the hills, bog dried 100 days before, and bog full before")
    for month, name in ((6, "July"), (8, "September")):
        demand = PET[month] * e._open.item() / DAYS
        print(f"  {name:9} by hand      ", " ".join(f"{min(p, c) / demand:6.1f}" for p in sizes))
        for h in HILLS:
            for start in ("dry", "full"):
                print(f"    {h[0]:5.0f} {h[1]:4} {h[2]:4.0f} {start:5}", " ".join(f"{121 - story(h, month, np.r_[p, np.zeros(120)], start):6.1f}" for p in sizes))


def swap():
    """Two showers, two gaps: is the store empty for longer with the big one before the long gap?"""
    sizes, gaps = (5, 10, 20, 40, 80), (2, 5, 10, 20, 40)
    cases = [(a, b, x, y, late) for a, b in product(sizes, sizes) if a < b for x, y in product(gaps, gaps) if x < y for late in (False, True)]
    by_hand, worst = 0, 0
    for a, b, x, y, _ in cases:
        for c, e in ((68.0, 2.5), (68.0, 0.5), (30.0, 4.0)):
            f = lambda p, g, c=c, e=e: max(g - min(p, c) / e, 0)  # noqa: E731
            d = f(b, y) + f(a, x) - f(a, y) - f(b, x)
            by_hand += d > 1e-9
            worst = min(worst, d)
    print(f"by hand, {3 * len(cases)} exchanges: big before long is empty for longer in {by_hand}; most it saves {-worst:.1f} days")
    print("in the engine, July and September: hill, start, the long gap first or last; of the cases, % where big before long is empty for less, the same, longer; most saved and most lost, days, and where the last")
    for h in HILLS:
        for start in ("dry", "full"):
            for late in (False, True):
                some = [(m, c) for m in (6, 8) for c in cases if c[4] == late]

                def both(k, h=h, start=start, late=late):
                    m, (a, b, x, y, _) = k
                    g = (x, y) if late else (y, x)
                    told = [story(h, m, np.r_[p[0], np.zeros(g[0]), p[1], np.zeros(g[1])], start) for p in ((a, b), (b, a))]
                    return (told[0] - told[1]) if late else (told[1] - told[0])

                d = np.array(side_by_side(both, some))
                i = d.argmax()
                print(f"  {h[0]:5.0f} {h[1]:4} {h[2]:4.0f} {start:5} {'last ' if late else 'first'}  {100 * np.mean(d < -0.01):3.0f} {100 * np.mean(np.abs(d) <= 0.01):3.0f} {100 * np.mean(d > 0.01):3.0f}   {-d.min():5.1f} {max(d.max(), 0):5.1f}  {some[i] if d[i] > 0.01 else ''}")


def half():
    print("steps of 1/4, 1/8, 1/16 day, half the days wet, history 0: growth mm a year; big less small; % empty with small before long; mm a year over the surface")
    for h in HILLS:
        row = []
        for fine in (2, 4, 8):
            a, b = (water(h, 0, shares_of(put(lots(0.5, 0), o), fine)) for o in ORDERS[1:3])
            row.append((grew(a)[2], grew(a)[2] - grew(b)[2], 100 * b[8].mean(), a[6].sum(1).mean()))
            x = grew(a)
            assert abs(x[0] + x[1] - x[2]) < 1e-9
        print("  ", *h, "  ", " | ".join(" ".join(f"{v:+.4f}" for v in r) for r in row))


def main():
    """origin/main's `bound_peat`: litter's way by the month, and old peat rots as in air through every month whose mean depth, as told, is under the floor."""
    print("the rule of origin/main at db83385, months counted whole, beside the share of time: half the days wet or even rain, table at 5 and 10 m: % of time empty; % of months counted; growth mm a year by the share of time and by whole months. Mean of the histories")
    floor = max(THICK, peat.LITTER_M)
    even = np.full(488, 1 / 488)
    for h in HILLS:
        for name in ("even", "lots"):
            for table in (5.0, 10.0):
                got = side_by_side(lambda s, h=h, name=name, table=table: water(h, s, (even, even[None]) if name == "even" else shares_of(lots(0.5, s)), table), SEEDS)
                rows = []
                for v in got:
                    count = (v[1] > floor).mean()
                    way = np.minimum(v[1], floor).mean(-1)
                    after = peat.thicken(np.full(1, THICK), way[:, None], np.full(1, 8.0), 1, rot=np.full((len(way), 1), count * peat.OXIC + (1 - count) * peat.ROT))[0]
                    rows.append((100 * v[8].mean(), 100 * count, grew(v)[2], 1000 * (after - THICK)))
                print("  ", *h, name, f"{table:.0f} m  ", " ".join(f"{x:+.3f}" for x in np.mean(rows, 0)))


if __name__ == "__main__":
    ways = {"orders": orders, "alone": alone, "swap": swap, "half": half, "main": main}
    for word in sys.argv[1:] or ways:
        ways[word]()
