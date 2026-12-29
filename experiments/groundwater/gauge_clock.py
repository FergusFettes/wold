"""How finely must rain be timed to tell tomorrow's drainage within 5 % of itself? Synthetic; see gauge_clock.yaml.

    uv run python experiments/groundwater/gauge_clock.py [checks|widths|law|split|graded|record]     all of them without a word
"""

import sys

import numpy as np
from rain_memory import PACE, left, run
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

HOURS = (24, 12, 6, 3, 1)
MARK = 0.05
OLDEST = 30.0
FRESH = 2 * np.sqrt(PACE / np.pi)  # share of fresh rain lost by age t is this times sqrt(t)


def seen(age):
    """Per metre of rain: water now, yesterday's drainage, tomorrow's."""
    now = left(age)
    return now, left(np.maximum(age - 1, 0)) - now, now - left(age + 1)


def even(width):
    """Bucket edges over the last day, days ago."""
    return np.linspace(0, 1, round(1 / width) + 1)


def split(width, parts):
    """The same with the newest bucket cut in equal parts."""
    return np.union1d(np.linspace(0, width, parts + 1), even(width))


def storms(edges, fine, old=True):
    """Ages and the bucket each is written in, -1 for none. A storm on an edge may be written on either side."""
    age, name = [], []
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        # Crowded towards the young end, where the loss goes as the square root of age.
        n = max(4, int(np.ceil(60 * fine * (np.sqrt(b) - np.sqrt(a)))))
        age.append(np.linspace(np.sqrt(a), np.sqrt(b), n + 1) ** 2)
        name.append(np.full(n + 1, j))
    if old is True:
        old = np.r_[np.linspace(1, 4, 60 * fine + 1), np.linspace(4, OLDEST, 52 * fine + 1)[1:]]
    if old is not None:
        age.append(np.asarray(old, float))
        name.append(np.full(age[-1].size, -1))
    return np.concatenate(age), np.concatenate(name)


def worst(edges, fine=4, old=True, water=True, yesterday=True, unread=(), full=False):
    """Largest ratio of two tomorrows with every reading the same, as the best guess's error, share of the outflow.

    The programme: storms u and v, nonnegative; the readings of u - v nought; v's tomorrow one; u's as large as can be.
    """
    age, name = storms(edges, fine, old)
    now, gone, soon = seen(age)
    # Written per metre of tomorrow's drainage, so that every column is of one size.
    in_book = np.flatnonzero((name >= 0) & ~np.isin(name, list(unread)))
    book = csr_matrix((1 / soon[in_book], (name[in_book], in_book)), shape=(edges.size - 1, age.size))
    a = vstack([csr_matrix((r / soon)[None]) for r, keep in ((now, water), (gone, yesterday)) if keep] + [book]).tocsr()
    n = age.size
    top = hstack([a, -a])
    norm = csr_matrix(np.r_[np.zeros(n), np.ones(n)][None])
    got = linprog(-np.r_[np.ones(n), np.zeros(n)], A_eq=vstack([top, norm]).tocsr(), b_eq=np.r_[np.zeros(a.shape[0]), 1], method="highs", options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    if got.status == 3:  # no bound: the readings leave tomorrow free
        return 1.0
    assert got.success, got.message
    ratio = -got.fun
    error = (ratio - 1) / (ratio + 1)
    if not full:
        return error
    return error, age, name, got.x[:n] / soon, got.x[n:] / soon, -got.eqlin.marginals[:-1]


def rule_error(edges, price, fine):
    """The programme's prices are a linear forecast. Its error on ages it was not made on bounds the worst from above."""
    age, name = storms(edges, fine)
    now, gone, soon = seen(age)
    said = (price[0] * now + price[1] * gone + np.where(name >= 0, np.r_[price[2:], 0][name], 0)) / soon
    return (said.max() - said.min()) / (said.max() + said.min())


def show(age, name, rain, edges, unit):
    return ", ".join(f"{1000 * unit * r:.2f} mm {24 * a:.4g} h ago" if j >= 0 else f"{1000 * unit * r:.2f} mm {a:.3g} d ago" for a, j, r in zip(age, name, rain, strict=True) if r > 1e-7 * rain.max())


def checks():
    print("bucket h: ages as they are, spacing halved, halved again; the rule made on the first, tried on 16 times finer")
    for h in HOURS:
        edges = even(h / 24)
        error, *_, price = worst(edges, 4, full=True)
        print(f"  {h:3}  {error:.6f} {worst(edges, 8):.6f} {worst(edges, 16):.6f}   {rule_error(edges, price, 64):.6f}")
    print("the worst pairs rained out through the library: cells; water, yesterday, tomorrow told apart by; budget; lowest head; best guess's error")
    for h in HOURS:
        edges = even(h / 24)
        error, age, name, u, v, _ = worst(edges, full=True)
        keep = [x > 1e-9 * x.max() for x in (u, v)]
        books = [np.bincount(name[k & (name >= 0)], x[k & (name >= 0)], minlength=edges.size - 1) for k, x in zip(keep, (u, v), strict=True)]
        for n in (200, 400, 800):
            out = []
            for k, x in zip(keep, (u, v), strict=True):
                falls = {}
                for a, r in zip(age[k], x[k], strict=True):
                    falls[a.item()] = falls.get(a.item(), 0.0) + 0.01 * r.item()
                out.append(run(falls, n))
            a, b = out
            print(
                f"  {h:3} {n:4}  {a[0] / b[0] - 1:+.1e} {a[1] / b[1] - 1:+.1e} {a[2] / b[2]:.6f}  {max(a[3], b[3]):.1e} {min(a[4], b[4]):.1e}  {(a[2] - b[2]) / (a[2] + b[2]):.6f} for {error:.6f};"
                f" gauge apart by {np.abs(books[0] - books[1]).max() / max(books[0].max(), 1e-30):.0e}"
            )


def widths():
    print("bucket h; best guess's error, % of tomorrow's drainage; without yesterday; without storage; gauge alone, 100 being no bound; the worst pair at the scale of 10 mm in all in the first")
    for h in HOURS:
        edges = even(h / 24)
        error, age, name, u, v, price = worst(edges, full=True)
        unit = 0.01 / u.sum()
        print(f"  {h:3} {100 * error:7.2f} {100 * worst(edges, yesterday=False):7.2f} {100 * worst(edges, water=False):7.2f} {100 * worst(edges, water=False, yesterday=False):7.2f}")
        print("       more:", show(age, name, u, edges, unit))
        print("       less:", show(age, name, v, edges, unit))
    none = np.array([0.0, 1.0])
    print(f"  no gauge {100 * worst(none, unread=(0,)):.2f}; no rain in the last day {100 * worst(np.array([0.0, 0.0])[:1]):.2f}")
    print("6 h gauge read in part: newest bucket alone, timed to a minute; the three older alone; all four; newest to a minute and the rest in 6 h")
    parts = split(0.25, 360)
    print("  ", " ".join(f"{100 * x:.2f}" for x in (worst(parts, unread=range(360, 363)), worst(even(0.25), unread=(0,)), worst(even(0.25)), worst(parts))))
    lo = next(n for n in range(24, 400) if worst(even(1 / n), 2) <= MARK)
    print(f"even buckets first pass at {lo} a day, {1440 / lo:.1f} minutes: {100 * worst(even(1 / lo)):.3f}, one fewer {100 * worst(even(1 / (lo - 1))):.3f}")


def law():
    y, z = (np.divide(q, seen(np.array([1.0, OLDEST]))[0]) for q in seen(np.array([1.0, OLDEST]))[1:])
    slope = (z[0] - z[1]) / (y[0] - y[1])
    base = z[1] - slope * y[1]
    lead = FRESH * (1 + slope - base) / (2 * FRESH)
    print(f"older storms 1 and 30 days old: tomorrow = {base:.5f} water + {slope:.5f} yesterday. Error nears {lead:.4f} sqrt(width in days)")
    print("width min; error % with those two alone, over the law, power of width since the last; with storms of every age from 1 to 30 days")
    last = None
    for n in (1, 2, 4, 8, 24, 96, 384, 1536, 6144, 24576):
        edges = np.r_[0, 1 / n] if n > 96 else even(1 / n)  # the newest bucket alone rules once buckets are short
        two, every = worst(edges, 8, old=(1.0, OLDEST)), worst(edges, 8)
        power = "" if last is None else f"{np.log(last[1] / two) / np.log(n / last[0]):.3f}"
        print(f"  {1440 / n:8.3f} {100 * two:8.4f} {two / (lead * np.sqrt(1 / n)):.4f} {power:6} {100 * every:8.4f}")
        last = n, two


def shortcut():
    print("buckets of h, the newest cut in equal parts: parts that pass, their minutes, readings a day; error %; error % if the newest were timed exactly")
    for h in (24, 12, 6, 3, 1):
        exact = worst(split(h / 24, 1500 if h > 6 else 60 * h), 2)
        line = f"  {h:3}  exact {100 * exact:7.3f}"
        if exact < MARK:
            k = next(k for k in range(1, 2000) if worst(split(h / 24, k), 2) <= MARK)
            line += f"  {k} parts of {60 * h / k:.1f} min, {k + 24 // h - 1} readings, {100 * worst(split(h / 24, k)):.3f}"
        print(line)


def graded():
    """Fewest buckets of any widths. For given prices of water and yesterday each bucket is stretched as far as one price for its rain allows."""
    age = np.linspace(0, 1, 2001) ** 2
    now, gone, soon = seen(age)
    old, _ = storms(np.array([0.0]), 16)
    o_now, o_gone, o_soon = seen(old)

    def cuts(p, q, mark):
        base = p * now + q * gone
        low, high = (1 - mark) * soon - base, (1 + mark) * soon - base
        out, i = [0.0], 0
        while i < age.size - 1:
            fits = np.maximum.accumulate(low[i:]) <= np.minimum.accumulate(high[i:])
            j = i + (fits.size if fits.all() else fits.argmin()) - 1
            if j == i:
                return None
            out.append(age[j])
            i = j
        return out

    print("fewest buckets of any widths, by the error allowed: prices of water and yesterday; edges h; the programme's error %")
    for mark in (0.045, 0.05, 0.06, 0.08, 0.10):
        best = None
        for q in np.linspace(-0.1, 0.6, 351):
            lo, hi = (((1 - mark) * o_soon - q * o_gone) / o_now).max(), (((1 + mark) * o_soon - q * o_gone) / o_now).min()
            for p in np.linspace(lo, hi, 41) if lo <= hi else ():
                got = cuts(p, q, mark)
                if got and (best is None or len(got) < len(best[0])):
                    best = got, p, q
        edges = np.array(best[0])
        print(f"  {100 * mark:4.1f} %: {edges.size - 1} buckets, {best[1]:.4f} {best[2]:.4f} ", " ".join(f"{24 * e:.2f}" for e in edges), f"  {100 * worst(edges, 16):.3f}")


def record():
    print("the gauge kept for all 30 days, older storms written too: bucket h; error %; ages halved; without storage and yesterday")
    for h in HOURS:
        edges = np.linspace(0, OLDEST, round(OLDEST * 24 / h) + 1)
        print(f"  {h:3} {100 * worst(edges, 1, old=None):.4f} {100 * worst(edges, 2 if h == 1 else 8, old=None):.4f}  {100 * worst(edges, 1, old=None, water=False, yesterday=False):.3f}")
    print("no rain older than 2 days and all of it written, so that buckets can be made short: bucket min; error %; power of width since the last")
    last = None
    for n in (4, 24, 48, 96, 192, 384):
        error = worst(np.linspace(0, 2, 2 * n + 1), 1, old=None)
        print(f"  {1440 / n:6.2f} {100 * error:.4f}", "" if last is None else f"{np.log(last[1] / error) / np.log(n / last[0]):.3f}")
        last = n, error


if __name__ == "__main__":
    ways = {"checks": checks, "widths": widths, "law": law, "split": shortcut, "graded": graded, "record": record}
    for word in sys.argv[1:] or ways:
        ways[word]()
