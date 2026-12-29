"""Air that takes days to get into drying peat, and is shut out at once when water comes back: does thin peat grow as if it came at once? Synthetic; see slow_air.yaml.

    uv run python experiments/groundwater/slow_air.py [hand|same|table|breaks|signs|spells|stand|half]     all of them without a word

Runs of thin_guard.py with a store of G mm guarding by min(1, G / 2). Each run's water is worked once and every lag reads the same.
"""

import math
import sys
from functools import cache

import numpy as np
from dry_alarm import KEYS, SHARES, cal, grew
from empty_bog import HILLS
from mound_slope import FIRST, side_by_side
from rain_days import MARK, SEEDS
from short_roots import kept
from soft_moss import FINE, SPELLS, _airs, moss
from thin_guard import runs as guarded
from thin_guard import at as of

ENDS, HOLD, ASKED = (0.3, 0.25), 2.0, (0.0, 0.5, 2.0, 5.0)  # m, mm, days
LAGS = tuple(sorted((*ASKED, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.75, 1.0, 3.0, 10.0, 20.0)))
DRY = len(SHARES) - 1  # 0.1 of days wet


def at(lag):
    return LAGS.index(lag)


@cache
def runs(ends, longest=FINE):
    """By run and lag: growth, litter, old peat, mm a year; days a year that air works; by run: spells a year by length, how many, days bare, days that air works for each lag; and by run what `change` reads."""
    for k in KEYS:
        cal(k[1], k[3], k[2], longest)
    got = side_by_side(lambda k: moss(k, 0.0, longest, keep=kept(ends), hold=HOLD, lags=LAGS), KEYS)
    rows, days = [], []
    for g in got:
        ways = []
        for b in range(len(LAGS)):
            v = g[0].copy()
            v[8] = g[4][b]
            ways.append(grew(v)[[2, 0, 1]])
        rows.append(ways)
        days.append(366 * g[4][:, 12 * FIRST :].mean(-1))
    n = (3, 3, 2, len(SEEDS))
    return np.array(rows).reshape(*n, len(LAGS), 3), np.array(days).reshape(*n, len(LAGS)), np.array([g[5] for g in got]).reshape(*n, len(SPELLS) + 1, -1) / 80, [g[0] for g in got]


def hand():
    def stepped(t, lag, times):
        a, got, n = 0.0, 0.0, 1000
        for _ in range(times):
            a = 0.0
            for _ in range(n):
                a, d = _airs(a, 1.0, 1.0, t / times / n, lag)
                got += d
        return got

    print("dry for T days from full guard: days that air works, T - lag (1 - e^(-T / lag)), stepped, T^2 / (2 lag); the same T in four with water between, by hand, stepped, and as a share of the one")
    for lag in ASKED[1:]:
        for t in (0.25, 2.0, 8.0, 40.0):
            one = t + lag * math.expm1(-t / lag)
            four = t + 4 * lag * math.expm1(-t / 4 / lag)
            print(f"   lag {lag:3} T {t:5}  {one:.4f} {stepped(t, lag, 1):.4f} {t * t / 2 / lag:.4f}   {four:.4f} {stepped(t, lag, 4):.4f}  {four / one:.3f}")
    a, d = 0.2, 0.0
    b, e = _airs(0.2, 0.3, 0.8, 1.0, 2.0)
    for i in range(100000):
        u = 0.3 + 0.5 * (i + 0.5) / 100000
        a += (u - a) / 2.0 / 100000
        d += a / 100000
    print(f"   guard failing evenly within a step, by hand and in 100,000: {b:.5f} {a:.5f}, {e:.5f} {d:.5f}")


def same():
    worst = max(np.abs(runs(e)[0][..., at(0.0), 0] - guarded(e)[0][..., of(HOLD), 0]).max() for e in ENDS)
    print(f"no lag, against thin_guard.py at 2 mm, growth, all 72 runs, both roots: {worst:.0e}")


def table():
    print("0.1 of days wet, means of 2 orders and 4 histories, by lag, days: growth mm a year, roots to the foot, to 0.25 m, gain; days a year that air works, the same two; share of those without lag that are lost")
    a, b = runs(0.3), runs(0.25)
    for h, hill in enumerate(HILLS):
        print("  ", *hill)
        for lag in ASKED:
            i = at(lag)
            x, y = (r[0][h, DRY, ..., i, 0].mean() for r in (a, b))
            p, q = (r[1][h, DRY, ..., i].mean() for r in (a, b))
            p0, q0 = (r[1][h, DRY, ..., 0].mean() for r in (a, b))
            print(f"     {lag:3}  {x:+.4f} {y:+.4f} {y - x:+.4f}   {p:6.2f} {q:6.2f}   {1 - p / p0:.3f} {1 - q / q0:.3f}")


def breaks():
    print(f"growth with a lag less growth without, 0.1 wet: worst run, worst mean of 4, runs of 24 over {MARK}, roots to the foot, then to 0.25 m; gain by short roots left, share; the wetter 0.5 and 0.3, worst run, either root")
    a, b = runs(0.3)[0][..., 0], runs(0.25)[0][..., 0]
    gain = (b - a)[:, DRY].mean((0, 1, 2))
    for i, lag in enumerate(LAGS):
        row = [f"{np.abs(d).max():.4f} {np.abs(d.mean(-1)).max():.4f} {(np.abs(d) > MARK).sum():2}" for d in (r[:, DRY, ..., i] - r[:, DRY, ..., 0] for r in (a, b))]
        wet = [max(np.abs(r[:, s, ..., i] - r[:, s, ..., 0]).max() for r in (a, b)) for s in range(2)]
        print(f"     {lag:5}  {'   '.join(row)}   {gain[i] / gain[0]:.3f}   {wet[0]:.4f} {wet[1]:.4f}")
    for name, pick in (("runs", lambda d: np.abs(d).max((0, 1, 2))), ("means of 4", lambda d: np.abs(d.mean(-2)).max((0, 1)))):
        worst = np.maximum(*(pick(r[:, DRY] - r[:, DRY, ..., :1]) for r in (a, b)))
        j = np.flatnonzero(worst > MARK)[0]
        print(f"     over {MARK} from {LAGS[j - 1] + (MARK - worst[j - 1]) / (worst[j] - worst[j - 1]) * (LAGS[j] - LAGS[j - 1]):.3f} days, {name}, straight between those worked")
    for h, hill in enumerate(HILLS):
        worst = np.maximum(*(np.abs(r[h, DRY] - r[h, DRY, ..., :1]).max((0, 1)) for r in (a, b)))
        j = np.flatnonzero(worst > MARK)[0]
        print("     ", *hill, f"alone: from {LAGS[j - 1] + (MARK - worst[j - 1]) / (worst[j] - worst[j - 1]) * (LAGS[j] - LAGS[j - 1]):.2f} days")
    print("     by hill, worst run, lag 0.5, 2, 5: " + "; ".join(" ".join(f"{max(np.abs(r[h, DRY, ..., at(x)] - r[h, DRY, ..., 0]).max() for r in (a, b)):.3f}" for x in ASKED[1:]) for h in range(3)))


def signs():
    a, b = runs(0.3)[0][..., 0], runs(0.25)[0][..., 0]
    old = [guarded(e)[0][..., 0, 0] for e in ENDS]
    was = (old[0][:, DRY] < 0) & (old[1][:, DRY] > 0)
    six = (old[0][:, :, 0] > 0) & (old[0][:, :, 1] < 0)
    print(f"by lag: runs of 24 at 0.1 wet that lose with roots to the foot and grow with short ones, of the {was.sum()} with any water a full guard, and others; pairs of 36 turned by the order of showers, of those {six.sum()}, and others, long roots, short; runs whose sign the lag changes, of 72, long, short; runs of 24 at 0.1 wet that grow, long, short")
    for lag in ASKED:
        i = at(lag)
        now = (a[:, DRY, ..., i] < 0) & (b[:, DRY, ..., i] > 0)
        turn = [(v[:, :, 0, :, i] > 0) & (v[:, :, 1, :, i] < 0) for v in (a, b)]
        print(f"     {lag:3}  {(now & was).sum()} {(now & ~was).sum()}   " + "  ".join(f"{(t & six).sum()} {(t & ~six).sum()}" for t in turn) + "   " + " ".join(str(((v[..., i] < 0) != (v[..., 0] < 0)).sum()) for v in (a, b)) + "   " + " ".join(str((v[:, DRY, ..., i] > 0).sum()) for v in (a, b)))


def spells():
    print("0.1 wet, roots to the foot: spells from full guard to full guard again, by days long (to 1, 3, 10, 30, over): how many a year; days bare in them; share of those that air has no time for, at lags of 0.5, 2, 5 days; and what of all days lost each length has at 2")
    for h, hill in enumerate(HILLS):
        s = runs(0.3)[2][h, DRY].mean((0, 1))
        lost = s[:, 1:2] - s[:, [2 + at(x) for x in ASKED[1:]]]
        print("  ", *hill, " ".join(f"{v:.2f}" for v in s[:, 0]), "  ", " ".join(f"{v:.2f}" for v in s[:, 1]), "  ", " | ".join(" ".join(f"{v / max(d, 1e-9):.2f}" for v in row) for row, d in zip(lost, s[:, 1], strict=True)), "  ", " ".join(f"{v / lost[:, 1].sum():.2f}" for v in lost[:, 1]))


def stand():
    print(f"without the lag kept: growth with a lag foretold from days bare alone, worst miss, mm a year, of runs, of means of 4, {MARK} allowed. One share of the days taken off everywhere, all 144 runs; the same for 0.1 wet, 48; then a line for each hill at 0.1 wet, 16 runs; and at the foot the share")
    for lag in ASKED[1:]:
        i, row = at(lag), []
        for some in (slice(None), slice(DRY, DRY + 1)):
            days = np.stack([runs(e)[1][:, some] for e in ENDS])
            grow = np.stack([runs(e)[0][:, some, ..., 0] for e in ENDS])
            f = (days[..., 0] * days[..., i]).sum() / (days[..., 0] ** 2).sum()
            slope = np.polyfit((days[..., 0] - days[..., i]).ravel(), (grow[..., i] - grow[..., 0]).ravel(), 1)[0]
            miss = grow[..., 0] + slope * (1 - f) * days[..., 0] - grow[..., i]
            row.append(f"{np.abs(miss).max():.3f} {np.abs(miss.mean(-1)).max():.3f} ({f:.3f})")
        worst = [0.0, 0.0]
        for h in range(3):
            x, y = (np.stack([v[h, DRY] for v in w]) for w in ([runs(e)[1][..., 0] for e in ENDS], [runs(e)[0][..., i, 0] for e in ENDS]))
            m = y - np.polyval(np.polyfit(x.ravel(), y.ravel(), 1), x)
            worst = [max(worst[0], np.abs(m).max()), max(worst[1], np.abs(m.mean(-1)).max())]
        print(f"     {lag:3}  {row[0]}   {row[1]}   {worst[0]:.3f} {worst[1]:.3f}")


def half():
    print("steps of 1/16, 1/32 day against 1/64, all 72 runs, both roots: growth at any lag asked for; growth with less without; gain by short roots; days a year that air works")
    some = [at(x) for x in ASKED]
    go = {n: [runs(e, 1 / n) for e in ENDS] for n in (16, 32, 64)}
    for n in (16, 32):
        d = np.stack([go[n][j][0][..., some, 0] - go[64][j][0][..., some, 0] for j in (0, 1)])
        t = max(np.abs(go[n][j][1][..., some] - go[64][j][1][..., some]).max() for j in (0, 1))
        print(f"  1/{n}  {np.abs(d).max():.4f} {np.abs(d - d[..., :1]).max():.4f} {np.abs(d[1] - d[0]).max():.4f} {t:.3f}")


if __name__ == "__main__":
    ways = {"hand": hand, "same": same, "table": table, "breaks": breaks, "signs": signs, "spells": spells, "stand": stand, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
