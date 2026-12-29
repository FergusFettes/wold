"""Air that is as slow to leave wetted peat as to get into drying peat: do the days it lost come back, and does thin peat grow as if it came and went at once? Synthetic; see trapped_air.yaml.

    uv run python experiments/groundwater/trapped_air.py [hand|same|table|breaks|pairs|season|half]     all of them without a word

Runs of slow_air.py with roots to the foot. Each run's water is worked once and every pair of lags reads the same.
"""

import math
import sys
from functools import cache

import numpy as np
from dry_alarm import KEYS, SHARES, cal, grew
from empty_bog import HILLS
from mound_slope import FIRST, TAS, side_by_side
from rain_days import MARK, SEEDS
from rain_order import YEARS
from slow_air import HOLD
from slow_air import at as of
from slow_air import runs as before
from soft_moss import FINE, _breathes, moss

from wold.engine.params import DAYS
from wold.history import peat

ASKED = (0.0, 0.25, 0.5, 1.0, 2.0)  # days to leave, with 2 to get in
NONE, DRIES = (0.0, 0.0), 2.0
FAST = tuple((DRIES, w) for w in (*ASKED, 0.1, 0.75, 1.25, 1.5, 1.6, 1.7, 1.8, 1.9, 2.5, 3.0, 4.0))
OTHER = ((0.5, 0.5), (5.0, 5.0), (10.0, 10.0), (20.0, 20.0), (0.5, 0.0), (0.0, 0.5), (1.0, 0.5), (3.0, 2.5), (5.0, 4.5), (0.0, 2.0), (3.0, 1.0), (5.0, 3.0), (10.0, 8.0), (5.0, 0.0))
LAGS = (NONE, *FAST, *OTHER)
DRY = len(SHARES) - 1  # 0.1 of days wet
WARMTH = np.array([float(np.squeeze(peat.warmth(np.array([t])))) for t in TAS]) / float(np.squeeze(peat.warmth(np.array([8.0]))))  # by month, of that at the 8 degC the rule has all year


def seasoned(work):
    """The share of time in air, by month, that would rot as much by the year's mean warmth as `work` does by each month's own."""
    return ((work * peat.OXIC + (1 - work) * peat.ROT) * np.tile(WARMTH, work.size // 12) - peat.ROT) / (peat.OXIC - peat.ROT)


@cache
def runs(longest=FINE):
    """By run and pair of lags: growth, litter, old peat, mm a year, by the year's warmth and by each month's; days a year that air works, plain and weighed by warmth; and over all the 90 years, days air works, and how far it is in at the end."""
    for k in KEYS:
        cal(k[1], k[3], k[2], longest)
    dry, wet = zip(*LAGS, strict=True)
    got = side_by_side(lambda k: moss(k, 0.0, longest, hold=HOLD, lags=dry, wets=wet), KEYS)
    rows, days, whole = [], [], []
    for g in got:
        ways = []
        for b in range(len(LAGS)):
            both = []
            for work in (g[4][b], seasoned(g[4][b])):
                v = g[0].copy()
                v[8] = work
                both.append(grew(v)[[2, 0, 1]])
            ways.append(both)
        rows.append(ways)
        late = g[4][:, 12 * FIRST :]
        days.append(np.stack([late.mean(-1), (late * np.tile(WARMTH, YEARS - FIRST)).mean(-1)], -1) * 366)
        whole.append(np.stack([g[4].sum(-1) * DAYS, g[6]], -1))
    n = (3, 3, 2, len(SEEDS), len(LAGS))
    return np.array(rows).reshape(*n, 2, 3), np.array(days).reshape(*n, 2), np.array(whole).reshape(*n, 2)


def at(dries, wets):
    return LAGS.index((dries, wets))


def hand():
    print("one drought of T days from full guard and then water for good: days that air works, by lags in and out; by hand T - in (1 - e^(-T / in)) + out (1 - e^(-T / in)), and stepped; T")
    for dries, wets in ((2.0, 0.0), (2.0, 0.5), (2.0, 2.0), (5.0, 5.0), (0.0, 2.0)):
        row = []
        for t in (1.0, 8.0, 40.0):
            a, got = 0.0, 0.0
            for u, days in ((1.0, t), (0.0, 400.0)):
                for _ in range(200):
                    a, d = _breathes(a, u, u, days / 200, dries, wets)
                    got += d
            full = 1.0 if dries <= 0 else -math.expm1(-t / dries)
            row.append(f"{t - dries * full + wets * full:.4f} {got:.4f} {t:g}")
        print(f"   {dries:g} {wets:g}  ", "  ".join(row))
    rng, worst = np.random.default_rng(0), [0.0, 0.0]
    for _ in range(300):
        a, u0, u1, dt, dries, wets = *rng.random(3), 0.05 + rng.random() * 2, 0.1 + 3 * rng.random(), 0.1 + 3 * rng.random()
        x, d, n = a, 0.0, 20000
        for i in range(n):
            u = u0 + (u1 - u0) * (i + 0.5) / n
            lag = dries if x < u else wets
            new = u + (x - u) * math.exp(-dt / n / lag)
            d += (x + new) / 2 * dt / n
            x = new
        got = _breathes(a, u0, u1, dt, dries, wets)
        worst = [max(worst[0], abs(got[0] - x)), max(worst[1], abs(got[1] - d))]
    print(f"   300 steps by lot, guard failing or coming back evenly, worked in full and in 20,000: worst {worst[0]:.0e} of a, {worst[1]:.0e} days")
    print("the same lag L in and out, warmth 1 + 0.6 sin through the year, one drought of 30 days begun on a day: weighed days air works less those bare, by L x (sum of warmth's rise x a), and stepped; L 2")
    for day in (60, 105, 152, 200, 244):
        n, a, got, rise, bare = 400000, 0.0, 0.0, 0.0, 0.0
        dt = 730 / n
        x = (np.arange(n) + 0.5) * dt
        warm, slope = 1 + 0.6 * np.sin(2 * np.pi * (x - 105) / 365), 0.6 * 2 * np.pi / 365 * np.cos(2 * np.pi * (x - 105) / 365)
        keep = math.exp(-dt / 2)
        for i in range(n):
            u = 1.0 if day <= x[i] < day + 30 else 0.0
            new = u + (a - u) * keep
            mean = u + (a - u) * (1 - keep) / (dt / 2)
            got, rise, bare, a = got + warm[i] * mean * dt, rise + 2 * slope[i] * mean * dt, bare + warm[i] * u * dt, new
        print(f"   day {day}: {rise:+.4f} {got - bare:+.4f} of {bare:.2f}")


def same():
    g = runs()[0][..., 0, 0]
    old = before(0.3)[0][..., 0]
    print(f"out at once: against slow_air.py, growth, all 72 runs, lags in of 0, 0.5, 2, 5 days: {max(np.abs(g[..., at(x, 0.0)] - old[..., of(x)]).max() for x in (0.0, 0.5, 2.0, 5.0)):.0e}")
    whole = runs()[2]
    for lag in (0.5, 2.0, 5.0, 10.0, 20.0):
        d = whole[..., at(lag, lag), 0] - whole[..., 0, 0]
        print(f"   {lag:g} in and out, 90 years: days air works less days bare, most {np.abs(d).max():.3f}; and from - lag x a at the end, {np.abs(d + lag * whole[..., at(lag, lag), 1]).max():.0e}")


def table():
    print("0.1 of days wet, 2 days to get in, by days to leave: days a year air works; share won back of those the lag in lost; growth, mm a year, mean of 8; less than with no lag, mean, worst run; old peat out, mm a year. By the year's warmth; then the same with each month's own: days weighed, won back, growth, less, worst, old peat")
    g, days, _ = runs()
    for h, hill in enumerate(HILLS):
        print("  ", *hill)
        for pair in (NONE, *((DRIES, w) for w in ASKED)):
            i, row = at(*pair), []
            for s in (0, 1):
                d, x = days[h, DRY, ..., s].mean((0, 1)), g[h, DRY, ..., s, 0]
                lost = d[0] - d[at(DRIES, 0.0)]
                e = x[..., i] - x[..., 0]
                row.append(f"{d[i]:6.2f} {1 - (d[0] - d[i]) / lost:+.3f}  {x[..., i].mean():+.4f} {e.mean():+.4f} {np.abs(e).max():.4f} {g[h, DRY, ..., i, s, 2].mean():.4f}")
            print(f"     {'no lag' if pair == NONE else f'{pair[1]:g}':6} ", "    ".join(row))


def breaks():
    print(f"0.1 of days wet, 2 days to get in: growth less that with no lag, by days to leave: worst run, worst mean of 4, runs of 24 over {MARK}; by the year's warmth, by each month's; and at 0.5 and 0.3 wet, worst run, each month's")
    g = runs()[0][..., 0]
    off = g - g[..., :1, :]
    some = sorted(FAST)
    for pair in some:
        i = at(*pair)
        print(f"     {pair[1]:4g}  " + "   ".join(f"{np.abs(off[:, DRY, ..., i, s]).max():.4f} {np.abs(off[:, DRY, ..., i, s].mean(-1)).max():.4f} {(np.abs(off[:, DRY, ..., i, s]) > MARK).sum():2}" for s in (0, 1)) + "   " + " ".join(f"{np.abs(off[:, w, ..., i, 1]).max():.4f}" for w in (0, 1)))
    for name, s in (("the year's warmth", 0), ("each month's", 1)):
        for h in (None, 0, 1, 2):
            pick = off[:, DRY] if h is None else off[h : h + 1, DRY]
            worst = np.array([np.abs(pick[..., at(*p), s]).max() for p in some])
            ok = np.flatnonzero(worst <= MARK)
            j = ok[0] if ok.size else None
            told = "never" if j is None else "0, needs none" if j == 0 else f"{some[j - 1][1] + (worst[j - 1] - MARK) / (worst[j - 1] - worst[j]) * (some[j][1] - some[j - 1][1]):.2f}"
            top = [p[1] for p, w in zip(some, worst, strict=True) if w <= MARK]
            print(f"     {name}, {'all hills' if h is None else HILLS[h]}: within the mark from {told} days to leave, to {max(top) if top else '-'} of those run")


def pairs():
    print("other lags, in and out, 0.1 wet, by each month's warmth: growth less that with no lag, mm a year, by hill, mean of 8; worst run; in less out, days; and by each day of difference, by hill")
    g = runs()[0][..., 1, 0]
    for pair in sorted((*OTHER, *((DRIES, w) for w in ASKED)), key=lambda p: (p[0] - p[1], p[0])):
        off = g[:, DRY, ..., at(*pair)] - g[:, DRY, ..., 0]
        gap = pair[0] - pair[1]
        m = off.mean((1, 2))
        print(f"     {pair[0]:4g} {pair[1]:4g}  " + " ".join(f"{v:+.4f}" for v in m) + f"   {np.abs(off).max():.4f}   {gap:+.2f}   " + (" ".join(f"{v / gap:+.4f}" for v in m) if gap else ""))


def season():
    print("2 days in and out, each month's warmth:", " ".join(f"{v:.2f}" for v in WARMTH), "of the year's. 0.1 wet, by hill: weighed days a year that air works less those bare; foretold, 2 x the rise of warmth from month to month x a then, by the bare days either side; growth less that with no lag, mean, worst; and at 5, 10, 20 days in and out, worst")
    g, days, _ = runs()
    for h, hill in enumerate(HILLS):
        i = at(2.0, 2.0)
        d = (days[h, DRY, ..., i, 1] - days[h, DRY, ..., 0, 1]).mean()
        plain = (days[h, DRY, ..., i, 0] - days[h, DRY, ..., 0, 0]).mean()
        got = [moss(k, 0.0, FINE, hold=HOLD, lags=(0.0,))[4][0] for k in KEYS if k[0] == h and k[1] == SHARES[DRY]]
        bare = np.mean([v[12 * FIRST :].reshape(-1, 12).mean(0) for v in got], 0)
        told = 2.0 * ((np.roll(WARMTH, -1) - WARMTH) * (bare + np.roll(bare, -1)) / 2).sum()
        off = g[h, DRY, ..., 1, 0] - g[h, DRY, ..., :1, 1, 0]
        print("  ", *hill, f"{d:+.4f} {told:+.4f}, plain {plain:+.4f}   {off[..., i].mean():+.5f} {np.abs(off[..., i]).max():.5f}   " + " ".join(f"{np.abs(off[..., at(x, x)]).max():.4f}" for x in (5.0, 10.0, 20.0)))
        print("      share of time bare, January on:", " ".join(f"{v:.2f}" for v in bare))


def half():
    print("steps of 1/16, 1/32 day against 1/64, all 72 runs, lags asked for and each month's warmth: growth; growth with lags less without; days a year that air works")
    some = [0, *(at(DRIES, w) for w in ASKED)]
    go = {n: runs(1 / n) for n in (16, 32, 64)}
    for n in (16, 32):
        d = (go[n][0] - go[64][0])[..., some, 1, 0]
        print(f"  1/{n}  {np.abs(d).max():.4f} {np.abs(d - d[..., :1]).max():.5f} {np.abs((go[n][1] - go[64][1])[..., some, 0]).max():.3f}")


if __name__ == "__main__":
    ways = {"hand": hand, "same": same, "table": table, "breaks": breaks, "pairs": pairs, "season": season, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
