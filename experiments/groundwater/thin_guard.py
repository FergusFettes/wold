"""A store with next to no water in it keeps old peat from the air as well as a full one, by the rule. If it guarded only by what it holds, would short roots still save peat? Synthetic; see thin_guard.yaml.

    uv run python experiments/groundwater/thin_guard.py [hand|same|table|erased|signs|days|drier|half]     all of them without a word

Runs of soft_moss.py with roots to the foot or to 0.25 m (short_roots.py). Each run's water is worked once, and every rule of rot reads the same water: a store of G mm guards all of the peat by min(1, G / B).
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
from soft_moss import FINE, moss
from soft_moss import runs as before
from two_pockets import OWN

from wold.engine.core import _shed

ENDS, ASKED = (0.3, 0.25), (0.5, 2.0, 5.0, 10.0)  # m; mm
MORE = (1e-5, 0.1, 0.15, 0.2, 0.25, 0.75, 1.0, 1.5, 2.5, 3.0, 4.0, 6.0, 7.0, 8.0, 20.0, 51.0)
GUARDS = tuple(sorted((*ASKED, *MORE)))
DRY = len(SHARES) - 1  # 0.1 of days wet


@cache
def runs(ends, longest=FINE):
    """Growth, litter, old peat, mm a year, by run, for the rule as it is and then each of GUARDS; and by run and guard: days a year bare, with a little water, and guard had then, days; days a year with any."""
    for k in KEYS:
        cal(k[1], k[3], k[2], longest)
    got = side_by_side(lambda k: moss(k, 0.0, longest, keep=kept(ends), guards=GUARDS), KEYS)
    first, rows, times, wet = 12 * FIRST, [], [], []
    for g in got:
        out, bare = g[0], g[3]
        ways = [grew(out)[[2, 0, 1]]]
        for b in range(len(GUARDS)):
            v = out.copy()
            v[8] = bare[b, 0]
            ways.append(grew(v)[[2, 0, 1]])
        rows.append(ways)
        times.append(366 * bare[:, :, first:].mean(-1))
        wet.append(366 * (1 - out[8, first:].mean()))
    n = (3, 3, 2, len(SEEDS))
    return np.array(rows).reshape(*n, len(GUARDS) + 1, 3), np.array(times).reshape(*n, len(GUARDS), 3), np.array(wet).reshape(n)


def at(b):
    return GUARDS.index(b) + 1


def hand():
    print("G0 1 mm, B 2 mm, drained at k: days' worth of guard in T, G0 / (k B) (1 - e^-kT), and stepped; its end, G0 / (k B); and by the rule as it is, T")
    for k in (0.05, 0.2):
        row = []
        for t in (10, 30, 365):
            n = 100000
            s = np.exp(-k * t * (np.arange(n) + 0.5) / n)
            row.append(f"{(1 - math.exp(-k * t)) / (2 * k):.4f} {(np.minimum(s / 2, 1)).mean() * t:.4f} {t}")
        print(f"  {k}  ", "  ".join(row), f"  {1 / (2 * k):.1f}")
    print("the engine's drains alone, nothing drawn: 8.5 mm, as roots to 0.25 m leave: days till dry; days' worth of guard at B", ASKED, "; k over the last mm, a day")
    for h, hill in enumerate(HILLS):
        base, sy, _, loose, fall = OWN[h][7:12]
        s, t, got = kept(0.25), 0.0, np.zeros(len(ASKED))
        while s > 1e-6 and t < 1000:
            new = s - _shed(s, 1 / 64, base, sy, loose, fall)
            got += [(min(s / b, 1) + min(new / b, 1)) / 128 for b in ASKED]
            s, t = new, t + 1 / 64
        print("  ", *hill, f"{t:.1f}  ", " ".join(f"{g:.1f}" for g in got), f"  {_shed(1.0, 1e-4, base, sy, loose, fall) * 1e4:.3f}")


def same():
    a = runs(0.3)[0]
    print(f"a guard that is whole from 0.00001 mm against the rule as it is, growth: {np.abs(a[..., at(1e-5), 0] - a[..., 0, 0]).max():.1e} mm a year at most; the rule as it is against soft_moss.py, roots to the foot and to 0.25 m: {max(np.abs(runs(e)[0][..., 0, 0] - before(0.0, FINE, np.inf, kept(e))[0][..., 0]).max() for e in ENDS):.0e}")


def table():
    print("0.1 of days wet, means of 2 orders and 4 histories. For the rule as it is and B " + ", ".join(f"{b:g}" for b in ASKED) + " mm: growth mm a year, roots to the foot, to 0.25 m, gain; of the gain, by old peat; then for B: days a year with a little water (over 0, under B), roots to the foot, to 0.25 m, and days' worth of guard had then")
    a, b = runs(0.3), runs(0.25)
    for h, hill in enumerate(HILLS):
        print("  ", *hill, f"  days a year with water {a[2][h, DRY].mean():.1f} {b[2][h, DRY].mean():.1f}")
        for i in (0, *map(at, ASKED)):
            x, y = a[0][h, DRY, ..., i, :].mean((0, 1)), b[0][h, DRY, ..., i, :].mean((0, 1))
            row = ""
            if i:
                p, q = a[1][h, DRY, ..., i - 1, :].mean((0, 1)), b[1][h, DRY, ..., i - 1, :].mean((0, 1))
                row = f"  {p[1]:5.1f} {q[1]:5.1f}   {p[2]:5.1f} {q[2]:5.1f}"
            print(f"     {'as it is' if i == 0 else f'{GUARDS[i - 1]:g} mm':8} {x[0]:+.4f} {y[0]:+.4f}  {y[0] - x[0]:+.4f} {y[2] - x[2]:+.4f}{row}")
    d = np.abs(a[0][:, DRY] - a[0][:, DRY, :, :, :1])[..., 0], np.abs(b[0][:, DRY] - b[0][:, DRY, :, :, :1])[..., 0]
    print(f"what the rule makes of growth, against B: worst run, worst mean of 4, runs of 24 over {MARK}; roots to the foot, to 0.25 m")
    for g in GUARDS:
        i = at(g)
        m = [np.abs((r[0][:, DRY, ..., i, 0] - r[0][:, DRY, ..., 0, 0]).mean(-1)).max() for r in (a, b)]
        print(f"     {g:g}  " + "  ".join(f"{x[..., i].max():.4f} {y:.4f} {(x[..., i] > MARK).sum()}" for x, y in zip(d, m, strict=True)))


def erased():
    print("the gain by short roots, 0.1 of days wet, share left at each B: all runs' mean, then by hill; worst gain of a run, mm; runs that gain over the mark; and B, mm, at which half is gone, straight between those worked")
    gain = (runs(0.25)[0] - runs(0.3)[0])[:, DRY, ..., 0]
    for i in range(len(GUARDS) + 1):
        g = gain[..., i]
        by = " ".join(f"{g[h].mean() / gain[h, ..., 0].mean():.2f}" if abs(gain[h, ..., 0].mean()) > 1e-4 else f"({g[h].mean():+.5f})" for h in range(3))
        print(f"     {'as it is' if i == 0 else f'{GUARDS[i - 1]:g}':8} {g.mean() / gain[..., 0].mean():.3f}  {by}   {g.max():.4f} {g.min():+.4f} {(np.abs(g) > MARK).sum()}")
    for name, some in (("all", gain), *((" ".join(map(str, HILLS[h])), gain[h : h + 1]) for h in range(2)), ("big before long", gain[:, 0]), ("small before long", gain[:, 1])):
        left = np.array([1.0, *(some[..., i].mean() / some[..., 0].mean() for i in range(1, len(GUARDS) + 1))])
        first = np.flatnonzero(left <= 0.5)
        if first.size:
            j = first[0]
            x = (0.0, *GUARDS)
            print(f"     half gone, {name}: {x[j - 1] + (left[j - 1] - 0.5) / (left[j - 1] - left[j]) * (x[j] - x[j - 1]):.2f}")
        else:
            print(f"     half gone, {name}: never, {left.min():.2f} left")


def signs():
    a, b = runs(0.3)[0][..., 0], runs(0.25)[0][..., 0]
    was = (a[:, DRY, ..., 0] < 0) & (b[:, DRY, ..., 0] > 0)
    print(f"0.1 wet: runs of 24 that lose with roots to the foot and grow with short ones: {was.sum()}; at each B, of these, others; then over all 72 runs, pairs that grow with big showers before long droughts and lose with small, of the 6: roots to the foot, short; others made")
    for i in range(len(GUARDS) + 1):
        now = (a[:, DRY, ..., i] < 0) & (b[:, DRY, ..., i] > 0)
        turn = [(v[:, :, 0] > 0) & (v[:, :, 1] < 0) for v in (a[..., i], b[..., i])]
        six = (a[:, :, 0, :, 0] > 0) & (a[:, :, 1, :, 0] < 0)
        print(f"     {'as it is' if i == 0 else f'{GUARDS[i - 1]:g}':8} {(now & was).sum()} {(now & ~was).sum()}   " + "  ".join(f"{(t & six).sum()} {(t & ~six).sum()}" for t in turn))


def days():
    print(f"0.1 wet: growth by B foretold from days with water alone, a line for each hill through its 16 runs, both roots: worst miss, mm, of runs, of means of 4; {MARK} allowed; and one line for all 48")
    wet = np.stack([runs(e)[2][:, DRY] for e in ENDS], 1)
    grow = np.stack([runs(e)[0][:, DRY, ..., 0] for e in ENDS], 1)
    for i in range(len(GUARDS) + 1):
        if i and GUARDS[i - 1] not in ASKED:
            continue
        miss = [grow[h, ..., i] - np.polyval(np.polyfit(wet[h].ravel(), grow[h, ..., i].ravel(), 1), wet[h]) for h in range(3)]
        one = grow[..., i] - np.polyval(np.polyfit(wet.ravel(), grow[..., i].ravel(), 1), wet)
        print(f"     {'as it is' if i == 0 else f'{GUARDS[i - 1]:g}':8} " + "  ".join(f"{np.abs(m).max():.3f} {np.abs(m.mean(-1)).max():.3f}" for m in miss) + f"   {np.abs(one).max():.3f} {np.abs(one.mean(-1)).max():.3f}")


def drier():
    print("wetter weather, 0.5 and 0.3 of days wet: growth by B less by the rule as it is, worst run, mm a year; roots to the foot, short")
    for g in ASKED:
        print(f"     {g:g}  " + "  ".join(" ".join(f"{np.abs(r[:, s, ..., at(g), 0] - r[:, s, ..., 0, 0]).max():.4f}" for s in range(2)) for r in (runs(0.3)[0], runs(0.25)[0])))


def half():
    print("steps of 1/16, 1/32 day against 1/64, all 72 runs: growth, worst of any rule asked for; gain by short roots; days' worth of guard under B")
    some = [0, *map(at, ASKED)]
    go = {n: [runs(e, 1 / n) for e in ENDS] for n in (16, 32, 64)}
    for n in (16, 32):
        d = [go[n][j][0][..., some, 0] - go[64][j][0][..., some, 0] for j in (0, 1)]
        t = max(np.abs(go[n][j][1][..., 2] - go[64][j][1][..., 2]).max() for j in (0, 1))
        print(f"  1/{n}  {max(np.abs(x).max() for x in d):.4f} {np.abs(d[1] - d[0]).max():.4f} {t:.3f}")


if __name__ == "__main__":
    ways = {"hand": hand, "same": same, "table": table, "erased": erased, "signs": signs, "days": days, "drier": drier, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
