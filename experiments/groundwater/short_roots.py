"""Roots that end above the foot of the peat, and lose the water under them when it falls past their tips: what do they get in 30 days of July? Synthetic; see short_roots.yaml.

    uv run python experiments/groundwater/short_roots.py [hand|table|bonus|every|rule|years|half]     all of them without a word

Hills, states and step are those of slow_roots.py. What the soil gives, what drains and what standing water wets are as before; only the draw straight from the store ends at the tips.
"""

import math
import sys

import numpy as np
from dry_alarm import KEYS, LINE, SHARES
from empty_bog import HILLS
from rain_days import MARK as GROWTH
from slow_roots import ASKED, PARTS, TOTALS, state, turns
from soft_moss import FINE as STEP
from soft_moss import runs
from two_pockets import BASE, CAP, FINE, LOOSE, MARK, OWN, SPAN, SY, july

from wold.engine.core import _depth, _full, _shed

ENDS = (0.15, 0.2, 0.25)  # m


def kept(ends):
    """mm in the store when its water stands `ends` m down."""
    lo, hi = 0.0, _full(BASE, SY, LOOSE[0])
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if _depth(mid, BASE, SY, LOOSE[0]) < ends else (mid, hi)
    return 0.0 if ends >= BASE else hi


def drew(h, total, part, ends=BASE, days=SPAN, fine=FINE):
    return july(h, *state(total, part, h), days, fine, keep=kept(ends))


def parts_company(g, foot, q, k):
    """Days till `g` mm, drained at k and drawn at q a day, are down to `foot`."""
    if g <= foot:
        return 0.0
    if k <= 0:
        return (g - foot) / q if q > 0 else np.inf
    return math.log((k * g + q) / (k * foot + q)) / k if k * foot + q > 0 else np.inf


def hand():
    print("days till G0 is down to Gc, log((k G0 + q) / (k Gc + q)) / k, and stepped by 1/10,000 day: k; G0 30, Gc 17 and 8.5, q 0.5 and 1.5; then (G0 - Gc) / q")
    for k in (0.0, 1e-9, 0.05, 0.2):
        row = []
        for foot in (17.0, 8.5):
            for q in (0.5, 1.5):
                s, n, dt = 30.0, 0, 1e-4
                while s > foot:
                    s = s * math.exp(-k * dt) - q * dt
                    n += 1
                row.append(f"{parts_company(30.0, foot, q, k):.3f} {n * dt:.3f} {(30 - foot) / q:.1f}")
        print(f"  {k:g}  ", "  ".join(row))
    print("in the store with its water at 0.15, 0.20, 0.25 m, mm:", " ".join(f"{kept(e):.1f}" for e in ENDS), "; asked for, water at the start, m and mm:", ", ".join(f"{t:.0f} {p}: {_depth(state(t, p)[1], BASE, SY, LOOSE[0]):.3f} {state(t, p)[1]:.1f}" for t in TOTALS for p in PARTS[1:]))


def table():
    print(f"30 days of July. Total, share of the most underneath; drawn with roots to the foot, of it from under; then for roots to {ENDS} m: drawn less = by more drained, by left in soil, by left in store; day cut off, mm stranded then, of them drained by the end, still there; first day unmet (with roots to the foot last)")
    for h, hill in enumerate(HILLS):
        print("  ", *hill)
        for total in TOTALS:
            for part in PARTS[1:]:
                f, row = drew(h, total, part), []
                for ends in ENDS:
                    v = drew(h, total, part, ends)
                    d = v - f
                    assert abs(d[0] + d[3] + d[5] + d[6]) < 2e-3 and abs(v[12] - v[13] - v[6]) < 0.2 + v[2]
                    row.append(f"{d[0]:+6.2f} = {-d[3]:+5.2f} {-d[5]:+5.2f} {-d[6]:+5.2f}; {v[11]:4.1f} {v[12]:4.1f} {v[13]:4.1f} {v[6]:4.1f}; {v[7]:4.1f}")
                print(f"     {total:3.0f} {part:.1f}  {f[0]:5.2f} {f[1]:5.2f}  ", " | ".join(row), f"| {f[7]:.1f}")


def bonus():
    print(f"drawn with part of the total under the roots less with none, mm: roots to the foot, and to {ENDS} m; the depth at which it is nought; the shallowest roots within {MARK:.0f} mm of roots to the foot, within 0.1 mm")
    for h, hill in enumerate(HILLS):
        for total in TOTALS:
            dry = drew(h, total, 0.0)[0]
            for part in PARTS[1:]:
                free = drew(h, total, part)[0]
                row = " ".join(f"{drew(h, total, part, e)[0] - dry:+.2f}" for e in (BASE, *ENDS))
                near = [turns(lambda e, a=a, h=h, total=total, part=part, free=free: a - (free - drew(h, total, part, e)[0]), 0.05, BASE) for a in (MARK, 0.1)]
                nought = turns(lambda e, h=h, total=total, part=part, dry=dry: drew(h, total, part, e)[0] - dry, 0.05, BASE) if free > dry else "never a gain"
                print("  ", *hill, f"{total:.0f} {part}   {row}   {nought}   {near[0]} {near[1]}")
    lo, hi = 0.15, BASE
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if all(drew(h, t, p)[0] - drew(h, t, p, mid)[0] <= MARK for h in range(3) for t in TOTALS for p in PARTS[1:]) else (mid, hi)
    print(f"   the shallowest that will do for all of these: {hi:.4f} m, with {kept(hi):.2f} mm under the tips; {MARK:.0f} mm stand under {BASE - MARK / (1000 * SY):.4f} m; soil's own rise from water, mm a day at most: {OWN[0][3]:.3f}")


def every():
    print(f"every state there can be, totals 5 to 160 mm by 5, 21 shares: most that short roots miss, mm, at which total and share, and states over {MARK:.0f} mm, %; in 10, 30, 60 days; the shallowest with none over")
    totals = [float(t) for t in range(5, 165, 5)]
    for h, hill in enumerate(HILLS):
        for days in (10, SPAN, 60):
            free = {(t, p): drew(h, t, p, days=days)[0] for t in totals for p in np.linspace(0, 1, 21)}

            def lost(ends, h=h, days=days, free=free):
                return {k: v - drew(h, *k, ends, days)[0] for k, v in free.items()}

            row = []
            for ends in ENDS:
                d = lost(ends)
                at = max(d, key=d.get)
                row.append(f"{ends}: {d[at]:.2f} at {at[0]:.0f}, {at[1]:.2f} ({100 * np.mean(np.array(list(d.values())) > MARK):.0f} %)")
            lo, hi = 0.1, BASE
            for _ in range(11):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if max(lost(mid).values()) <= MARK else (mid, hi)
            print("  ", *hill, days, "; ".join(row), f"; {hi:.3f}")


def rule():
    print("the day of parting by hand and by the engine, where roots start in the water: q asked of the store on the first day, k as it drains alone over 10 days; then with q the mean the engine drew till then")
    off = [[], []]
    for h, hill in enumerate(HILLS):
        base, sy, _, loose, fall = OWN[h][7:12]
        for total in TOTALS:
            for part in PARTS[1:]:
                w, s = state(total, part, h)
                for ends in ENDS:
                    foot = kept(ends)
                    if s <= foot:
                        continue
                    v = drew(h, total, part, ends)
                    if not np.isfinite(v[11]):
                        continue
                    k = -math.log(1 - _shed(s, 10.0, base, sy, loose, fall) / s) / 10
                    first, mean = ASKED * max(1 - w / (LINE * CAP), 0.0), v[1] / v[11]
                    a, b = parts_company(s, foot, first, k), parts_company(s, foot, mean, k)
                    off[0].append(a - v[11])
                    off[1].append(b - v[11])
                    print("  ", *hill, f"{total:.0f} {part} {ends}   {a:.1f} {b:.1f} {v[11]:.1f}")
    print("   worst, days:", " ".join(f"{max(o, key=abs):+.1f}" for o in off))


def years():
    print(f"in made-up weather: the 72 runs of 80 years of soft_moss.py with short roots less roots to the foot: growth mm a year, least, most, worst of means, runs over {GROWTH}; % of time empty, mean; mm a year drawn, mean, worst; signs changed; worst growth by share of days wet {SHARES}")
    free = runs(0.0, STEP)[0]
    for ends in (*ENDS, 0.27, 0.28, 0.29):
        got = runs(0.0, STEP, np.inf, kept(ends))[0]
        d = got - free
        a = np.abs(d[..., 0])
        print(f"  {ends:4}  {d[..., 0].min():+.4f} {d[..., 0].max():+.4f} {np.abs(d.mean(3)[..., 0]).max():.4f} {(a > GROWTH).sum():2} of {len(KEYS)}  {d[..., 3].mean():+.3f}  {d[..., 4].mean():+.2f} {d[..., 4].min():+.2f}  {((got < 0) != (free < 0))[..., 0].sum()}  ", " ".join(f"{a[:, s].max():.4f}" for s in range(3)))


def half():
    print("steps of 1/16, 1/32 day against 1/64: worst drawn, of roots to the foot less short ones, drained, mm; day cut off")
    cases = [(h, t, p) for h in range(3) for t in TOTALS for p in PARTS[1:]]
    go = {n: np.array([[drew(*c, e, fine=n)[[0, 3, 11]] for e in (BASE, *ENDS)] for c in cases]) for n in (16, 32, 64)}
    for n in (16, 32):
        with np.errstate(invalid="ignore"):
            d = np.abs(go[n] - go[64])
            e = np.abs((go[n] - go[64])[..., 0] - (go[n] - go[64])[:, :1, 0])
        print(f"  1/{n}  {d[..., 0].max():.4f} {e.max():.4f} {d[..., 1].max():.4f} {np.nanmax(np.where(np.isfinite(d[..., 2]), d[..., 2], 0)):.3f}")


if __name__ == "__main__":
    ways = {"hand": hand, "table": table, "bonus": bonus, "every": every, "rule": rule, "years": years, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
