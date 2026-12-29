"""Roots that can only draw so many mm a day from the water under them: is what they get in 30 days of July the same? Synthetic; see slow_roots.yaml.

    uv run python experiments/groundwater/slow_roots.py [hand|table|bonus|every|rule|years|half]     all of them without a word

Hills, states and step are those of two_pockets.py. The ceiling is on what roots draw straight from the store; water standing in peat still wets its soil, as before.
"""

import math
import sys

import numpy as np
from dry_alarm import KEYS, LINE, SHARES
from empty_bog import HILLS
from mound_slope import DRY
from rain_days import MARK as GROWTH
from soft_moss import FINE as STEP
from soft_moss import runs
from two_pockets import A_DAY, BASE, CAP, FINE, LOOSE, MARK, OWN, SPAN, SY, _most_under, july

from wold.engine.core import _shed

TOTALS, PARTS, MOST = (40.0, 70.0, 90.0), (0.0, 0.5, 1.0), (0.25, 0.5, 1.0, 1.5)
ASKED = DRY * A_DAY


def state(total, part, h=0):
    """Soil and store, mm: `part` of the most of `total` that can stand under the roots."""
    under = max(total - CAP, 0.0) + part * (_most_under(total, CAP, BASE, SY, LOOSE[h]) - max(total - CAP, 0.0))
    return total - under, under


def drew(h, total, part, most=np.inf, days=SPAN, fine=FINE):
    return july(h, *state(total, part, h), days, fine, most=most)


def by_hand(q, g, k, days):
    """mm drawn in `days` at q a day from `g` mm that drain at k."""
    return 0.0 if q <= 0 or g <= 0 else q * min(days, math.log1p(k * g / q) / k if k > 0 else g / q)


def hand():
    print("q min(T, log(1 + k G / q) / k), T 30 days, and stepped in 100,000: k; then for G 10, 30 mm, q 0.25, 1, 1.5")
    for k in (0.0, 1e-9, 0.05, 0.2):
        row = []
        for g in (10.0, 30.0):
            for q in (0.25, 1.0, 1.5):
                n, s, got = 100000, g, 0.0
                dt = SPAN / n
                for _ in range(n):
                    e = min(q * dt, s)
                    got += e
                    s = (s - e) * math.exp(-k * dt)
                row.append(f"{by_hand(q, g, k, SPAN):.3f} {got:.3f}")
        print(f"  {k:g}  ", "  ".join(row))


def table():
    print(f"30 days of July. Total; soil and store at the start; drawn with free access, of it from under, soil wetted from under, drained, left in soil and store, first day unmet; then for ceilings {MOST} mm a day: drawn less free = by drained, by left in soil, by left in store; first day unmet")
    far = wetted = 0.0
    for h, hill in enumerate(HILLS):
        print("  ", *hill)
        for total in TOTALS:
            for part in PARTS:
                w, s = state(total, part, h)
                f, row = drew(h, total, part), []
                for most in MOST:
                    v = drew(h, total, part, most)
                    d = v - f
                    far = max(far, abs(d[0] + d[3] + d[5] + d[6]))
                    wetted = max(wetted, d[2])
                    row.append(f"{d[0]:+6.2f} = {-d[3]:+5.2f} {-d[5]:+5.2f} {-d[6]:+5.2f}; {v[7]:4.1f}")
                print(f"     {total:3.0f} {part:.1f}  {w:4.1f} {s:4.1f}   {f[0]:5.2f} {f[1]:5.2f} {f[2]:4.2f} {f[3]:5.2f} {f[5]:5.2f} {f[6]:4.2f} {f[7]:4.1f}  ", " | ".join(row) if s > 0 else "no store, all the same")

    print(f"   the sums differ by what comes up from the far water table to roots once the store is dry: {far:.4f} mm at most; soil wetted from under more than with free access: {wetted:.2f} mm at most")


def turns(f, lo, hi):
    """Where f goes from under nought to over it."""
    if f(lo) >= 0:
        return f"under {lo:g}"
    if f(hi) < 0:
        return f"over {hi:g}"
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if f(mid) >= 0 else (mid, hi)
    return f"{hi:.2f}"


def bonus():
    print(f"drawn with part of the total under the roots less with none, mm, free and at ceilings {MOST}; the ceiling at which it is nought; the least that is within {MARK:.0f} mm of free access, within 0.1 mm")
    for h, hill in enumerate(HILLS):
        for total in TOTALS:
            dry = drew(h, total, 0.0)[0]
            for part in PARTS[1:]:
                free = drew(h, total, part)[0]
                row = " ".join(f"{drew(h, total, part, m)[0] - dry:+.2f}" for m in (np.inf, *MOST))
                near = [turns(lambda m, a=a, h=h, total=total, part=part, free=free: a - (free - drew(h, total, part, m)[0]), 1e-3, 3.0) for a in (MARK, 0.1)]
                nought = turns(lambda m, h=h, total=total, part=part, dry=dry: drew(h, total, part, m)[0] - dry, 1e-3, 3.0) if free > dry else "never a gain"
                print("  ", *hill, f"{total:.0f} {part}   {row}   {nought}   {near[0]} {near[1]}")


def every():
    print(f"every state there can be, totals 5 to 160 mm by 5, 21 shares: most that a ceiling takes, mm, at which total and share; and the states over {MARK:.0f} mm, %; in 30 and 60 days. The least ceiling with none over")
    totals = [float(t) for t in range(5, 165, 5)]
    for h, hill in enumerate(HILLS):
        for days in (SPAN, 60):
            free = {(t, p): drew(h, t, p, days=days)[0] for t in totals for p in np.linspace(0, 1, 21)}

            def lost(most, h=h, days=days, free=free):
                return {k: v - drew(h, *k, most, days)[0] for k, v in free.items()}

            row = []
            for most in (0.1, *MOST):
                d = lost(most)
                at = max(d, key=d.get)
                row.append(f"{most}: {d[at]:.2f} at {at[0]:.0f}, {at[1]:.2f} ({100 * np.mean(np.array(list(d.values())) > MARK):.0f} %)")
            lo, hi = 0.0, 3.0
            for _ in range(12):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if max(lost(mid).values()) <= MARK else (mid, hi)
            print("  ", *hill, days, "; ".join(row), f"; {hi:.2f}")


def rule():
    print("the rule by hand on the engine's states, soil and store at the start its only news: what is asked of the store at the first instant, k as the store alone would drain in 30 days, drawn from under by hand and by the engine, mm; free and by ceiling")
    worst = {}
    for h, hill in enumerate(HILLS):
        base, sy, _, loose, fall = OWN[h][7:12]
        for total in TOTALS:
            for part in PARTS[1:]:
                w, s = state(total, part, h)
                short, k = ASKED * max(1 - w / (LINE * CAP), 0.0), -math.log(max(1 - _shed(s, 10.0, base, sy, loose, fall) / s, 1e-6)) / 10
                row = []
                for most in (np.inf, *MOST):
                    a, b = by_hand(min(short, most), s, k, SPAN), drew(h, total, part, most)[1]
                    worst.setdefault(most, []).append(a - b)
                    row.append(f"{a:.1f} {b:.1f}")
                print("  ", *hill, f"{total:.0f} {part}  {short:.2f} {k:.3f}  ", " | ".join(row))
    print("   worst, by ceiling:", " ".join(f"{max(v, key=abs):+.1f}" for v in worst.values()))


def years():
    print(f"in made-up weather: the 72 runs of 80 years of soft_moss.py with a ceiling, less free: growth mm a year, worst of runs, of means, runs over {GROWTH}; % of time empty, mean; mm a year drawn, mean, worst; signs changed; worst growth by share of days wet {SHARES}")
    free = runs(0.0, STEP)[0]
    for most in (0.1, *MOST):
        got = runs(0.0, STEP, most)[0]
        d = got - free
        a = np.abs(d[..., 0])
        print(f"  {most:4}  {a.max():.4f} {np.abs(d.mean(3)[..., 0]).max():.4f} {(a > GROWTH).sum():2} of {len(KEYS)}  {d[..., 3].mean():+.3f}  {d[..., 4].mean():+.2f} {d[..., 4].min():+.2f}  {((got < 0) != (free < 0))[..., 0].sum()}  ", " ".join(f"{a[:, s].max():.4f}" for s in range(3)))


def half():
    print("steps of 1/16, 1/32 day against 1/64: worst drawn, of free less ceiling, drained, mm")
    cases = [(h, t, p) for h in range(3) for t in TOTALS for p in PARTS]
    go = {n: np.array([[drew(*c, most, fine=n)[[0, 3]] for most in (np.inf, *MOST)] for c in cases]) for n in (16, 32, 64)}
    for n in (16, 32):
        d = go[n] - go[64]
        print(f"  1/{n}  {np.abs(d[..., 0]).max():.4f} {np.abs(d[..., 0] - d[:, :1, 0]).max():.4f} {np.abs(d[..., 1]).max():.4f}")


if __name__ == "__main__":
    ways = {"hand": hand, "table": table, "bonus": bonus, "every": every, "rule": rule, "years": years, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
