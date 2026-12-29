"""The same water in the soil or standing under it: do roots get as much of it in 30 days of July without rain? Synthetic; see two_pockets.yaml.

    uv run python experiments/groundwater/two_pockets.py [hand|same|pairs|least|first|pool|half]     all of them without a word

Hills, peat and drains of dry_alarm.py. The step is the engine's own, told apart by store: roots draw on the soil, and on the water under it for what the soil does not give.
"""

import math
import sys

import numba as nb
import numpy as np
from dry_alarm import LINE, _one
from empty_bog import HILLS, ground
from mound_slope import DRY, DRY_M, EMPTY, PET, engine, rules
from rain_days import TABLE, THICK

from wold.engine import water as eq
from wold.engine.core import _depth, _full, _shed, _taken_back
from wold.engine.params import DAYS

TOTALS, MOVES, SPAN, FINE, MARK = (40.0, 70.0, 100.0), (10.0, 20.0, 30.0), 30, 16, 2.0  # mm, mm, days, steps a day, mm
APART, SOIL_FIRST, STORE_FIRST = 0, 1, 2
TOLD = ("drawn", "of it from under", "wetted from under", "drained", "unmet", "soil left", "store left", "first day unmet", "day store dry", "soil adrift", "store adrift", "day roots are cut off", "stranded", "drained since")


@nb.njit
def _wets(held, cap, base, sy, loose):
    """The least the soil holds with `held` mm standing in it."""
    return cap * max(1 - _depth(held, base, sy, loose) / base, 0.0)


@nb.njit
def _most_under(total, cap, base, sy, loose):
    """As much of `total` as can stand under the roots with the soil no wetter than that makes it."""
    lo, hi = 0.0, min(total, _full(base, sy, loose))
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid + _wets(mid, cap, base, sy, loose) > total:
            hi = mid
        else:
            lo = mid
    return max(lo, total - cap)


@nb.njit
def _july(own, w, held, a_day, days, fine, pool, fixed, most, keep):
    """`days` without rain from `w` mm in the soil and `held` under it, as TOLD, mm and days. `pool`: before each step the two are shared out anew by their sum alone. `fixed`: moss asks as when dry throughout. `most`: mm a day that roots can draw from under. `keep`: mm in the store when its water falls out of their reach."""
    cap, cap_top, depth, k, hb, lam, top_roots, base, sy, seep, loose, fall, sy_table, top_table, recession, height, demand, moss = own
    out, dt, table, w0, s0, moved = np.zeros(len(TOLD)), 1 / (fine * DAYS), 0.0, w, held, 0.0
    out[7] = out[8] = np.inf
    if held <= EMPTY:
        out[8] = 0.0
    out[11] = np.inf
    if held <= keep + EMPTY:
        out[11], out[12] = 0.0, held
    for i in range(days * fine):
        if pool != APART:
            total = w + held
            new = max(total - cap, 0.0) if pool == SOIL_FIRST else _most_under(total, cap, base, sy, loose)
            moved += new - held
            w, held = total - new, new
        below = max(height - table / (1000 * sy_table), 0.0)
        perched = held > EMPTY
        if perched:
            below = min(below, _depth(held, base, sy, loose))
        reach = eq.rise_max(below - depth, k, hb, lam) * DAYS * dt
        if perched:
            reach = min(reach, max(held - keep, 0.0), most / fine)
        q = demand * (DRY if moss > 0 and (fixed or below > DRY_M) else 1.0)
        w1, _, _, _, e, asked, rise, _, _, _ = eq.detailed(w, 0.0, 0.0, 0.0, a_day / fine, 0.0, 0.0, 0.0, q, cap, cap_top, top_roots, reach, dt, 0.0)
        x = held - rise if perched else held
        up = _taken_back(cap_top, max(depth - _depth(x, base, sy, loose), 0.0) / depth, w1, x)
        x -= up
        leak = x * (1 - math.exp(-DAYS * dt / seep))
        leak += _shed(x - leak, DAYS * dt, base, sy, loose, fall)
        w, held = w1 + up, x - leak
        table, _ = eq.table(table, leak - (0.0 if perched else rise), top_table, DAYS * dt, recession)
        out[0] += e
        out[1] += rise if perched else 0.0
        out[2] += up
        out[3] += leak
        out[13] += leak if out[11] < np.inf else 0.0
        if out[11] == np.inf and held <= keep + EMPTY:
            out[11], out[12] = (i + 1) / fine, held
        out[4] += asked - e
        if asked - e > 1e-9 * asked and out[7] == np.inf:
            out[7] = i / fine
        if held <= EMPTY and out[8] == np.inf:
            out[8] = (i + 1) / fine
        if not perched:
            out[9] -= rise  # up from the far water table, no part of either
    out[5], out[6] = w, held
    out[9] += w - (w0 - moved - (out[0] - out[1]) + out[2])
    out[10] = held - (s0 + moved - out[1] - out[2] - out[3])
    return out


OWN = [rules(engine(ground(h, THICK, TABLE)), 0) for h in HILLS]
CAP, BASE, SY, SEEP, LOOSE = OWN[0][0], OWN[0][7], OWN[0][8], OWN[0][9], [o[10] for o in OWN]
A_DAY = PET[6] / DAYS


def july(h, w, held, days=SPAN, fine=FINE, pool=APART, fixed=False, most=np.inf, keep=0.0):
    """As TOLD; soil adrift is what came from far below when nothing is wrong."""
    out = _july(OWN[h], w, held, A_DAY, days, fine, pool, fixed, most, keep)
    assert abs(out[10]) < 1e-9 and abs(out[9]) < 1e-9, out
    return out


def least_wet(held, h=0):
    return _wets(held, CAP, BASE, SY, LOOSE[h])


def stands(total, held):
    """Whether soil and store can hold `total` so: the soil not over its brim, nor drier than the water standing in it leaves it."""
    return total - held <= CAP + 1e-9 and total - held >= least_wet(held) - 1e-9


def hand():
    print("P mm parked under ground T days before it is drawn, drained at k: lost by P (1 - e^-kT), and stepped, 0.05 and 0.2 a day")
    for k in (0.05, 0.2):
        row = []
        for p, t in ((10, 5), (20, 10), (30, 20)):
            s = float(p)
            for _ in range(t * 1000):
                s -= k / 1000 * s / (1 + k / 2000)
            row.append(f"{p * (1 - math.exp(-k * t)):.4f} {p - s:.4f}")
        print("  ", k, "  ".join(row))
    print("the engine's drains, July, on water over a dry floor and nothing drawn: 10, 20, 30 mm parked for 5, 10, 20 days: mm lost; the same k would have to be, a day")
    for h, hill in enumerate(HILLS):
        base, sy, _, loose, fall = OWN[h][7:12]
        row = []
        for p in MOVES:
            lost = [_shed(p, float(t), base, sy, loose, fall) for t in (5, 10, 20)]
            row.append(" ".join(f"{x:.1f}" for x in lost) + " (" + " ".join(f"{-math.log(max(1 - x / p, 1e-9)) / t:.3f}" for x, t in zip(lost, (5, 10, 20), strict=True)) + ")")
        print("  ", *hill, " | ".join(row))
    most = [_most_under(t, CAP, BASE, SY, LOOSE[0]) for t in TOTALS]
    print(f"moss wet asks {A_DAY:.2f} mm a day, dry {DRY * A_DAY:.2f}; the soil gives all asked over {LINE * CAP:.1f} mm; of 40, 70, 100 mm at most", " ".join(f"{m:.1f}" for m in most), "can stand under the roots, and at least", " ".join(f"{max(t - CAP, 0):.0f}" for t in TOTALS))


def same():
    worst = 0
    for h in range(3):
        for w, held in ((99.0, 1.0), (60.0, 30.0), (30.0, 10.0), (40.0, 0.0)):
            s = (w, 0.0, 0.0, held, 0.0)
            for _ in range(SPAN * FINE):
                s = _one(OWN[h], *s, 0.0, PET[6], 0.0, 0.0, 1 / (FINE * DAYS), False)[:5]
            v = july(h, w, held)
            worst = max(worst, abs(v[5] - s[0]), abs(v[6] - s[3]))
    print(f"soil and store after 30 days against dry_alarm.py's step: {worst:.0e} mm")


def pairs():
    print("30 days of July; mm: total, moved from soil to store out of as much in the soil as it holds; soil and store at the start; drawn, of it straight from under, soil wetted from under, drained, left in soil, in store; first day unmet, day the store is dry; drawn less than unmoved, with the switch, and with moss asking as when dry in both")
    for h, hill in enumerate(HILLS):
        print("  ", *hill)
        for total in TOTALS:
            s0 = max(total - CAP, 0.0)
            base, plain = july(h, total - s0, s0), july(h, total - s0, s0, fixed=True)
            for p in (0.0, *MOVES):
                held = s0 + p
                if not stands(total, held):
                    print(f"     {total:3.0f} {p:2.0f}  cannot be: {held:.0f} mm standing keeps {least_wet(held):.0f} in the soil, not {total - held:.0f}")
                    continue
                v = july(h, total - held, held)
                print(f"     {total:3.0f} {p:2.0f}  {total - held:4.0f} {held:4.0f}   {v[0]:5.1f} {v[1]:4.1f} {v[2]:4.1f} {v[3]:4.1f}  {v[5]:5.1f} {v[6]:4.1f}   {v[7]:4.1f} {v[8]:4.1f}   {v[0] - base[0]:+5.2f} {july(h, total - held, held, fixed=True)[0] - plain[0]:+5.2f}")


def spread(h, total, days=SPAN, pool=APART, n=121, fixed=False):
    """Water under the roots, evenly from the least to the most of `total` there can be, and mm drawn from each."""
    lo, hi = max(total - CAP, 0.0), _most_under(total, CAP, BASE, SY, LOOSE[h])
    under = np.linspace(lo, hi, n)
    return under, np.array([july(h, total - s, s, days, pool=pool, fixed=fixed)[0] for s in under])


def least():
    print(f"the least move, from anywhere it may start, that changes what is drawn by over {2 * MARK:.0f} mm in 30 days, and from how much under; most that any move changes; for each total and hill, mm")
    totals = (20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150)
    for h, hill in enumerate(HILLS):
        for fixed in (False, True):
            row = []
            for total in totals:
                s, u = spread(h, float(total), n=401, fixed=fixed)
                far = np.abs(u[None] - u[:, None]) > 2 * MARK
                gap = np.where(far, np.abs(s[None] - s[:, None]), np.inf)
                i, j = np.unravel_index(gap.argmin(), gap.shape)
                row.append(f"{total}: " + (f"{gap[i, j]:.1f} from {min(s[i], s[j]):.0f}" if far.any() else "none") + f" ({np.ptp(u):.1f} of {np.ptp(s):.0f})")
            print("  ", *hill, "moss as when dry" if fixed else "moss by the switch", "; ".join(row))


def first():
    print(f"the same with as little under the roots at the start as may be: least move that costs or gives over {2 * MARK:.0f} mm; and the most a move gives and costs, with the move, mm; 40, 70, 80, 100 mm in all")
    for h, hill in enumerate(HILLS):
        row = []
        for total in (40.0, 70.0, 80.0, 100.0):
            s, u = spread(h, total, n=1201)
            d, move = u - u[0], s - s[0]
            far = np.flatnonzero(np.abs(d) > 2 * MARK)
            row.append((f"{move[far[0]]:.1f}" if far.size else "none") + f" ({d.max():+.1f} at {move[d.argmax()]:.0f}, {d.min():+.1f} at {move[d.argmin()]:.0f})")
        print("  ", *hill, "; ".join(row))


def pool():
    print(f"a rule that sees the total alone: drawn from the least and the most under, and the least worst miss any such rule can have, half the spread, {MARK:.0f} allowed; then the engine with the two shared anew at each step, soil first and store first: drawn, from either start, and its worst miss")
    for days in (10, SPAN, 60):
        for h, hill in enumerate(HILLS):
            row = []
            for total in TOTALS:
                s, u = spread(h, total, days)
                got = []
                for way in (SOIL_FIRST, STORE_FIRST):
                    _, v = spread(h, total, days, way, 5)
                    assert np.ptp(v) < 1e-9
                    got.append(f"{v[0]:.1f} {np.abs(u - v[0]).max():.1f}")
                row.append(f"{u[0]:.1f} {u[-1]:.1f} [{np.ptp(u) / 2:.2f}] {got[0]}, {got[1]}")
            print(f"  {days} days", *hill, "  | ".join(row))
    print("over all totals from 5 to 160 mm: half the spread at worst, mm, and at which total; in 10, 30, 60 days")
    for h, hill in enumerate(HILLS):
        row = []
        for days in (10, SPAN, 60):
            half = [np.ptp(spread(h, float(t), days, n=41)[1]) / 2 for t in range(5, 165, 5)]
            row.append(f"{max(half):.2f} at {5 + 5 * int(np.argmax(half))}")
        print("  ", *hill, ", ".join(row))


def half():
    print("steps of 1/16, 1/32 day against 1/64: worst drawn, of the difference in a pair, drained, first day unmet")
    cases = [(h, t, max(t - CAP, 0.0) + p) for h in range(3) for t in TOTALS for p in (0.0, *MOVES) if stands(t, max(t - CAP, 0.0) + p)]
    go = {n: np.array([july(h, t - s, s, fine=n) for h, t, s in cases]) for n in (16, 32, 64)}
    base = np.array([cases.index((h, t, max(t - CAP, 0.0))) for h, t, _ in cases])
    for n in (16, 32):
        with np.errstate(invalid="ignore"):  # never less never
            d = go[n] - go[64]
        met = np.isfinite(go[64][:, 7])
        print(f"  1/{n}  {np.abs(d[:, 0]).max():.4f} {np.abs(d[:, 0] - d[base, 0]).max():.4f} {np.abs(d[:, 3]).max():.4f} {np.abs(d[met, 7]).max():.3f}")
    print(f"soil and store each kept to {max(np.abs(v[:, 9:11]).max() for v in go.values()):.0e} mm")


if __name__ == "__main__":
    ways = {"hand": hand, "same": same, "pairs": pairs, "least": least, "first": first, "pool": pool, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
