"""Foretell the hour the store runs dry, and cut a dry spell there and nowhere else. Does thin peat keep its time? Synthetic; see dry_alarm.yaml.

    uv run python experiments/groundwater/dry_alarm.py [hand|same|clock|runs|signs|half]     all of them without a word

Hills, histories, orders and strokes are those of rain_events.py. `_spells` is the one-cell bog of mound_slope.stride with the cut added.
"""

import math
import sys
from functools import cache

import numba as nb
import numpy as np
from empty_bog import HILLS, change, ground
from mound_slope import BETA, DRY, DRY_M, EMPTY, FIRST, PET, engine, rains, rules, side_by_side, sky
from rain_days import MARK, RULE, SEEDS, TABLE, THICK
from rain_events import BIG, SMALL, calendar
from rain_events import water as stepped
from rain_order import YEARS

from wold.engine import water as eq
from wold.engine.core import _LOOSE_FADE, _LOOSE_FLOW, _LOOSE_M, _LOOSE_YIELD, SHED_MM, _depth, _full, _shed, _taken_back, _weight_of_wetted
from wold.engine.params import DAYS

SHARES, FADE = (0.5, 0.3, 0.1), _LOOSE_FADE * math.log(10)
PAST = DRY_M + 0.005  # m; a step cut at the very depth where moss dries may end short of it, and the next then draws as if it were wet
LINE = 1 - eq.EASY  # share of the soil's water under which it gives less than is asked
FROZEN, MOVING, TOLD = 1, 2, 3
NODES = {n: tuple(np.ascontiguousarray(v) for v in np.polynomial.legendre.leggauss(n)) for n in (1, 2, 4, 8, 16, 32, 64)}


@nb.njit(nogil=True)
def _drains(z, held, base, seep, loose, fall):
    """mm a day off a store that stands `z` m down: `core._shed` at an instant, and the leak."""
    flow = 1000 * 10**_LOOSE_FLOW * math.exp(-FADE * z)
    return (base - z) * flow * math.pi**2 / (4 * (2 * loose)**2) + max(fall, 0.0) * flow + held / seep


@nb.njit(nogil=True)
def _alarm(kind, w, held, asks, moss, cap, base, sy, seep, loose, fall, at, weigh):
    """Days until `held` mm are gone, days until the water is as deep as dries the moss, and rates worked out. `asks` mm a day of the roots.
    FROZEN: the soil gives what it does at the start, and the store the rest. MOVING: the soil dries as it goes, and stays as wet as the water standing in it."""
    z0, slope = _depth(held, base, sy, loose), (_LOOSE_YIELD - sy) / _LOOSE_M
    days, dries, count, dry = 0.0, 0.0, 0, LINE * cap
    turns = (z0, min(PAST, base) if z0 <= DRY_M else z0, base)
    for a, b in ((turns[0], turns[1]), (turns[1], turns[2])):
        if b > a:
            q = asks * (DRY if moss > 0 and a > DRY_M else 1.0)
            here = a
            for i in range(at.size):
                z, dz = (a + b) / 2 + (b - a) / 2 * at[i], (b - a) / 2 * weigh[i]
                if kind == MOVING:  # even slices
                    dz = (b - a) / at.size
                    z = here + dz / 2
                yields = 1000 * (_LOOSE_YIELD - slope * z if z < _LOOSE_M else sy)
                gives = q * min(w / dry, 1.0)
                off = _drains(z, held, base, seep, loose, fall)
                t = yields * dz / (off + q - gives)
                if kind == MOVING:
                    gives = q * min(max(w - gives * t / 2, 0.0) / dry, 1.0)
                    t = yields * dz / (off + q - gives)
                    here += dz
                    stands = cap * (1 - here / base)
                    if w - gives * t < stands:
                        t, w = (yields * dz + max(w - stands, 0.0)) / (off + q), stands
                    else:
                        w -= gives * t
                days += t
                count += 1
        if b == turns[1]:
            dries = days
    return days, dries, count


@nb.njit(nogil=True)
def _one(own, w, sub, snow, held, table, rain, pet, white, thaw, dt, exact, most=np.inf, keep=0.0):
    """One step of `mound_slope._stride` with one cell of loose peat. `exact`: soil under its line dries by e, and not by the engine's implicit step. `most`: mm a day that roots can draw from water under them; `keep`: mm there when it falls out of their reach."""
    cap, cap_top, depth, k, hb, lam, top_roots, base, sy, seep, loose, fall, sy_table, top_table, recession, height, demand, moss = own
    full, low = _full(base, sy, loose), max(depth * (1 - cap_top / max(cap, 1e-9)), 1e-9)
    below = max(height - table / (1000 * sy_table), 0.0)
    perched = held > EMPTY
    if perched:
        below = min(below, _depth(held, base, sy, loose))
    before = below
    reach = eq.rise_max(below - depth, k, hb, lam) * DAYS * dt if dt > 0 else 0.0
    if perched:
        reach = min(reach, max(held - keep, 0.0), most * DAYS * dt)
    q = demand * (DRY if moss > 0 and below > DRY_M else 1.0)
    if exact:
        snow, wet = eq._snow(snow, rain, white, dt, thaw)
        w += wet
        drain = max(w - cap, 0.0)
        w -= drain
        d, dry = q * pet * dt, LINE * cap
        easy = min(max(w - dry, 0.0), d)
        w1 = w - easy
        w1 = w1 * math.exp(-(d - easy) / dry)
        e = w - w1
        rise = min(reach, max(d - e, 0.0))
        w, e = w1, e + rise
    else:
        w, sub, snow, _, e, _, rise, drain, _, _ = eq.detailed(w, sub, snow, rain, pet * dt, white, thaw, 0.0, q, cap, cap_top, top_roots, reach, dt, 0.0)
    x = held + drain - rise if perched else held + drain
    gain = 0.0 if perched else -rise
    under = max(depth - _depth(x, base, sy, loose), 0.0)
    up = _taken_back(cap - cap_top, under / low, sub, x)
    sub += up
    x -= up
    up = _taken_back(cap_top, max(under - low, 0.0) / max(depth - low, 1e-9), w, x)
    w += up
    x -= up
    over = max(x - full, 0.0)
    x -= over
    leak = x * (1 - math.exp(-DAYS * dt / seep))
    fulls = _depth(x - leak, base, sy, loose)
    leak += _shed(x - leak, DAYS * dt, base, sy, loose, fall)
    held = x - leak
    if dt > 0:
        table, ran = eq.table(table, gain + leak, top_table, DAYS * dt, recession)
    else:
        table, ran = table + gain + leak, 0.0
    return w, sub, snow, held, table, before, fulls, over, leak, e, ran


@nb.njit(nogil=True)
def _spells(own, pr, pet, white, thaw, parts, falls, thick, alarm, cut, credit, moss_too, exact, at, weigh, log):
    """Months as `_stride` tells them. `alarm`: none, or which. `cut`: a step ends when it rings; `moss_too`: and when the moss dries. `credit`: the store is empty from the alarm on, and not for half of any step that ends so.
    Also soil and store, mm, met by each stroke; what each alarm foretold; what was left at it; steps and rates counted; water lost."""
    cap, cap_top, base, sy, seep, loose, fall, sy_table, height, demand, moss = own[0], own[1], own[7], own[8], own[9], own[10], own[11], own[12], own[15], own[16], own[17]
    w, sub, snow, held, table = cap_top, cap - cap_top, 0.0, 0.0, 0.0
    out, books, began = np.zeros((12, pr.size)), 0.0, cap
    most = parts.size * (pr.size // parts.shape[0])
    met, rang, n, r = np.zeros((most, 2)), np.zeros((most if log else 1, 7)), 0, 0
    steps, rates, left, rings = 0, 0, 0.0, 0
    for m in range(pr.size):
        c, row = m % 12, m % parts.shape[0]
        for part in range(parts.shape[1]):
            whole, rain = parts[row, part], pr[m] * falls[row, part]
            if whole <= 0 and falls[row, part] <= 0:
                continue
            if whole <= 0:
                met[n] = cap - w - sub, held
                n += 1
            ends_at, dries_at = whole, whole
            was_wet = held > EMPTY
            if alarm > 0 and whole > 0 and was_wet:
                a_day = demand * pet[c] / DAYS
                if log or alarm == TOLD:
                    s, t, wet = (w, sub, snow, held, table), 0.0, _depth(held, base, sy, loose) <= DRY_M
                    while t < whole - 1e-12 and s[3] > EMPTY:
                        h = min(1 / 16 / DAYS, whole - t)
                        o = _one(own, *s, 0.0, pet[c], white[c], thaw[c], h, exact)
                        s = o[:5]
                        if wet and dries_at == whole and _depth(s[3], base, sy, loose) > PAST:
                            dries_at = min(t + h, whole)
                        t += h
                    if s[3] <= EMPTY:
                        ends_at = t
                if alarm != TOLD:
                    days, dries, k = _alarm(alarm, w + sub, held, a_day, moss, cap, base, sy, seep, loose, fall, at, weigh)
                    ends_at, dries_at = min(days / DAYS, whole), min(dries / DAYS, whole)
                    rates += k
                if log:
                    a = _alarm(FROZEN, w + sub, held, a_day, moss, cap, base, sy, seep, loose, fall, at, weigh)[0]
                    b = _alarm(MOVING, w + sub, held, a_day, moss, cap, base, sy, seep, loose, fall, at, weigh)[0]
                    rang[r] = whole * DAYS, held, cap - w - sub, ends_at * DAYS if ends_at < whole else np.inf, a, b, snow
                    r += 1
            elif alarm > 0 and whole > 0:
                ends_at = 0.0
            t = 0.0
            for stop, use in ((dries_at, moss_too and was_wet and whole > 0), (ends_at, cut and was_wet and whole > 0), (whole, True)):
                if not use or (stop <= t and whole > 0) or (stop < whole and whole - stop < 1e-9):
                    continue
                dt = stop - t
                ends = max(height - table / (1000 * sy_table), 0.0)
                w, sub, snow, held, table, before, fulls, over, leak, e, ran = _one(own, w, sub, snow, held, table, rain, pet[c], white[c], thaw[c], dt, exact)
                steps += 1
                if held > EMPTY:
                    ends = min(ends, _depth(held, base, sy, loose))
                below = min(fulls, ends)
                start = _weight_of_wetted(FADE * max(ends - fulls, 0.0))
                level = min(ends, base) + (min(below, base) - min(ends, base)) * start
                out[0, m] += level * dt
                out[1, m] += (ends + (below - ends) * start) * dt
                out[2, m] += (level < 0.1) * dt
                out[3, m] += (BETA ** (100 * ends) * (1 - start) + BETA ** (100 * below) * start) * dt
                if alarm > 0 and credit:
                    out[8, m] += max(stop - max(ends_at, t), 0.0)
                else:
                    out[8, m] += ((1.0 if held <= EMPTY else 0.0) + (1.0 if before >= base else 0.0)) / 2 * dt
                out[9, m] += (min(ends, thick) + (min(below, thick) - min(ends, thick)) * start) * dt
                out[4, m] += ran + over
                out[5, m] += leak
                out[6, m] += over
                out[7, m] += e
                if stop == ends_at and stop < whole:
                    left += held
                    rings += 1
                t = stop
        out[10, m], out[11, m] = held, w + sub
        books += pr[m] - out[4, m] - out[7, m]
    return out, met[:n], rang[:r], left / max(rings, 1), steps / pr.size, rates / pr.size, books - (w + sub + snow + held + table - began)


# calendar's longest step, days; alarm; cut; credit; moss too; exact soil; nodes
WAYS = {
    "1/16 day": (1 / 16, 0, False, False, False, False, 1),
    "1 day": (1, 0, False, False, False, False, 1),
    "2 days": (2, 0, False, False, False, False, 1),
    "long": (np.inf, 0, False, False, False, False, 1),
    "long, told when empty": (np.inf, TOLD, False, True, False, False, 1),
    "cut, frozen": (np.inf, FROZEN, True, True, False, False, 16),
    "cut, moving soil": (np.inf, MOVING, True, True, False, False, 16),
    "cut, told": (np.inf, TOLD, True, True, False, False, 1),
    "cut, told, own count": (np.inf, TOLD, True, False, False, False, 1),
    "at the moss alone": (np.inf, FROZEN, False, False, True, False, 16),
    "at the moss, told empty": (np.inf, FROZEN, False, True, True, False, 16),
    "and at the moss, frozen": (np.inf, FROZEN, True, True, True, False, 16),
    "same, 4 rates a part": (np.inf, FROZEN, True, True, True, False, 4),
    "and at the moss, moving": (np.inf, MOVING, True, True, True, False, 16),
    "and at the moss, told": (np.inf, TOLD, True, True, True, False, 1),
    "and exact soil, moving": (np.inf, MOVING, True, True, True, True, 16),
    "1/16 day, exact soil": (1 / 16, 0, False, False, False, True, 1),
}
KEYS = [(h, s, o, i) for h in range(3) for s in SHARES for o in (BIG, SMALL) for i in SEEDS]
cal = cache(lambda share, seed, order, longest: calendar(share, seed, order, 1, longest))


def bog(key, way, log=False):
    h, share, order, seed = key
    longest, alarm, cut, credit, moss, exact, n = way
    e = engine(ground(HILLS[h], THICK, TABLE))
    own = rules(e, 0)
    assert own[0] == own[1] and own[10] > 0  # one layer of soil, loose peat
    got = _spells(own, rains(HILLS[h][0], seed, YEARS).ravel(), PET, *sky(e), *cal(share, seed, order, longest), THICK, alarm, cut, credit, moss, exact, *NODES[n], log)
    assert abs(got[-1]) < 1e-7, got[-1]
    return got


def grew(out):
    g = 1000 * np.array(change(out[:, 12 * FIRST :].reshape(12, -1, 12), THICK, RULE))
    assert abs(g[0] + g[1] - g[2]) < 1e-9
    return g


@cache
def runs(way):
    """Growth, litter, peat, % empty by run; soil's lack at each stroke; left at the alarm; steps and rates a month."""
    for k in KEYS:
        cal(k[1], k[3], k[2], way[0])
    got = side_by_side(lambda k: bog(k, way), KEYS)
    table = np.array([[*grew(g[0]), 100 * g[0][8, 12 * FIRST :].mean()] for g in got]).reshape(3, 3, 2, 4, 4)
    moves = np.mean([g[0][5].mean() for g in got]) / SHED_MM
    return table, [g[1] for g in got], np.mean([g[3] for g in got]), np.mean([g[4] for g in got]), np.mean([g[5] for g in got]), moves


def hand():
    print("dS/dt = -k S - E, S0 40 mm: k, E; days by log(1 + k S0 / E) / k; by Gauss with 2, 4, 8, 16 rates; S0 / E")
    for k, e in ((1e-8, 2.0), (1e-3, 2.0), (0.05, 2.0), (0.5, 2.0), (2.0, 0.5)):
        exact, row = math.log1p(k * 40 / e) / k, []
        for n in (2, 4, 8, 16):
            x, v = NODES[n]
            s = 20 + 20 * x
            row.append((20 * v / (k * s + e)).sum())
        print(f"  {k:g} {e}   {exact:.6f}   " + " ".join(f"{r:.6f}" for r in row) + f"   {40 / e:.4f}")
    print("the engine's curve at an instant against `_shed` over 1e-6 day, worst ratio less 1; days to empty 60, 30, 10, 3 mm in July, the soil full, at its line, half of it, dry, frozen, 64 rates; error of 1, 2, 4, 8, 16, 32 at worst, days, frozen and moving")
    for hill in HILLS:
        own = rules(engine(ground(hill, THICK, TABLE)), 0)
        cap, base, sy, seep, loose, fall = own[0], *own[7:12]
        off = max(abs(_drains(_depth(s, base, sy, loose), 0.0, base, seep, loose, fall) / (_shed(s, 1e-6, base, sy, loose, fall) * 1e6) - 1) for s in (5.0, 20.0, 40.0, 60.0))
        go = lambda kind, w, s, n, own=own: _alarm(kind, w, s, own[16] * PET[6] / DAYS, own[17], cap, base, sy, seep, loose, fall, *NODES[n])[0]  # noqa: E731
        cases = [(w * cap, s) for w in (1.0, LINE, LINE / 2, 0.0) for s in (60.0, 30.0, 10.0, 3.0)]
        print("  ", *hill, f"{off:.0e}  ", " | ".join(" ".join(f"{go(FROZEN, w * cap, s, 64):.1f}" for s in (60.0, 30.0, 10.0, 3.0)) for w in (1.0, LINE, LINE / 2, 0.0)))
        for kind in (FROZEN, MOVING):
            print("      ", " ".join(f"{max(abs(go(kind, *c, n) - go(kind, *c, 64)) for c in cases if kind == FROZEN or c[0] >= cap * (1 - _depth(c[1], base, sy, loose) / base)):.4f}" for n in (1, 2, 4, 8, 16, 32)))


def same():
    worst = 0
    for key in (KEYS[0], KEYS[30], KEYS[-1]):
        for longest in (1 / 16, np.inf):
            a = bog(key, (longest, 0, False, False, False, False, 1))[0][:, 12 * FIRST :].reshape(12, -1, 12)
            worst = max(worst, np.abs(a - stepped(HILLS[key[0]], key[3], cal(key[1], key[3], key[2], longest))).max())
    print(f"without an alarm, against mound_slope.stride: {worst:.0e}; soil gives less under {100 * LINE:.0f} % of its water; loose peat {_LOOSE_M} m")


def clock():
    print("each spell from the same water, stepped by 1/16 day beside the alarms: % of spells with snow lying, left out; spells that start with water; % that run dry; of those, foretold less told, days: median, 5th, 95th hundredths, frozen then moving; % of spells where the alarm rings and the store does not run dry, and the other way, frozen, moving")
    for h, hill in enumerate(HILLS):
        for share in SHARES:
            keys = [k for k in KEYS if k[0] == h and k[1] == share]
            r = np.concatenate([g[2] for g in side_by_side(lambda k: bog(k, (*WAYS["cut, told"][:-1], 32), True), keys)])
            snowy, r = np.mean(r[:, 6] > 0.01), r[r[:, 6] <= 0.01]
            told = np.isfinite(r[:, 3])
            row = []
            for a in (r[:, 4], r[:, 5]):
                d = np.minimum(a, r[:, 0])[told] - r[told, 3]
                row.append(" ".join(f"{v:+.2f}" for v in np.percentile(d, (50, 5, 95))) if told.any() else "none")
            wrong = [f"{100 * np.mean((a < r[:, 0]) & ~told):.2f} {100 * np.mean((a >= r[:, 0]) & told):.2f}" for a in (r[:, 4], r[:, 5])]
            print("  ", *hill, share, f"{100 * snowy:.0f} {len(r)} {100 * told.mean():.1f}   ", "   ".join(row), "   ", "   ".join(wrong))


def table():
    print(f"against the same strokes in steps of 1/16 day, 72 runs and 18 means: worst miss of growth mm a year, of runs, of means; runs over {MARK}; worst by litter, by old peat; % empty, worst and mean; signs changed, runs, means; soil's lack at the next shower, mm: mean error, root mean square, worst; mm left at the alarm; steps, rates of the alarm, and at most moves of shed water, a month; runs over at 0.5, 0.3, 0.1 wet, and where the worst is")
    truth, lack, *_ = runs(WAYS["1/16 day"])
    print("  the truth, big and small before long, by hill and 0.5, 0.3, 0.1 wet: " + "; ".join(" ".join(f"{truth[h, s, o, :, 2].mean():+.3f}" for s in range(3) for o in range(2)) for h in range(3)))
    for name, way in WAYS.items():
        got, soil, left, steps, rates, moves = runs(way)
        far = np.unravel_index(np.abs(got - truth)[..., 2].argmax(), (3, 3, 2, 4))
        d, dm = got - truth, got.mean(3) - truth.mean(3)
        e = np.concatenate([a - b for a, b in zip(soil, lack, strict=True)])
        a = np.abs(d)
        print(f"  {name:24} {a[..., 2].max():.4f} {np.abs(dm[..., 2]).max():.4f} {(a[..., 2] > MARK).sum():2}  {a[..., 0].max():.4f} {a[..., 1].max():.4f}  {a[..., 3].max():.2f} {d[..., 3].mean():+.3f}  {((got < 0) != (truth < 0))[..., 2].sum():2} {((got.mean(3) < 0) != (truth.mean(3) < 0))[..., 2].sum()}  {e.mean():+.2f} {np.sqrt((e**2).mean()):.2f} {np.abs(e).max():.1f}  {left:.3f}  {steps:5.1f} {rates:5.1f} {moves:4.1f}  over by share wet {(a[..., 2] > MARK).sum((0, 2, 3)).tolist()}, worst at {HILLS[far[0]][0]}/{HILLS[far[0]][1]}, {SHARES[far[1]]}")


def signs():
    truth = runs(WAYS["1/16 day"])[0][..., 2]
    was = (truth[:, :, 0] > 0) & (truth[:, :, 1] < 0)
    print(f"pairs where big before long grows and small before long loses: {was.sum()} of {was.size}; growth of each, big and small: " + "; ".join(f"{HILLS[h][0]}/{HILLS[h][1]} {SHARES[s]} wet {i}: {truth[h, s, 0, i]:+.4f} {truth[h, s, 1, i]:+.4f}" for h, s, i in np.argwhere(was)))
    print("kept; others made; true growth of every run whose sign is changed")
    for name, way in WAYS.items():
        got = runs(way)[0][..., 2]
        now = (got[:, :, 0] > 0) & (got[:, :, 1] < 0)
        print(f"  {name:24} {(now & was).sum()} {(now & ~was).sum()}  ", " ".join(f"{v:+.4f}" for v in truth[(got < 0) != (truth < 0)]))


def half():
    print("strokes in steps of 1/16, 1/32 day against 1/64: worst growth mm, % empty, mm of soil's lack at a shower")
    fine = runs((1 / 64, 0, False, False, False, False, 1))
    for n in (16, 32):
        g = runs((1 / n, 0, False, False, False, False, 1))
        d = np.abs(g[0] - fine[0])
        print(f"  1/{n}  {d[..., 2].max():.4f} {d[..., 3].max():.4f} {max(np.abs(a - b).max() for a, b in zip(g[1], fine[1], strict=True)):.2f}")
    print("rates in each part of the alarm, against 64: worst growth, mm; frozen, moving")
    for n in (1, 2, 4, 8, 16, 32):
        row = []
        for name in ("cut, frozen", "cut, moving soil"):
            a, b = (runs((*WAYS[name][:-1], k))[0] for k in (n, 64))
            row.append(f"{np.abs(a - b)[..., 2].max():.4f}")
        print(f"  {n:2} ", *row)


if __name__ == "__main__":
    ways = {"hand": hand, "same": same, "clock": clock, "runs": table, "signs": signs, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
