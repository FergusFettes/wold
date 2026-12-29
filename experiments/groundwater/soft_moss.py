"""Let moss dry by degrees about 0.15 m and not all at once. Does thin peat grow the same? Synthetic; see soft_moss.yaml.

    uv run python experiments/groundwater/soft_moss.py [hand|same|runs|signs|edge|where|day|half]     all of them without a word

Hills, histories, orders and strokes are those of dry_alarm.py, and so is the step. Between DRY_M less and more half a width, what roots ask falls in a line from 1 to 0.7.
"""

import math
import sys
from functools import cache

import numba as nb
import numpy as np
from dry_alarm import FADE, KEYS, SHARES, _drains, _one, bog, cal, grew
from empty_bog import HILLS, ground
from mound_slope import BETA, DRY, DRY_M, EMPTY, FIRST, PET, engine, rains, rules, side_by_side, sky
from rain_days import MARK, TABLE, THICK
from rain_order import YEARS

from wold.engine.core import _LOOSE_M, _LOOSE_YIELD, _depth, _weight_of_wetted
from wold.engine.params import DAYS

WIDE = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3)  # m; the first three asked for, the last as wide as the peat is deep
BINS, FINE = 60, 1 / 16  # of 5 mm; days
SPELLS = np.array([1.0, 3.0, 10.0, 30.0])  # days
KINDS = ("whole", "stopped inside", "begun inside", "both inside")


@nb.njit(nogil=True)
def _asks(z, wide):
    """What moss asks with water `z` m down, of what wet moss asks."""
    if wide <= 0:
        return DRY if z > DRY_M else 1.0
    return 1 - (1 - DRY) * min(max((z - DRY_M) / wide + 0.5, 0.0), 1.0)


@nb.njit(nogil=True)
def _airs(a, u0, u1, dt, lag):
    """Air's work in peat, `a`, that comes to `u` by e in `lag` days as peat dries and falls to it at once as it wets, while `u` goes evenly from u0 to u1 in `dt` days: `a` at the end, and its sum over the days."""
    if lag <= 0:
        return u1, (u0 + u1) / 2 * dt
    a = min(a, u0)
    s = (u1 - u0) / dt
    rest, gone = a - u0 + s * lag, -math.expm1(-dt / lag)
    return min(u1 - s * lag + rest * (1 - gone), u1), (u0 + u1) / 2 * dt - s * lag * dt + rest * lag * gone


@nb.njit(nogil=True)
def _breathes(a, u0, u1, dt, dries, wets):
    """`_airs`, but that it takes `wets` days to fall to `u` as it took `dries` to rise. Within a step the two cross once at most."""
    if wets <= 0:
        return _airs(a, u0, u1, dt, dries)
    s, days, now = (u1 - u0) / dt, 0.0, 0.0
    for _ in range(2):
        u, left = u0 + s * now, dt - now
        over = a > u or (a == u and s < 0)
        lag = wets if over else dries
        if lag <= 0:  # it keeps with u to the end
            return u1, days + (u + u1) / 2 * left
        rest, t, met = a - u + s * lag, left, False
        if s != 0 and (a > u) == (s > 0) and a != u and lag * math.log(rest / (s * lag)) < left:
            t, met = lag * math.log(rest / (s * lag)), True
        gone = -math.expm1(-t / lag)
        days += (u + s * t / 2) * t - s * lag * t + rest * lag * gone
        now += t
        a = u0 + s * now if met else u + s * t - s * lag + rest * (1 - gone)
        if not met:
            break
        u_next = u0 + s * now
        if dt - now <= 0:
            break
        a = u_next - 1e-15 * (1 if s > 0 else -1)  # from here on it trails on the other side
    return a, days


@nb.njit(nogil=True)
def _months(own, pr, pet, white, thaw, parts, falls, thick, wide, bands, first, most, keep, guards, hold, lags, wets):
    """Months as `dry_alarm._spells` tells them without an alarm. After month `first`, days spent by depth of water, the last bin empty; and for each width in `bands`
    what a slope of that width would ask more than the switch on this run's own water, mm, by kind of spell between strokes: falls through the whole band, stops in it, begins in it, or both; with how many of each and their days in the band.
    For each mm in `guards`, by month: share of time peat is bare when a store of less guards it by so much of that; share of time with less than that but some; and what guard is had then.
    With a store of less than `hold` mm guarding so: for each of `lags`, days, and of `wets`, by month the share of time air works (`_breathes`); and by SPELLS, days from full guard to full guard again, after `first`: how many, days bare, and days air works for each lag. And how far air is in at the end."""
    cap, cap_top, base, sy, loose, sy_table, height, demand = own[0], own[1], own[7], own[8], own[10], own[12], own[15], own[16]
    w, sub, snow, held, table = cap_top, cap - cap_top, 0.0, 0.0, 0.0
    out, books, time = np.zeros((12, pr.size)), 0.0, np.zeros(BINS + 1)
    more, now = np.zeros((bands.size, len(KINDS), 3)), np.zeros((bands.size, 2))
    began, bare = base, np.zeros((guards.size, 3, pr.size))
    aired, airs, spells, spell = np.zeros((lags.size, pr.size)), np.zeros(lags.size), np.zeros((SPELLS.size + 1, 2 + lags.size)), np.zeros(2 + lags.size)
    for m in range(pr.size):
        c, row = m % 12, m % parts.shape[0]
        for part in range(parts.shape[1]):
            dt, rain = parts[row, part], pr[m] * falls[row, part]
            if dt <= 0 and falls[row, part] <= 0:
                continue
            z = _depth(held, base, sy, loose) if held > EMPTY else base
            if dt <= 0:  # a stroke ends one spell and begins the next
                for b in range(bands.size):
                    top, foot = DRY_M - bands[b] / 2, DRY_M + bands[b] / 2
                    if now[b, 1] > 0:
                        kind = (0 if began <= top else 2) + (0 if z >= foot else 1)
                        more[b, kind] += np.array([now[b, 0], 1.0, now[b, 1]])
                    now[b] = 0.0
            below = max(height - table / (1000 * sy_table), 0.0)
            if held > EMPTY:
                below = min(below, z)
            was, ends = held, max(height - table / (1000 * sy_table), 0.0)
            w, sub, snow, held, table, before, fulls, over, leak, e, ran = _one((*own[:16], demand * _asks(below, wide), 0.0), w, sub, snow, held, table, rain, pet[c], white[c], thaw[c], dt, False, most, keep)
            if dt <= 0:
                began = _depth(held, base, sy, loose) if held > EMPTY else base
            elif m >= first:
                time[BINS if below >= base else min(int(z / base * BINS), BINS - 1)] += dt * DAYS
                for b in range(bands.size):
                    if abs(below - DRY_M) < bands[b] / 2:
                        now[b, 0] += (_asks(below, bands[b]) - _asks(below, 0.0)) * demand * pet[c] * dt
                        now[b, 1] += dt * DAYS
            if held > EMPTY:
                ends = min(ends, _depth(held, base, sy, loose))
            below = min(fulls, ends)
            start = _weight_of_wetted(FADE * max(ends - fulls, 0.0))
            level = min(ends, base) + (min(below, base) - min(ends, base)) * start
            out[0, m] += level * dt
            out[1, m] += (ends + (below - ends) * start) * dt
            out[2, m] += (level < 0.1) * dt
            out[3, m] += (BETA ** (100 * ends) * (1 - start) + BETA ** (100 * below) * start) * dt
            out[8, m] += ((1.0 if held <= EMPTY else 0.0) + (1.0 if before >= base else 0.0)) / 2 * dt
            if dt > 0 and lags.size:
                u0 = 1 - (min(was / hold, 1.0) if was > EMPTY else 0.0)
                u1 = 1 - (min(held / hold, 1.0) if held > EMPTY else 0.0)
                if u0 <= 0 and spell[0] > 0:
                    if m >= first:
                        k = np.searchsorted(SPELLS, spell[0])
                        spells[k, 0] += 1
                        spells[k, 1:] += spell[1:]
                    spell[:] = 0.0
                if u0 > 0 or u1 > 0:
                    spell[0] += dt * DAYS
                    spell[1] += (u0 + u1) / 2 * dt * DAYS
                for b in range(lags.size):
                    airs[b], days = _breathes(airs[b], u0, u1, dt * DAYS, lags[b], wets[b])
                    aired[b, m] += days / DAYS
                    spell[2 + b] += days
            for b in range(guards.size):
                for s in (was, held):
                    guard = min(s / guards[b], 1.0) if s > EMPTY else 0.0
                    bare[b, 0, m] += (1 - guard) / 2 * dt
                    if EMPTY < s < guards[b]:
                        bare[b, 1, m] += dt / 2
                        bare[b, 2, m] += guard / 2 * dt
            out[9, m] += (min(ends, thick) + (min(below, thick) - min(ends, thick)) * start) * dt
            out[4, m] += ran + over
            out[5, m] += leak
            out[6, m] += over
            out[7, m] += e
        out[10, m], out[11, m] = held, w + sub
        books += pr[m] - out[4, m] - out[7, m]
    return out, time, more, bare, aired, spells, airs, books - (w + sub + snow + held + table - cap)


def moss(key, wide, longest=FINE, most=np.inf, keep=0.0, guards=(), hold=2.0, lags=(), wets=None):
    h, share, order, seed = key
    e = engine(ground(HILLS[h], THICK, TABLE))
    got = _months(rules(e, 0), rains(HILLS[h][0], seed, YEARS).ravel(), PET, *sky(e), *cal(share, seed, order, longest), THICK, wide, np.array(WIDE), 12 * FIRST, most, keep, np.array(guards, float), hold, np.array(lags, float), np.zeros(len(lags)) if wets is None else np.array(wets, float))
    assert abs(got[-1]) < 1e-7, got[-1]
    return got


@cache
def runs(wide, longest=FINE, most=np.inf, keep=0.0):
    """By run: growth, by litter, by old peat, mm a year; % of time empty; mm a year drawn, gone sideways; days by depth and what the slopes would ask, a year."""
    for k in KEYS:
        cal(k[1], k[3], k[2], longest)
    got = side_by_side(lambda k: moss(k, wide, longest, most, keep), KEYS)
    years = YEARS - FIRST
    late = [g[0][:, 12 * FIRST :] for g in got]
    row = [[*(lambda x: (x[2], x[0], x[1]))(grew(g[0])), 100 * v[8].mean(), v[7].sum() / years, v[5].sum() / years] for g, v in zip(got, late, strict=True)]
    return np.array(row).reshape(3, 3, 2, 4, 6), np.array([g[1] for g in got]).reshape(3, 3, 2, 4, -1) / years, np.array([g[2] for g in got]).reshape(3, 3, 2, 4, len(WIDE), 4, 3) / years


def hand():
    print("one whole crossing in July, the soil giving nothing: days a metre at 0.10, 0.15, 0.20 m down; its slope at 0.15, days a m2; then for each width what the slope draws more than the switch, mm: E x 0.3 x slope x width^2 / 24, and by 20,000 slices; and stopped at 0.15 m, less, mm: E x 0.3 x days a metre x width / 8, and by slices")
    for soil in ("gives all", "gives nothing"):
        for hill in HILLS:
            own = rules(engine(ground(hill, THICK, TABLE)), 0)
            base, sy, seep, loose, fall, a_day = *own[7:12], own[16] * PET[6] / DAYS

            def stay(z, base=base, sy=sy, seep=seep, loose=loose, fall=fall, a_day=a_day, soil=soil):
                yields = np.where(z < _LOOSE_M, 1000 * (_LOOSE_YIELD - (_LOOSE_YIELD - sy) / _LOOSE_M * z), 1000 * sy)
                pull = 0.0 if soil == "gives all" else a_day * (1 + DRY) / 2
                return yields / (np.array([_drains(float(x), 0.0, base, seep, loose, fall) for x in z]) + pull)

            at = stay(np.array([0.1, DRY_M, 0.2, DRY_M - 1e-4, DRY_M + 1e-4]))
            slope, row = (at[4] - at[3]) / 2e-4, []
            for wide in WIDE:
                z = DRY_M - wide / 2 + (np.arange(20000) + 0.5) * wide / 20000
                extra = (np.array([_asks(x, wide) - _asks(x, 0.0) for x in z]) * stay(z) * a_day) * wide / 20000
                assert abs(sum(_asks(x, wide) - _asks(x, 0.0) for x in z)) < 1e-6  # at an even speed, nothing
                row.append(f"{a_day * 0.3 * slope * wide**2 / 24:+.3f} {extra.sum():+.3f} ({-a_day * 0.3 * at[1] * wide / 8:+.3f} {extra[z < DRY_M].sum():+.3f})")
            print(f"   {soil:13}", *hill, " ".join(f"{v:.1f}" for v in at[:3]), f"{slope:.0f}  ", " | ".join(row))


def same():
    worst = max(np.abs(moss(k, 0.0)[0] - bog(k, (FINE, 0, False, False, False, False, 1))[0]).max() for k in (KEYS[0], KEYS[30], KEYS[-1]))
    print(f"with the switch, against dry_alarm.py's: {worst:.0e}")


def table():
    print(f"slope less switch, 72 runs and 18 means, steps of 1/16 day: growth mm a year, worst of runs, of means, runs over {MARK}, mean; worst by litter, by old peat; % empty, worst, mean; mm a year drawn, mean, least, most, and foretold from the switch's own water; signs changed, runs, means; worst mean at hill, share wet; runs over by share wet")
    truth, _, more = runs(0.0)
    m = truth[..., 0].mean(3)
    print("  the switch, big and small before long, by hill and 0.5, 0.3, 0.1 wet: " + "; ".join(" ".join(f"{m[h, s, o]:+.3f}" for s in range(3) for o in range(2)) for h in range(3)))
    for b, wide in enumerate(WIDE):
        got = runs(wide)[0]
        d, dm = got - truth, got.mean(3) - truth.mean(3)
        a, at = np.abs(d), np.unravel_index(np.abs(dm[..., 0]).argmax(), (3, 3, 2))
        print(
            f"  {100 * wide:3.0f} cm  {a[..., 0].max():.4f} {np.abs(dm[..., 0]).max():.4f} {(a[..., 0] > MARK).sum():2} {d[..., 0].mean():+.4f}  {a[..., 1].max():.4f} {a[..., 2].max():.4f}  {a[..., 3].max():.2f} {d[..., 3].mean():+.3f}  {d[..., 4].mean():+.2f} {d[..., 4].min():+.2f} {d[..., 4].max():+.2f} {more[..., b, :, 0].sum(-1).mean():+.2f}"
            f"  {((got < 0) != (truth < 0))[..., 0].sum():2} {((got.mean(3) < 0) != (truth.mean(3) < 0))[..., 0].sum()}  {HILLS[at[0]][0]}/{HILLS[at[0]][1]} {SHARES[at[1]]}  {(a[..., 0] > MARK).sum((0, 2, 3)).tolist()}"
        )
    print("  by hill and share wet, means: growth, slope less switch, mm a year, at each width; drawn, the same; and at 10 cm % empty")
    for h, hill in enumerate(HILLS):
        for s, share in enumerate(SHARES):
            d = [(runs(w)[0] - truth)[h, s].mean((0, 1)) for w in WIDE]
            print("    ", *hill, share, " ".join(f"{v[0]:+.4f}" for v in d), "  ", " ".join(f"{v[4]:+.2f}" for v in d), f"  {d[2][3]:+.3f}")


def signs():
    truth = runs(0.0)[0][..., 0]
    was = (truth[:, :, 0] > 0) & (truth[:, :, 1] < 0)
    print(f"pairs where big before long grows and small before long loses: {was.sum()} of {was.size}; kept, others made; true growth of every run whose sign changes")
    for wide in WIDE:
        got = runs(wide)[0][..., 0]
        now = (got[:, :, 0] > 0) & (got[:, :, 1] < 0)
        print(f"  {100 * wide:3.0f} cm  {(now & was).sum()} {(now & ~was).sum()}  ", " ".join(f"{v:+.4f}" for v in truth[(got < 0) != (truth < 0)]), "  the six:", " ".join(f"{a:+.4f}/{b:+.4f}" for a, b in zip(got[:, :, 0][was], got[:, :, 1][was], strict=True)))


def edge():
    truth = runs(0.0)[0]
    g = truth[..., 0]
    print(f"between 15 and 20 cm: worst growth of runs, of means, mm a year; runs over {MARK}; of the six pairs, kept. The switch draws {truth[..., 4].min():.0f} to {truth[..., 4].max():.0f} mm a year")
    was = (g[:, :, 0] > 0) & (g[:, :, 1] < 0)
    for wide in (0.15, 0.16, 0.17, 0.18, 0.19, 0.2):
        got = runs(wide)[0][..., 0]
        print(f"  {100 * wide:.0f} cm  {np.abs(got - g).max():.4f} {np.abs((got - g).mean(3)).max():.4f} {(np.abs(got - g) > MARK).sum()}  {(was & (got[:, :, 0] > 0) & (got[:, :, 1] < 0)).sum()}")


def where():
    _, time, more = runs(0.0)
    print("the switch's own water. Days a year with water within 1, 2.5, 5 cm above 0.15 m and below it; empty; under 0.15 m in all")
    for h, hill in enumerate(HILLS):
        for s, share in enumerate(SHARES):
            t = time[h, s].mean((0, 1))
            print("  ", *hill, share, " ".join(f"{t[30 - n : 30].sum():.1f} {t[30 : 30 + n].sum():.1f} " for n in (2, 5, 10)), f" {t[BINS]:.1f}  {t[30:].sum():.1f}")
    print("what a slope would ask more on that water, mm a year, and spells a year, by kind of spell: " + ", ".join(KINDS) + "; and all")
    for b, wide in enumerate(WIDE):
        for h, hill in enumerate(HILLS):
            for s, share in enumerate(SHARES):
                v = more[h, s, :, :, b].mean((0, 1))
                print(f"  {100 * wide:3.0f} cm", *hill, share, "  ".join(f"{v[k, 0]:+.3f} ({v[k, 1]:.1f})" for k in range(4)), f"  {v[:, 0].sum():+.3f}")


def day():
    print("steps of a day against 1/16, each width with itself: worst growth of runs, of means, mm a year; signs changed")
    for wide in (0.0, *WIDE[:3]):
        a, b = runs(wide, 1.0)[0][..., 0], runs(wide)[0][..., 0]
        print(f"  {100 * wide:3.0f} cm  {np.abs(a - b).max():.4f} {np.abs((a - b).mean(3)).max():.4f} {((a < 0) != (b < 0)).sum()}")


def half():
    print("steps of 1/16, 1/32 day against 1/64: worst growth mm, % empty, mm a year drawn; and worst change of slope less switch in growth")
    fine = {w: runs(w, 1 / 64)[0] for w in (0.0, 0.02, 0.1)}
    for n in (16, 32):
        for w, f in fine.items():
            g = runs(w, 1 / n)[0]
            d, e = np.abs(g - f), np.abs((g - runs(0.0, 1 / n)[0]) - (f - fine[0.0]))
            print(f"  1/{n} {100 * w:3.0f} cm  {d[..., 0].max():.4f} {d[..., 3].max():.4f} {d[..., 4].max():.3f}   {e[..., 0].max():.4f}")


if __name__ == "__main__":
    ways = {"hand": hand, "same": same, "runs": table, "signs": signs, "edge": edge, "where": where, "day": day, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
