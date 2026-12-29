"""The month's rain in one-day showers, few or many, for even rain: does thin peat grow the same? Synthetic; see rain_days.yaml.

    uv run python experiments/groundwater/rain_days.py [same|bucket|dry|showers|scan|chance|half]     all of them without a word

Peat of 0.3 m, both drains mended, table 5 m down, on the three hills of empty_bog.py and by the rule proposed there: depth no deeper than the store, and old peat rots as in air while the store is empty.
"""

import sys
from unittest.mock import patch

import numpy as np
from empty_bog import HILLS, ground
from empty_bog import change as year_of_peat
from mound_slope import DAYS, FIRST, PET, STEPS, TAS, engine, rains, rules, side_by_side, sky, stride

from wold.engine import core
from wold.engine.core import _full

SHOWERS, SEEDS, FINE, MARK = (8, 4, 2, 1), range(4), 8, 0.03  # a month; histories; cuts of the engine's step; mm a year
THICK, TABLE = 0.3, 5.0
RULE = "store, dry rots"


def pattern(k, late=False, fine=FINE, whole=DAYS):
    """Steps of a month as shares of it, and the rain in each: `k` showers of a day, each at the start of its interval or half way on, or as late as it fits; their edges on steps. 0: even rain."""
    longest = DAYS / STEPS
    if k == 0:
        n = STEPS * fine
        return np.full(n, 1 / n), np.full((1, n), 1 / n)
    gap = whole / k
    starts = np.arange(k) * gap + late * min(gap / 2, gap - 1)
    edges = np.unique(np.r_[0, starts, starts + 1, whole])
    parts, falls = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if b - a < 1e-9:
            continue
        n = int(np.ceil((b - a) / longest - 1e-9)) * fine
        wet = ((starts <= a + 1e-9) & (b <= starts + 1 + 1e-9)).any()
        parts += [(b - a) / n / DAYS] * n
        falls += [(b - a) / n / k if wet else 0.0] * n
    assert abs(sum(falls) - 1) < 1e-12 and abs(sum(parts) * DAYS - whole) < 1e-9
    return np.array(parts), np.array(falls)[None]


def water(hill, seed, how):
    e = engine(ground(hill, THICK, TABLE))
    out, _, lost = stride(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, rains(hill[0], seed).ravel(), PET, *sky(e), *how, THICK)
    assert abs(lost) < 1e-7
    return out[:, 12 * FIRST :].reshape(len(out), -1, 12)


def told(hill, how):
    """Mean of the histories: litter in, old peat out, both, mm a year; then the least and most of a history; depth in the store m; share of the year empty; mm a year over the surface, sideways, drawn; the same peat by the engine's rule now."""
    v = [water(hill, s, how) for s in SEEDS]
    c = 1000 * np.array([year_of_peat(x, THICK, RULE) for x in v])
    x = np.mean(v, 0)
    return np.r_[c.mean(0), c[:, 2], x[0].mean(), x[8].mean(), x[6].sum(1).mean(), x[5].sum(1).mean(), x[7].sum(1).mean(), 1000 * np.mean([year_of_peat(y, THICK, "reported")[2] for y in v])]


def same():
    """The engine itself, given each shower and each dry spell as a month of its own length."""
    print("showers through Engine.month, told that a month is as long as each spell, against `stride`: most apart in yearly depth m and outflow mm; engine's lost water mm")
    worst = np.zeros(3)
    warm = TAS + 6  # no snow, whose thaw is by the month
    for h in HILLS:
        for k in (1, 4):
            parts, falls = pattern(k, True, 1)
            e, pr = engine(ground(h, THICK, TABLE), 1), rains(h[0], 0)[:6]
            white, thaw = core.eq.snow_share(warm, e.snow), core.eq.thaw(warm, np.zeros(12), e.melt)
            assert not white.any()
            out, _, _ = stride(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, pr.ravel(), PET, white, thaw, parts, falls, THICK)
            for m, rain in enumerate(pr.ravel()):
                was, deep = e.books[0, 0, 3], 0.0
                for part, fall in zip(parts, falls[0], strict=True):
                    with patch.object(core, "DAYS", DAYS * part):
                        got = e.month(*(np.full((1, 1), v) for v in (warm[m % 12], rain * fall, PET[m % 12] * part)))
                    deep += got["deep"].item() * part
                worst = np.maximum(worst, [abs(deep - out[1, m]), abs(e.books[0, 0, 3] - was - out[4, m]), np.abs(e.residual()).max()])
    print("  ", " ".join(f"{v:.0e}" for v in worst))
    assert worst.max() < 1e-7


def bucket():
    print("a bucket of C mm, demand E a day, a shower of E dt every dt: share of time empty, by hand 1 - C / (E dt), and stepped; C 60, E 2")
    c, e = 60.0, 2.0
    for gap in (10.0, 25.0, 30.0, 31.0, 40.0, 60.0, 120.0):
        w, n, dry = c, 200000, 0.0
        for _ in range(3):
            w = min(w + e * gap, c)
            left = w - e * gap * np.arange(n + 1) / n
            dry, w = np.mean(left[1:] <= 1e-9), max(left[-1], 0.0)
        print(f"  {gap:5.0f}  {max(0, 1 - c / (e * gap)):.4f} {dry:.4f}")


def spells(hill, month, gap, rain, months=60):
    """The same month over and over with a shower of a day each `gap` days: share of time the store is empty once settled, and mm over the surface a day."""
    e = engine(ground(hill, THICK, TABLE))
    how = pattern(1, False, 4, gap)
    n = int(np.ceil(months * DAYS / gap))
    white, thaw = sky(e)
    out, _, lost = stride(rules(e, 0), 0, np.zeros((1, 1)), 1, 0.0, 0.0, np.full(n, rain * gap / DAYS), np.full(12, PET[month]), np.full(12, white[month]), np.full(12, thaw[month]), *how, THICK)
    assert abs(lost) < 1e-7
    last = out[:, n // 2 :].sum(1) / (n - n // 2) / gap
    return last[8] * DAYS, last[6]


def dry():
    e = engine(ground(HILLS[0], THICK, TABLE))
    full = _full(e._base[0, 0], e._held_yield[0, 0], e._loose[0, 0])
    print(f"the store holds {full:.1f} mm over its floor and the soil {e.cap[..., 0, 0].item():.1f}. From full with no rain: days until the store is empty, with drains and with none; full / demand; then the least days between showers that ever empty it, for the hill's mean rain, for rain that just meets demand, and for that with no drains")
    for h in HILLS:
        for month, name in ((6, "July"), (8, "September"), (10, "November")):
            e = engine(ground(h, THICK, TABLE))
            own, row = list(rules(e, 0)), []
            shut = own.copy()
            shut[9], shut[11] = 1e12, 0.0  # seep days, fall
            shut[10] = own[10] * 1e6  # the mound through loose peat
            n = 4000
            for r in (own, shut):
                out, _, _ = stride(tuple(r), 0, np.zeros((1, 1)), 1, 0.0, 0.0, np.r_[500.0, np.zeros(23)], np.full(12, PET[month]), np.zeros(12), np.full(12, 99.0), np.full(n, 1 / n), np.eye(1, n), THICK)
                row.append(((1 - out[8]).sum()) * DAYS)
            demand = PET[month] * e._open.item()
            gaps = []
            for rain, r in ((h[0] / 12, own), (demand, own), (demand, shut)):
                with patch(f"{__name__}.rules", lambda e, j, r=r: tuple(r)):
                    lo, hi = 1.5, 120.0
                    if spells(h, month, hi, rain)[0] <= 0:
                        gaps.append(np.inf)
                        continue
                    if spells(h, month, lo, rain)[0] > 0:
                        gaps.append(lo)
                        continue
                    for _ in range(14):
                        mid = (lo + hi) / 2
                        lo, hi = (lo, mid) if spells(h, month, mid, rain)[0] > 0 else (mid, hi)
                    gaps.append(hi)
            print(f"  {h[0]:5.0f} {h[1]:4} {h[2]:4.0f} {name:9}", " ".join(f"{v:6.1f}" for v in row), f"  {full * DAYS / demand:5.1f}  ", " ".join(f"{v:6.1f}" for v in gaps))


def line(name, v, base):
    d = v - base
    return f"    {name:14} {v[2]:+.4f}  {d[2]:+.4f} = {d[0]:+.4f} {d[1]:+.4f}   {np.abs(d[3:7]).max():.4f}   {v[7]:.4f} {100 * v[8]:.2f}   {v[9]:.1f} {v[10]:.1f} {v[11]:.1f}   {v[12]:+.3f}"


def showers():
    print("a year's growth mm; its change from even rain in the engine's 20 steps, = by litter in, by old peat out; most of a history's change; depth in the store m; % of the year empty; mm a year over the surface, sideways, drawn; growth by the engine's rule now")
    for h in HILLS:
        print("  hill", *h)
        ways = {"even, 20 steps": pattern(0, fine=1), "even, fine": pattern(0)} | {f"{k} a month{', late' if late else ''}": pattern(k, late) for k in SHOWERS for late in (False, True)}
        got = side_by_side(lambda w, h=h: told(h, w), ways.values())
        for name, v in zip(ways, got, strict=True):
            print(line(name, v, got[0]))


def scan():
    many = (30, 20, 15, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1)
    print("showers a month, days between; for each hill the change of growth from even rain, early and late showers, mm a year; most over hills; * passes", MARK)
    base = [told(h, pattern(0, fine=1))[2] for h in HILLS]
    for k in many:
        got = side_by_side(lambda j, k=k: told(HILLS[j[0]], pattern(k, j[1]))[2], [(i, late) for i in range(3) for late in (False, True)])
        d = [v - base[i // 2] for i, v in enumerate(got)]
        print(f"  {k:3} {DAYS / k:6.2f}  ", " ".join(f"{v:+.4f}" for v in d), f"  {np.abs(d).max():.4f} {'*' if np.abs(d).max() <= MARK else ''} {'SIGN' if min(got) < 0 else ''}")
    print("  single years, all hills, histories and both starts: % within the mark, worst mm, % of years whose sign turns")
    for k in SHOWERS:
        apart, turned = [], []
        for h in HILLS:
            for s in SEEDS:
                a = water(h, s, pattern(0, fine=1))
                for late in (False, True):
                    b = water(h, s, pattern(k, late))
                    x, y = (np.array([1000 * year_of_peat(v[:, [i]], THICK, RULE)[2] for i in range(v.shape[1])]) for v in (a, b))
                    apart.append(np.abs(y - x))
                    turned.append((y < 0) != (x < 0))
        print(f"  {k:3}  {100 * np.mean(np.array(apart) <= MARK):.0f} {np.max(apart):.3f} {100 * np.mean(turned):.0f}")


def chance():
    """Rain on days drawn by lot, each wet with the same chance, amounts drawn from an exponential law and scaled to the month's total."""
    print("wet days by lot: share of days wet; for each hill growth mm a year and its change from even rain, = by litter, by old peat; % of the year empty; longest dry spell in days, mean of the years; then the least and most change of a history. Days are drawn with seeds 100 to 103")
    base = [told(h, pattern(0, fine=1)) for h in HILLS]
    halves, each = 61, 4  # half days a month, steps in each
    parts = np.full(halves * each, 1 / (halves * each))
    for share in (0.7, 0.5, 0.3, 0.2, 0.1):
        falls, spell = [], []
        for s in SEEDS:
            rng = np.random.default_rng(100 + s)
            days = rng.random((180, 61)) < share  # two months at a time have 61 whole days
            days[np.arange(180), rng.integers(0, 30, 180)] |= ~days[:, :30].any(1)
            days[np.arange(180), rng.integers(31, 61, 180)] |= ~days[:, 31:].any(1)
            mm = (days * rng.exponential(1.0, days.shape)).ravel()
            by = np.repeat(mm, 2 * each).reshape(360, -1)
            falls.append(by / by.sum(1, keepdims=True))
            year = mm[122 * 30 :].reshape(-1, 366)
            spell.append(np.mean([max(map(len, "".join("1" if x > 0 else "0" for x in y).split("1"))) for y in year]))
        row, span = [], []
        for i, h in enumerate(HILLS):
            v = side_by_side(lambda s, h=h, falls=falls: water(h, s, (parts, falls[s])), SEEDS)
            c = 1000 * np.array([year_of_peat(x, THICK, RULE) for x in v])
            d = c.mean(0) - base[i][:3]
            row.append(f"{c[:, 2].mean():+.4f} {d[2]:+.4f} = {d[0]:+.4f} {d[1]:+.4f} {100 * np.mean([x[8] for x in v]):.2f}")
            span += list(c[:, 2] - base[i][3:7])
        print(f"  {share}  ", " | ".join(row), f"  {np.mean(spell):.1f}  {min(span):+.3f} {max(span):+.3f}")


def half():
    print("steps: the engine's cut in 1, 2, 4, 8, 16: growth mm a year, % of the year empty, mm over the surface; hill, showers a month (late)")
    for h in HILLS:
        for k in (0, 8, 4, 1):
            got = side_by_side(lambda f, h=h, k=k: told(h, pattern(k, True, f)), (1, 2, 4, 8, 16))
            print(f"  {h[0]:5.0f} {h[1]:4} {h[2]:4.0f} {k}  ", " ".join(f"{v[2]:+.4f}" for v in got), "  ", " ".join(f"{100 * v[8]:.3f}" for v in got), "  ", " ".join(f"{v[9]:.2f}" for v in got))


if __name__ == "__main__":
    ways = {"same": same, "bucket": bucket, "dry": dry, "showers": showers, "scan": scan, "chance": chance, "half": half}
    for word in sys.argv[1:] or ways:
        ways[word]()
