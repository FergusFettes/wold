"""Mound over the whole strip, slope at twice the rate: each alone and both, against a hill resolved from stream to divide. Issue 63, synthetic; see mound_slope.yaml.

    uv run python experiments/groundwater/mound_slope.py [same|clock|water|pulse|bog|steady|test|thin|peat|low|grid]     all of them without a word

The four ways are given to the engine as it is, by distance and slope alone: its mound goes as 1 / way^2 and its slope as slope / (2 way), and neither is used for anything else here.
`walk` is the engine's month for one kind of ground, with the engine's own compiled rules for soil, rise and leak. With one cell it must give the engine's
numbers; with many the same rules run in each cell and the water held moves between them.
"""

import math
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numba as nb
import numpy as np
from mound_length import DEEP, LEVELS, soil, strips, tilted
from scipy.linalg import expm

from wold.engine import Engine
from wold.engine import water as eq
from wold.engine.core import _LOOSE_FADE, _LOOSE_FLOW, _depth, _full, _shed, _taken_back, _weight_of_start, _weight_of_wetted
from wold.engine.core import _MOSS_DRY as DRY
from wold.engine.core import _MOSS_DRY_M as DRY_M
from wold.engine.core import EMPTY_MM as EMPTY
from wold.engine.params import CANOPY, DAYS, VALUE
from wold.history import peat

WAYS = {"now": (1, 1), "mound": (4, 1), "slope": (1, 2), "both": (4, 2)}  # mound's rate over this; slope's rate times this
SLOPES, LENGTHS, RAINS, SEEDS = (0.0, 0.01, 0.05, 0.2), (100.0, 300.0, 600.0), (800.0, 1140.0, 1600.0), range(4)
FIRST, YEARS, CELLS, STEPS = 10, 30, 200, 20  # years left out, years in all; the peat run's steps a month
BETA = VALUE["root_beta"]
M = np.cos(2 * np.pi * (np.arange(12) - 6.5) / 12)
TAS, PET = 8 + 6 * M, 500 / 12 * (1 + 0.9 * M)


def given(p, way):
    less, more = WAYS[way]
    far = math.sqrt(less)
    return replace(p, to_channel=p.to_channel * far, slope=p.slope * more * far)


def rains(rain, seed, years=YEARS):
    s = peat.SPREAD
    return rain / 12 * np.exp(np.random.default_rng(seed).normal(0, s, (years, 12)) - s**2 / 2)


def engine(p, steps=STEPS):
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", steps={k: steps for k in ("off", "simple", "fine", "detailed")})
    e._open = np.full_like(e._open, CANOPY["grass"][1])  # as history.peat.bogs
    return e


def make(lengths, slopes, bog=0.0, texture="loam"):
    """Tight ground as history.peat.bogs starts from, or `bog` m of bog peat."""
    n = len(lengths)
    p = strips(lengths, texture, 0.0, bog or DEEP, tight=np.ones((n, 1), bool), bog=np.full(n, bog > 0))
    p = replace(p, slope=np.asarray(slopes, float)[:, None])
    return replace(p, texture=np.full((n, 1), "silt_loam")) if bog else p


def rules(e, j):
    """What `walk` needs of place j."""
    return tuple(float(v) for v in (
        e.cap[..., j, 0].item(), e.cap_top[..., j, 0].item(), e.ground.soil_depth[j, 0], *e._hyd[j, 0], e.top_roots[j, 0], e._base[j, 0], e._held_yield[j, 0], e._seep[j, 0], e._loose[j, 0], e._fall[j, 0],
        e._yield[j], e._top[j], e._recession[j], e.places.height[j, 0], e._open.item(), float(e._moss[j, 0])))  # fmt: skip


@nb.njit(nogil=True)
def _stride(own, kind, move, cells, wide, slope, pr, pet, white, thaw, parts, falls, thick):
    """Months of `pr`. `kind` 0: one store by the engine's leak. 1: `move` carries the cells' water one step on. 2: loose peat that runs downhill, cell by cell from the top.
    By month: hill's mean depth to water (no deeper than the floor), the same by the engine's count, share of time and ground within 0.1 m, roots under water,
    mm gone sideways, mm over the surface, mm drawn, share of time the store is empty, mean depth no deeper than `thick`, and at the month's end mm in the store and in the soil. Then each cell's depth by month, and the water unaccounted for.
    `parts`: the steps of a month, as shares of it, a row for each month and round again; one of no length takes in its rain at a stroke; `falls`: the share of the month's rain in each, a row for each month and round again."""
    cap, cap_top, depth, k, hb, lam, top_roots, base, sy, seep, loose, fall, sy_table, top_table, recession, height, demand, moss = own
    full = _full(base, sy, loose)
    low = max(depth * (1 - cap_top / max(cap, 1e-9)), 1e-9)
    w, sub, snow, held, table = np.full(cells, cap_top), np.full(cells, cap - cap_top), np.zeros(cells), np.zeros(cells), 0.0
    out, each = np.zeros((12, pr.size)), np.zeros((pr.size, cells))
    began, books = w.sum() / cells + sub.sum() / cells, 0.0
    before, fulls = np.zeros(cells), np.zeros(cells)
    for m in range(pr.size):
        c = m % 12
        row = m % parts.shape[0]
        for part in range(parts.shape[1]):
            dt = parts[row, part]
            if dt <= 0 and falls[m % falls.shape[0], part] <= 0:
                continue
            shut = 1 - math.exp(-DAYS * dt / seep)
            gain, shed, over_all = 0.0, 0.0, 0.0
            for i in range(cells):
                below = max(height - table / (1000 * sy_table), 0.0)
                perched = held[i] > EMPTY
                if perched:
                    below = min(below, _depth(held[i], base, sy, loose))
                before[i] = below
                reach = eq.rise_max(below - depth, k, hb, lam) * DAYS * dt if dt > 0 else 0.0  # without end where water touches the soil
                if perched:
                    reach = min(reach, held[i])
                q = demand * (DRY if moss > 0 and below > DRY_M else 1.0)
                w[i], sub[i], snow[i], _, e, _, rise, drain, _, _ = eq.detailed(w[i], sub[i], snow[i], pr[m] * falls[m % falls.shape[0], part], pet[c] * dt, white[c], thaw[c], 0.0, q, cap, cap_top, top_roots, reach, dt, 0.0)
                x = held[i] + drain - rise if perched else held[i] + drain
                gain -= (0.0 if perched else rise) / cells
                under = max(depth - _depth(x, base, sy, loose), 0.0)
                up = _taken_back(cap - cap_top, under / low, sub[i], x)
                sub[i] += up
                x -= up
                up = _taken_back(cap_top, max(under - low, 0.0) / max(depth - low, 1e-9), w[i], x)
                w[i] += up
                x -= up
                over = max(x - full, 0.0)
                over_all += over / cells
                held[i] = x - over
                out[7, m] += e / cells
            if kind == 0:
                x = held[0]
                leak = x * shut
                fulls[0] = _depth(x - leak, base, sy, loose)
                if loose > 0:
                    leak += _shed(x - leak, DAYS * dt, base, sy, loose, fall)
                held[0], shed = x - leak, leak
            elif kind == 1:
                was = held.sum()
                held = move @ held
                shed = (was - held.sum()) / cells
                for i in range(cells):
                    x = max(held[i] - full, 0.0)
                    held[i] -= x
                    over_all += x / cells
            else:
                comes, pull = 0.0, 1000 * 10**_LOOSE_FLOW * slope / wide * DAYS * dt
                for i in range(cells - 1, -1, -1):
                    x = held[i] + comes
                    lo, hi = 0.0, min(full, x)
                    if hi + pull * 10 ** (-_LOOSE_FADE * _depth(hi, base, sy, loose)) > x:
                        for _ in range(45):
                            mid = (lo + hi) / 2
                            if mid + pull * 10 ** (-_LOOSE_FADE * _depth(mid, base, sy, loose)) > x:
                                hi = mid
                            else:
                                lo = mid
                    held[i] = hi
                    comes = min(pull * 10 ** (-_LOOSE_FADE * _depth(hi, base, sy, loose)), x - hi)
                    over_all += (x - hi - comes) / cells
                shed = comes / cells
            for i in range(cells):
                ends = max(height - table / (1000 * sy_table), 0.0)
                if held[i] > EMPTY:
                    ends = min(ends, _depth(held[i], base, sy, loose))
                below, start = before[i], 0.5
                if kind == 0:
                    if loose > 0:
                        below = min(fulls[0], ends)
                        start = _weight_of_wetted(_LOOSE_FADE * math.log(10) * max(ends - fulls[0], 0.0))
                    else:
                        start = _weight_of_start(DAYS * dt / seep)
                level = min(ends, base) + (min(below, base) - min(ends, base)) * start
                each[m, i] += level * dt
                out[0, m] += level * dt / cells
                out[1, m] += (ends + (below - ends) * start) * dt / cells
                out[2, m] += (level < 0.1) * dt / cells
                dry = (1.0 if held[i] <= EMPTY else 0.0) + (1.0 if before[i] >= base else 0.0)
                out[8, m] += dry / 2 * dt / cells
                out[9, m] += (min(ends, thick) + (min(below, thick) - min(ends, thick)) * start) * dt / cells
                out[3, m] += (BETA ** (100 * ends) * (1 - start) + BETA ** (100 * below) * start) * dt / cells
            gain += shed
            out[5, m] += shed
            out[6, m] += over_all
            if dt > 0:
                table, ran = eq.table(table, gain, top_table, DAYS * dt, recession)
            else:
                table, ran = table + gain, 0.0
            out[4, m] += ran + over_all
        out[10, m], out[11, m] = held.sum() / cells, (w.sum() + sub.sum()) / cells
        books += pr[m] - out[4, m] - out[7, m]
    left = (w.sum() + sub.sum() + snow.sum() + held.sum()) / cells + table
    return out, each, books - (left - began)


def stride(*given):
    """`_stride`, with one row of `parts` for every month if it has but one."""
    return _stride(*given[:10], np.atleast_2d(given[10]), *given[11:])


def walk(own, kind, move, cells, wide, slope, pr, pet, white, thaw, n, thick=0.0):
    """`stride` in `n` even steps a month with rain even through it, as the engine."""
    even = np.full(n, 1.0 / n)
    return stride(own, kind, move, cells, wide, slope, pr, pet, white, thaw, even[None], even[None], thick)


def sky(e):
    return eq.snow_share(TAS, e.snow), eq.thaw(TAS, np.zeros(12), e.melt)


def carry(length, slope, texture, cells, days):
    """Water held in each cell after `days`, as a matrix: the hill of mound_length.tilted."""
    k, sy = soil(texture)
    dx = length / cells
    a, v = k * DEEP / sy / dx**2, k * slope / sy / (2 * dx)
    assert v < a
    diag = np.full(cells, -2 * a)
    diag[0], diag[-1] = -3 * a + v, -a - v
    return np.ascontiguousarray(np.maximum(expm((np.diag(diag) + np.diag(np.full(cells - 1, a + v), 1) + np.diag(np.full(cells - 1, a - v), -1)) * days), 0))


def lumped(p, j, pr, steps=STEPS):
    e = engine(p, steps)
    return walk(rules(e, j), 0, np.zeros((1, 1)), 1, 0.0, 0.0, pr.ravel(), PET, *sky(e), steps)


def true(p, j, pr, texture="loam", cells=CELLS, steps=STEPS):
    e, length, s = engine(p, steps), 2 * float(p.to_channel[j]), float(p.slope[j, 0])
    bog = e._loose[j, 0] > 0
    move = np.zeros((1, 1)) if bog else carry(length, s, texture, cells, DAYS / steps)
    return walk(rules(e, j), 2 if bog else 1, move, cells, length / cells, s, pr.ravel(), PET, *sky(e), steps)


def side_by_side(work, over):
    """A few threads: `walk` lets go of Python's lock."""
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(work, over))


def same():
    """The engine itself, stepped through Engine.year on the same rain, against `walk` with one cell."""
    print("walk with one cell against Engine.year, all four ways, 4 slopes, 3 lengths, 30 years: most apart in monthly depth m, roots under water, yearly outflow mm, water held mm; engine's lost water mm")
    lengths, slopes = zip(*[(x, s) for x in LENGTHS for s in SLOPES], strict=True)
    for bog in (0.0, 2.0):
        for name in WAYS:
            p = given(make(lengths, slopes, bog), name)
            e, pr, worst = engine(p), rains(1140.0, 0), np.zeros(4)
            n = len(lengths)
            took = [walk(rules(e, j), 0, np.zeros((1, 1)), 1, 0.0, 0.0, pr.ravel(), PET, *sky(e), STEPS) for j in range(n)]
            for y in range(YEARS):
                was = e.books[..., 3].copy()
                got = e.year({k: np.broadcast_to(v, (1, n, 12)) for k, v in (("tas", TAS), ("pr", pr[y]), ("pet", PET))})
                part = slice(12 * y, 12 * y + 12)
                warm = 12 * y + np.flatnonzero(VALUE["grow_t"] <= TAS)
                worst = np.maximum(worst, [
                    max(np.abs(got["water_depth"][0, j, 0] - took[j][0][1, part]).max() for j in range(n)),
                    max(abs(got["wetness"][0, j, 0] - took[j][0][3, warm].mean()) for j in range(n)),
                    max(abs((e.books[0, j, 3] - was[0, j]) - took[j][0][4, part].sum()) for j in range(n)),
                    max(abs(t[2]) for t in took)])  # fmt: skip
            print(f"  {'bog' if bog else 'soil':4} {name:6}", " ".join(f"{v:.0e}" for v in worst), f"  {np.abs(e.residual()).max():.0e}")
            assert worst.max() < 1e-7


def clock():
    print("draining alone, loam: length, slope; rate of the last recession over the resolved one, for now, mound, slope, both; then 1 / mean stay of even rain over the resolved")
    for length in LENGTHS:
        for s in SLOPES:
            a, b = (tilted(length, s, "loam", n) for n in (1600, 3200))
            assert abs(b[0] / a[0] - 1) < 5e-3 and abs(b[1] / a[1] - 1) < 1e-4
            rate = [1 / Engine(given(make([length], [s]), w), *LEVELS, cover="grass")._seep[0, 0] for w in WAYS]
            print(f"  {length:4.0f} {s:5}  ", " ".join(f"{r / b[0]:6.3f}" for r in rate), "  ", " ".join(f"{r * b[1]:6.3f}" for r in rate))


def told(out, each):
    """Winter, summer and year's mean depth m; share of time and ground within 0.1 m; roots under water in warm months; litter that becomes old peat, m in 1,000 years; mm sideways and over the surface a year."""
    v, z = out[:, 12 * FIRST :].reshape(len(out), -1, 12), each[12 * FIRST :]
    years = z.reshape(-1, 12, z.shape[1]).mean(1)
    grown = peat.thicken(np.zeros(z.shape[1]), years, np.full(z.shape[1], TAS.mean()), 1000)
    warm = VALUE["grow_t"] <= TAS
    return np.array([v[0][:, [11, 0, 1]].mean(), v[0][:, 5:8].mean(), v[0].mean(), v[2].mean(), v[3][:, warm].mean(), grown.mean(), v[5].sum(1).mean(), v[6].sum(1).mean()])


NAMES = ("winter", "summer", "year", "near", "roots", "peat", "side", "over")


def table(bog, lengths, slopes, some, texture="loam"):
    print(f"{'bog 2 m' if bog else texture + ' ' + str(DEEP) + ' m'}, mean of {len(SEEDS)} histories of {YEARS - FIRST} years: rain mm, length m, slope; for each way what it adds to the resolved, last the resolved itself (r)")
    print("  depth to water m in winter, summer, year; share of time and ground within 0.1 m; warm months' roots under water; peat m in 1,000 years; mm a year sideways; over the surface")
    miss = {w: [] for w in WAYS}
    for rain in some:
        for x in lengths:
            for s in slopes:
                p = make([x], [s], bog, texture)
                r = np.array([told(*v[:2]) for v in side_by_side(lambda i, p=p, rain=rain: true(p, 0, rains(rain, i), texture), SEEDS)])
                for w in WAYS:
                    d = np.array([told(*lumped(given(p, w), 0, rains(rain, i))[:2]) for i in SEEDS]) - r
                    miss[w].append(d.mean(0))
                    print(f"  {rain:5.0f} {x:4.0f} {s:5} {w:6}", " ".join(f"{v:+8.3f}" for v in d.mean(0)), f"  apart by history {np.ptp(d[:, 2]):.3f}")
                print(f"  {rain:5.0f} {x:4.0f} {s:5} r     ", " ".join(f"{v:8.3f}" for v in r.mean(0)))
    print("  mean size of the miss:", *NAMES)
    for flat in (True, False):
        at = [i for i, s in enumerate(list(slopes) * (len(lengths) * len(some))) if (s == 0) == flat]
        if at:
            for w in WAYS:
                print(f"    {'flat' if flat else 'sloping':8} {w:6}", " ".join(f"{v:8.3f}" for v in np.abs(np.array(miss[w])[at]).mean(0)))


def water():
    table(0.0, LENGTHS, SLOPES, RAINS)


def bog():
    table(2.0, LENGTHS, SLOPES[1:], RAINS)


def pulse():
    print("one month wetter by 50 mm, year 12: of the extra mm, gone sideways in that month, in 3 and in 12 months; over the surface in that month and in 12. Resolved, now, mound, slope, both. 300 m, 1,140 mm, mean of the histories")
    for deep in (0.0, 2.0):
        for month, name in ((3, "April"), (7, "August"), (10, "November")):
            for s in SLOPES[1 if deep else 0 :]:
                p, rows = make([300.0], [s], deep), []
                for w in (None, *WAYS):

                    def twins(i, p=p, w=w, at=12 * 12 + month):
                        pr = rains(1140.0, i)
                        more = pr.copy()
                        more.ravel()[at] += 50
                        a, b = ((true(p, 0, v) if w is None else lumped(given(p, w), 0, v))[0] for v in (pr, more))
                        d = (b - a)[5:7, at : at + 12]
                        return [d[0, 0], d[0, :3].sum(), d[0].sum(), d[1, 0], d[1].sum()]

                    rows.append(np.mean(side_by_side(twins, SEEDS), 0))
                print(f"  {'bog' if deep else 'soil':4} {name:8} {s:5}  ", " | ".join(" ".join(f"{v:5.2f}" for v in r) for r in rows))


def steady():
    """Loose peat under steady even rain r, flow T(z) (s - dz/dx) = r (L - x) with T = T0 e^(-f z), so that T' + f s T = f r (L - x): solved whole, with the bank cut dry at the stream."""
    f, top, b = _LOOSE_FADE * math.log(10), 10**_LOOSE_FLOW, 2.0
    print("steady rain on 2 m of bog, no evaporation: mm a day, length m, slope; mean depth to water m by the whole equation, and downhill flow alone as in `bog`; what now, mound, slope, both add to the first. Water over the ground is put at nought")
    miss = {w: [] for w in WAYS}
    for r in (0.001, 0.002):
        for length in LENGTHS:
            x = (np.arange(400000) + 0.5) / 400000 * length
            for s in SLOPES:
                flow = f * r * (length * x - x * x / 2) if s == 0 else r / s * (length - x + 1 / (f * s)) - r / s * (length + 1 / (f * s)) * np.exp(-f * s * x)
                z = np.clip(np.log(top / flow) / f, 0, b).mean()
                down = np.clip(np.log(top * s / (r * x)) / f, 0, b).mean() if s else np.nan
                row = []
                for w, (less, more) in WAYS.items():
                    lo, hi = 0.0, b
                    for _ in range(60):
                        mid = (lo + hi) / 2
                        sheds = top * math.exp(-f * mid) * ((b - mid) * math.pi**2 / (length**2 * less) + more * s / length)
                        lo, hi = (mid, hi) if sheds > r else (lo, mid)
                    row.append(lo - z)
                    miss[w].append(lo - z)
                print(f"  {1000 * r:.0f} {length:4.0f} {s:5}  {z:.4f} {down:.4f}  ", " ".join(f"{v:+.4f}" for v in row))
    for i, s in enumerate(SLOPES):
        print(f"  mean size of the miss at slope {s}:", " ".join(f"{w} {np.abs(miss[w][i :: 4]).mean():.4f}" for w in WAYS))
    print(f"  on a long slope the slope term right for the mean depth is times e; twice lowers the water by ln 2 / f = {math.log(2) / f:.4f} m at any slope and rain, e by {1 / f:.4f}. The draw-down by the stream reaches 1 / (f s): {1 / f / 0.01:.1f} m at 0.01")


def test():
    """The least test that tells all four apart: 1 / mean stay of even rain within a fifth of the resolved hill's, flat and sloping. Each fault fails one of the two."""
    print("the test: 300 m of loam, flat and at 0.05; engine's rate over the resolved")
    for w in WAYS:
        got = [tilted(300.0, s, "loam", 1600)[1] / Engine(given(make([300.0], [s]), w), *LEVELS, cover="grass")._seep[0, 0] for s in (0.0, 0.05)]
        print(f"  {w:6}", " ".join(f"{v:.3f} {'passes' if abs(v - 1) < 0.2 else 'fails'}" for v in got))


def thin():
    """The first bog of the peat run is 0.3 m of loose peat. When a store is dry the engine's depth to water is that of the table under the place, here 5 m down and in the peat run too."""
    print("bog 0.3 m thick, 100 m: rain, slope; for resolved, now, mound, slope, both: year's mean depth m, no deeper than the floor and by the engine's count; peat m in 1,000 years by each. History 0")
    for rain in RAINS:
        for s in SLOPES[1:]:
            p, row = make([100.0], [s], 0.3), []
            for w in (None, *WAYS):
                out, each, _ = true(p, 0, rains(rain, 0)) if w is None else lumped(given(p, w), 0, rains(rain, 0))
                deep = out[1, 12 * FIRST :].reshape(-1, 12).mean(1)
                raw = peat.thicken(np.zeros(1), deep[:, None], np.full(1, TAS.mean()), 1000)[0]
                row.append(f"{out[0, 12 * FIRST :].mean():.3f} {deep.mean():.3f} {told(out, each)[5]:.3f} {raw:.3f}")
            print(f"  {rain:5.0f} {s:5}  ", " | ".join(row))


def grow(high=5.0):
    cases = [(r, s, x) for r in RAINS for s in SLOPES for x in (100.0, 300.0, 1000.0)]
    rain, tan, length = (np.array(v) for v in zip(*cases, strict=True))
    n = len(cases)
    k = {"tas": np.broadcast_to(TAS, (n, 12)), "pet": np.broadcast_to(PET, (n, 12)), "pr": rain[:, None] / 12 * np.ones(12)}
    got = {}
    for w in WAYS:
        p = given(replace(strips(length, "loam", 0.0, peat.SOIL_M, tight=np.ones((n, 1), bool), bog=np.zeros(n, bool)), slope=tan[:, None], height=np.full((n, 1), high)), w)
        runs = [peat.bogs(p, lambda age: k, every=100, years=10, seed=i) for i in (0, 1)]
        assert max(lost for _, lost in runs) < 1e-6
        got[w] = np.array([out[-1, 0] for out, _ in runs])
    print(f"peat after {peat.START} years through history.peat.bogs, m, mean of 2 seeds, ground {high} m over its lowest water table: rain, slope, length; now; change with mound, slope, both; the most the seeds differ in a change")
    for i, (r, s, x) in enumerate(cases):
        d = [got[w][:, i] - got["now"][:, i] for w in ("mound", "slope", "both")]
        print(f"  {r:5.0f} {s:5} {x:5.0f}  {got['now'][:, i].mean():.3f}  ", " ".join(f"{v.mean():+.3f}" for v in d), f"  {max(np.ptp(v) for v in d):.3f}")
    for s in SLOPES:
        print(f"  mean at slope {s}: now {got['now'][:, tan == s].mean():.3f}; " + ", ".join(f"{w} {(got[w] - got['now'])[:, tan == s].mean():+.3f}" for w in ("mound", "slope", "both")))


def grid():
    print("the resolved hill, 300 m, 1,140 mm, history 0: cells, steps a month; then the numbers of `water`, and water lost mm")
    for deep, s in ((0.0, 0.0), (0.0, 0.05), (0.0, 0.2), (2.0, 0.01), (2.0, 0.2)):
        for cells, steps in ((100, 20), (200, 20), (400, 20), (200, 80)):
            out, each, lost = true(make([300.0], [s], deep), 0, rains(1140.0, 0), "loam", cells, steps)
            print(f"  {'bog' if deep else 'soil':4} {s:5} {cells:4} {steps:3} ", " ".join(f"{v:8.4f}" for v in told(out, each)), f"  {abs(lost):.0e}")
            assert abs(lost) < 1e-7


if __name__ == "__main__":
    ways = {"same": same, "clock": clock, "water": water, "pulse": pulse, "bog": bog, "steady": steady, "test": test, "thin": thin, "peat": grow, "low": lambda: grow(1.0), "grid": grid}
    for word in sys.argv[1:] or ways:
        ways[word]()
