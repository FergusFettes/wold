"""Synthetic paired drought histories. Run with 'small' for the smoke test."""

import math
import sys
from itertools import product

import numba as nb
import numpy as np
from empty_bog import HILLS, ground
from mound_length import strips
from mound_slope import BETA, DAYS, EMPTY, PET, TAS, engine, rains, rules

from wold.engine import Engine
from wold.engine import water as eq
from wold.engine.core import _depth, _full, _shed, _taken_back
from wold.engine.params import VALUE
from wold.history import peat

N = 30  # equal bins in an Engine month
GROW = TAS >= VALUE["grow_t"]
CUTS = (1 - 1e-9, 0.37, 0.5, 0.6, 0.7)
TIP = 0.25


@nb.njit
def supply(mode, wick, held, need, days, own):
    """Direct draw only from above tips. Capillary flow may cross them."""
    _, _, depth, k, hb, lam, _, base, sy, _, loose = own[:11]
    z = _depth(held, base, sy, loose)
    if mode == 0:
        return min(need, held)
    if mode == 1:
        direct = max(held - 1000 * sy * (base - TIP), 0.0)
        if wick:
            direct += days * eq.rise_max(max(z - TIP, 1e-8), k, hb, lam)
    elif wick:
        direct = eq.climb(z, depth, k, hb, lam, BETA, 0.0, need, 0.0, 0.0, days)
    else:
        foot = BETA ** (100 * depth)
        direct = need * max(BETA ** (100 * z) - foot, 0.0) / (1 - foot)
    return min(direct, held, need)


@nb.njit
def year(own, start, rain, pet, steps, mode, wick):
    """Free loam (-1) or 30 cm peat with isolated perched water. Return separate ledgers."""
    cap, _, depth, _, _, _, _, base, sy, seep, loose, fall = own[:12]
    w, h = start
    dt = 1 / steps
    days = DAYS * dt
    # monthly uptake, demand, discharge, mean water depth and both store residuals
    month = np.zeros((12, 9))
    daily = np.zeros((12, N))
    for m in range(12):
        w0, h0 = w, h
        spill = back = draw = 0.0
        for i in range(steps):
            j = i * N // steps
            p = rain[m].sum() * dt if steps < N else rain[m, j] * N * dt
            d = pet[m] * dt
            if mode < 0:
                w, _, _, _, e, _, _, drain = eq.simple(
                    w, 0.0, p, d, 0.0, 0.0, 0.0, 1.0, cap, 0.0, dt
                )
                month[m, 2] += drain
            else:
                if i % max(1, steps // N) == 0 and w < cap * (1 - eq.EASY):
                    month[m, 6] += 1
                    month[m, 7] += h > EMPTY
                    month[m, 8] += h > 1000 * sy * (base - TIP)
                month[m, 3] += _depth(h, base, sy, loose) * dt
                w, _, _, _, e, _, _, drain, _, _ = eq.detailed(
                    w, 0.0, 0.0, p, d, 0.0, 0.0, 0.0, 1.0, cap, cap, 1.0, 0.0, dt
                )
                rise = (
                    supply(mode, wick, h, max(d - e, 0.0), days, own)
                    if h > EMPTY
                    else 0.0
                )
                draw += rise
                x = h + drain - rise
                up = _taken_back(
                    cap, max(depth - _depth(x, base, sy, loose), 0.0) / depth, w, x
                )
                w += up
                back += up
                x -= up
                over = max(x - _full(base, sy, loose), 0.0)
                x = (x - over) * math.exp(-days / seep)
                h = x - _shed(x, days, base, sy, loose, fall)
                month[m, 2] += over + x * math.expm1(days / seep) + x - h
                e += rise
            spill += drain
            month[m, 0] += e
            month[m, 1] += d
            daily[m, j] += e
        month[m, 4] = w0 + rain[m].sum() + back - w - spill - month[m, 0] + draw
        if mode >= 0:
            month[m, 5] = h0 + spill - h - back - draw - month[m, 2]
        if steps < N:
            daily[m, :] = month[m, 0] / N
        daily[m, :] *= N / pet[m]
    assert np.max(np.abs(month[:, 4:6])) < 1e-7
    return (w, h), month, daily


def showers(seed, cluster):
    rng = np.random.default_rng(seed)
    start = rng.integers(0, N, (12, 1))
    days = (start + np.arange(6) * (1 if cluster else 5)) % N
    return np.eye(N)[days].sum(1) / 6


def check():
    for steps in (1, 4):
        e = Engine(
            strips([100], deep=0.3),
            ["simple"],
            ["off"],
            ["off"],
            cover="grass",
            steps={"simple": steps},
        )
        own = rules(e, 0)
        rain = rains(650, 0, 1)[0]
        _, month, _ = year(
            own, (own[0], 0.0), rain[:, None] * showers(0, False), PET, steps, -1, False
        )
        climate = {
            k: v[None, None, :]
            for k, v in (("tas", np.maximum(TAS, 5.0)), ("pr", rain), ("pet", PET))
        }
        got = e.year(climate)["index"].item()
        print("Engine", steps, got)
        assert abs(got - month[GROW, 0].sum() / PET[GROW].sum()) < 1e-9


def score(month, daily):
    ratio = daily[GROW].ravel()
    out = [
        month[GROW, 0].sum() / PET[GROW].sum(),
        month[:, 2].sum(),
        np.abs(month[:, 4:6]).max(),
    ]
    for cut in CUTS:
        hits = np.flatnonzero(ratio < cut)
        out.extend([hits[0] + 1 if hits.size else 0, hits.size])
    return out


def batch(small):
    soils = [
        (
            d,
            rules(
                Engine(
                    strips([100], deep=d), ["simple"], ["off"], ["off"], cover="grass"
                ),
                0,
            ),
        )
        for d in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)
    ]
    bogs = [
        (i, rules(engine(ground(hill, 0.3, 5.0)), 0)) for i, hill in enumerate(HILLS)
    ]
    rows = []
    for seed, annual, wet in product(
        range(1 if small else 32),
        (500, 650, 800, 1000, 1300, 1800, 2400),
        (False, True),
    ):
        pr = rains(annual, seed, 4)
        history = pr[:3] * (1.6 if wet else 0.4)
        for bog, places in enumerate((soils, bogs)):
            for site, own in places:
                start = (own[0], 0.0)
                for i, total in enumerate(history):
                    rain = total[:, None] * showers(seed + 100 * (i + 1), True)
                    start, _, _ = year(own, start, rain, PET, N, bog - 1, False)
                w, h = start
                dry = w < own[0] * (1 - eq.EASY)
                for cluster in (False, True):
                    rain = pr[-1, :, None] * showers(seed, cluster)
                    assert np.allclose(rain.sum(1), pr[-1])
                    for mode, wick in (
                        product(range(3), (False, True)) if bog else [(-1, False)]
                    ):
                        for steps in (1, 4, N, 16 * N, 32 * N):
                            _, month, daily = year(
                                own, start, rain, PET, steps, mode, wick
                            )
                            growth = 0.0
                            if bog:
                                growth = 1000 * (
                                    peat.thicken(
                                        np.array([0.3]),
                                        np.array([[month[:, 3].mean()]]),
                                        np.array([TAS.mean()]),
                                        1,
                                    )[0]
                                    - 0.3
                                )
                            rows.append(
                                [
                                    seed,
                                    annual,
                                    wet,
                                    site,
                                    cluster,
                                    mode,
                                    wick,
                                    steps,
                                    dry,
                                    h,
                                    w,
                                    growth,
                                    *score(month, daily),
                                    *month[:, 0],
                                    *month[:, 2],
                                    *month[GROW, 6:].sum(0),
                                ]
                            )
    a = np.asarray(rows)
    assert np.isfinite(a).all()
    print(
        a.shape,
        "max error",
        a[:, 14].max(),
        "daily minus four",
        np.ptp(a[2::5, 12] - a[1::5, 12]),
    )
    np.save("stress.npy", a)


def single():
    own = rules(
        Engine(strips([100], deep=0.1), ["simple"], ["off"], ["off"], cover="grass"), 0
    )
    matches = []
    for total in range(1, 61):
        for offset in range(N):
            pairs = []
            for step in (5, 1):
                rain = np.zeros((12, N))
                rain[0, (offset + step * np.arange(6)) % N] = total / 6
                _, m, u = year(
                    own, (own[0], 0.0), rain, np.full(12, PET[6]), 960, -1, False
                )
                hits = np.flatnonzero(u[0] < 0.7)
                pairs.append(
                    (m[0, 0], m[0, 2], hits[0] + 1 if hits.size else 0, hits.size)
                )
            x, y = pairs
            if abs(x[0] - y[0]) < 0.01 and abs(x[3] - y[3]) >= 5:
                matches.append((total, offset, pairs))
    print("single", len(matches), matches[:1])


def compare(a, b):
    """Rows paired in generation order. Positive lead means a crosses first."""
    delta = a[:, 12] - b[:, 12]
    for col in (12, 11, 24):
        means = (a[:, col] - b[:, col]).reshape(32, -1).mean(1)
        print(
            "column, paired mean, range by seed",
            col,
            means.mean(),
            means.min(),
            means.max(),
        )
    changes = np.abs(delta) > 0.03
    print(
        "pairs, mean index change, >.03, range of counts by seed",
        len(a),
        delta.mean(),
        changes.sum(),
        np.percentile(changes.reshape(32, -1).sum(1), [0, 100]),
    )
    print(
        "monthly MAE uptake, discharge, annual peat MAE",
        *(np.abs(a[:, s] - b[:, s]).mean() for s in [slice(25, 37), slice(37, 49), 11]),
    )
    for i, cut in enumerate(CUTS):
        j = 15 + 2 * i
        print("seasonal flips", cut, np.sum((a[:, 12] < cut) != (b[:, 12] < cut)))
        both = (a[:, j] > 0) & (b[:, j] > 0)
        lead = b[both, j] - a[both, j]
        print(
            round(cut, 2),
            "a only,b only,both,earlier,tied,later,median lead,median positive lead,mean days change",
            ((a[:, j] > 0) & (b[:, j] == 0)).sum(),
            ((b[:, j] > 0) & (a[:, j] == 0)).sum(),
            len(lead),
            (lead > 0).sum(),
            (lead == 0).sum(),
            (lead < 0).sum(),
            np.median(lead) if len(lead) else None,
            np.median(lead[lead > 0]) if (lead > 0).any() else None,
            (a[:, j + 1] - b[:, j + 1]).mean(),
        )


def report(path):
    """Rows in batch order, columns numbered from zero.

    0..7 seed, rain, wet history, depth or hill, cluster, access, rise, steps.
    8..11 dry start, held and soil mm, annual peat increment mm.
    12..14 seasonal ratio, annual discharge, worst monthly residual.
    15..24 first and count for each cut (zero first means no crossing).
    25..48 twelve monthly uptakes then twelve discharges.
    49..51 dry bins, of those with perched water, of those above tips.
    """
    a = np.load(path)
    print(a.shape, a[:, 14].max())
    for bog in (False, True):
        m, q, d, f, r = (
            a[a[:, 5] == (0 if bog else -1)]
            .reshape(-1, 5, a.shape[1])
            .transpose(1, 0, 2)
        )
        if bog:
            m, q, d, f, r = [x[x[:, 6] == 0] for x in (m, q, d, f, r)]
        assert np.all(d[:, :7] == q[:, :7])
        for name, x, y in [
            ("daily-four", d, q),
            ("daily-one", d, m),
            ("daily-fine", d, r),
            ("four-fine", q, r),
            ("half", f, r),
            ("rain", r[1::2], r[::2]),
        ]:
            print(bog, name)
            compare(x, y)
        if not bog:
            for cluster in (0, 1):
                x = d[:, 4] == cluster
                print(
                    "grid",
                    cluster,
                    np.mean(
                        (np.abs(d[x, 12] - q[x, 12]) > 0.03).reshape(32, 7, 2, 7),
                        axis=(0, 2),
                    ),
                )
            x, y = r[::2], r[1::2]
            for j in (15, 17, 23):
                match = (np.abs(x[:, 12] - y[:, 12]) < 0.001) & (
                    np.abs(x[:, j + 1] - y[:, j + 1]) >= 7
                )
                print("match", j, match.sum())
                if match.any():
                    i = np.flatnonzero(match)[0]
                    print(x[i, :25], y[i, :25])
        else:
            for wet in (0, 1):
                t = r[(r[:, 2] == wet) & (r[:, 4] == 0)]
                print(
                    "starts",
                    wet,
                    len(t),
                    t[:, 8].sum(),
                    ((t[:, 8] > 0) & (t[:, 9] > EMPTY)).sum(),
                    ((t[:, 8] > 0) & (t[:, 9] > 8.5)).sum(),
                )
            print("dry days", r[:, 49:].sum(0))
            for mode, wick in product(range(3), range(2)):
                t = a[(a[:, 5] == mode) & (a[:, 6] == wick) & (a[:, 7] == 960)]
                print(
                    mode,
                    wick,
                    "root vs full",
                    np.max(np.abs(t[:, 12] - r[:, 12])),
                    np.sum(t[:, 24] != r[:, 24]),
                    np.max(np.abs(t[:, 11] - r[:, 11])),
                )
                if mode:
                    compare(t, r)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "small":
        report(sys.argv[1])
        single()
    else:
        check()
        batch("small" in sys.argv)
