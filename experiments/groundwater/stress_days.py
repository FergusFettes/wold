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


if __name__ == "__main__":
    check()
    batch("small" in sys.argv)
