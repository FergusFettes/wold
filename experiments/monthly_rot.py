"""Building #93. Run with uv run python experiments/monthly_rot.py."""

from time import perf_counter

import numpy as np

from wold.history import peat


def reference(column, gain, dry, daily):
    """One year, exact update each day with steady litter input and a fixed floor."""
    depth = column.copy()
    for exposed, t in zip(np.repeat(dry, 30, axis=-1).T, daily.T, strict=True):
        k = np.where(exposed, peat.OXIC, peat.ROT) * peat.warmth(t)
        depth += (gain - k * depth) * -np.expm1(-k / 360) / k
    return depth


def compare(seed, bound, cycle, season):
    rng = np.random.default_rng(seed)
    n = 1024
    column = rng.uniform(.10, .30, n)
    tas = rng.uniform(7, 11, n)
    amplitude = rng.uniform(4, 8, n)
    if cycle == "soil":
        amplitude *= .5
    if cycle == "flat":
        amplitude *= 0
    phase = (np.arange(360) + .5) / 30 - (7.5 if cycle == "soil" else 6.5)
    daily = tas[:, None] + amplitude[:, None] * np.cos(phase * np.pi / 6)
    months = daily.reshape(n, 12, 30).mean(-1)
    dry = np.abs(np.arange(12) - 6) <= rng.integers(0, 3, (n, 1))
    if season == "winter":
        dry = np.roll(dry, 6, axis=-1)
    if season == "wet":
        dry[:] = False
    depths = np.where(dry, rng.uniform(.31, .45, (n, 1)), rng.uniform(.0, .05, (n, 1)))[None]
    water, exposure = peat._exposure(column, depths, monthly=True, bound_peat=bound)
    gain = peat.thicken(column, water, tas, 1, rot=0., exposed=0.) - column
    fraction = exposure.mean(-1)

    def current():
        path, air = peat._exposure(column, depths) if bound else (depths.mean(-1), None)
        return peat.thicken(column, path, tas, 1, exposed=air)

    def weighted():
        path, air = peat._exposure(column, depths, monthly=True, bound_peat=bound)
        return peat.thicken(column, path, tas, 1, exposed=air, rot_months=months)

    calls = [
        current,
        lambda: peat.thicken(column, water, tas, 1, exposed=fraction),
        lambda: peat.thicken(column, water, tas, 1, exposed=np.broadcast_to(fraction[:, None], months.shape), rot_months=months),
        weighted,
        lambda: reference(column, gain, dry, daily),
    ]
    values, times = [], []
    for call in calls:
        start = perf_counter()
        values.append(1000 * (call() - column))
        times.append(1000 * (perf_counter() - start))
    g = np.array(values)
    if cycle == "flat" or season == "wet":
        np.testing.assert_allclose(g[2], g[3], atol=1e-10)
    near = abs(g[-1]) <= .03
    error = abs(g[:-1] - g[-1])
    flips = (g[:-1] > 0) != (g[-1] > 0)
    print(seed, bound, cycle, season, "growth", g.mean(1).round(4), "MAE", error.mean(1).round(4),
          "max", error.max(1).round(4), "flips", flips.sum(1), "near", near.sum(), flips[:, near].sum(1))
    return times


def coupled():
    """Small integration check with the same random rain in all eight arms."""
    t, rain, slope = (x.ravel() for x in np.meshgrid([8., 11.], [700., 1200., 1800.], [.02, .1]))
    n = len(t)
    one = np.ones((n, 1))
    p = peat.Places([str(i) for i in range(n)], ["lower_slope"], one, .5 * one, 20 * one, 0 * one,
                    np.full((n, 1), "sandy_loam"), slope=slope[:, None], to_channel=np.full(n, 280.))
    wave = -np.cos(np.arange(12) * np.pi / 6)
    climate = dict(tas=t[:, None] + 5 * wave, pr=rain[:, None] * np.ones(12) / 12,
                   pet=np.tile(510 * (1 + wave) / 12, (n, 1)))
    for bound in (False, True):
        for limit in (np.inf, peat.BLANKET_WARMEST):
            for seed in range(3):
                ends = []
                for monthly in (False, True):
                    history, loss = peat.bogs(p, lambda age: climate, years=2, given=.3, seed=seed,
                                              monthly_rot=monthly, bound_peat=bound, warmest=limit)
                    assert loss < 1e-7 and np.isfinite(history).all()
                    ends.append(history[-1, 0])
                print("coupled", bound, limit, seed, "mean depth change m", round((ends[1] - ends[0]).mean(), 5),
                      "bog counts", (np.array(ends) >= peat.BOG_M).sum(1))


if __name__ == "__main__":
    for bound in (False, True):
        times = [compare(seed, bound, cycle, season) for seed in range(3) for cycle, season in
                 (("air", "summer"), ("air", "winter"), ("soil", "summer"), ("soil", "winter"), ("flat", "summer"), ("air", "wet"))]
        print("median ms", bound, np.median(times, axis=0).round(3))
    coupled()
