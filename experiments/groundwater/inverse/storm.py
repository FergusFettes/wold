"""Two storms on synthetic hills. Run with OPENBLAS_NUM_THREADS=1."""

import numpy as np
from family import FLOW_MM, HEAD_CM
from recharge import RAIN_1, RAIN_2, SHARES, first, heads, keep, respond, second, table
from section import Section, Tight, ground

KINDS = ("whole", "gap", "dipping with two gaps")
ARMS = ("flow", "10 m", "60 m")
STAGES = ("day 30", "fixed", "free", "updated")


def draw(rng, kind):
    """Return first readings, fresh readings and separate 75 m answers, in mm and cm."""
    width = rng.uniform(4, 20)
    centre = rng.uniform(10, 90)
    gaps = ((centre - width / 2, centre + width / 2),)
    if kind == "whole":
        gaps = ()
    elif kind == "dipping with two gaps":
        gaps = (
            (centre / 2 - 4, centre / 2 + 4),
            (50 + centre / 2 - 4, 50 + centre / 2 + 4),
        )
    layer = Tight(
        rng.uniform(1, 3),
        0.5,
        np.exp(rng.uniform(np.log(30), np.log(1000))),
        gaps,
        dip=0.01 if len(gaps) == 2 else 0.0,
    )
    section = Section(ground([layer], 200, 40))
    speed = np.exp(rng.uniform(np.log(12), np.log(170)))
    sy = rng.uniform(0.06, 0.24)
    f, f2 = rng.uniform(0.35, 0.95, 2)
    late, lag = rng.uniform(0.05, 0.3), rng.uniform(5, 15)
    q, h = respond(section, speed, 0, 1)
    slow_q, slow_h = respond(section, speed, 1, lag)
    flow = RAIN_1 * f * ((1 - late) * q + late * slow_q)
    unit = heads(section, (1 - late) * h + late * slow_h) / sy
    old = RAIN_1 * f * unit
    both = old[5:7] + RAIN_2 * f2 * unit[:2]
    return (
        flow[:4] + rng.uniform(-0.5, 0.5, 4) * FLOW_MM,
        old[:4, :2] + rng.uniform(-0.5, 0.5, (4, 2)) * HEAD_CM,
        both[0, :2] + rng.uniform(-0.5, 0.5, 2) * HEAD_CM,
        np.array([old[4, 2], both[1, 2], both[1, 2], both[1, 2]]),
    )


def changed(k, well=None, reading=None):
    """Exact day-35 extrema per candidate. g=f/Sy, w=f2/Sy.

    Eliminating 1/Sy leaves two rising or flat bounds each side of w.
    A fresh reading adds two falling lines. Intersect each with the
    opposite rising bounds to clip the feasible interval of g.
    """
    t = table()
    old = RAIN_1 * t.head[k.n, 6, 2]
    new = RAIN_2 * t.head[k.n, 1, 2]
    left, right = k.g
    floor, ceiling = SHARES[0] * k.u[0], SHARES[1] * k.u[1]
    low, high = SHARES[0] / k.f[1], SHARES[1] / k.f[0]
    if well is None:
        return (
            old * left + new * np.maximum(floor, low * left),
            old * right + new * np.minimum(ceiling, high * right),
        )

    a = RAIN_1 * t.head[k.n, 5, well]
    b = RAIN_2 * t.head[k.n, 0, well]
    lower, upper = reading - HEAD_CM, reading + HEAD_CM
    left = np.maximum.reduce([left, (lower - b * ceiling) / a, lower / (a + b * high)])
    right = np.minimum.reduce([right, (upper - b * floor) / a, upper / (a + b * low)])
    ok = left <= right
    # The minimum can also be where the falling lower bound meets
    # the rising envelope. Likewise for the maximum on the upper side.
    bottom = np.minimum((lower - b * floor) / a, lower / (a + b * low))
    top = np.maximum((upper - b * ceiling) / a, upper / (a + b * high))

    def least(g):
        return old * g + new * np.maximum.reduce([floor, low * g, (lower - a * g) / b])

    def most(g):
        return old * g + new * np.minimum.reduce(
            [ceiling, high * g, (upper - a * g) / b]
        )

    return (
        np.minimum(least(left), least(np.clip(bottom, left, right)))[ok],
        np.maximum(most(right), most(np.clip(top, left, right)))[ok],
    )


def bounds(pair):
    lo, hi = pair
    return (lo.min(), hi.max()) if len(lo) else (np.nan, np.nan)


def forecast(flow, wells, fresh):
    rows = []
    for well in (None, 0, 1):
        extras = {} if well is None else {("head10", "head60")[well]: wells[:, well]}
        k = keep(flow, **extras)
        free = changed(k)
        update = free if well is None else changed(k, well, fresh[well])
        rows.append(list(map(bounds, (first(k), second(k), free, update))))
    return np.array(rows)


def scores(ranges, truth):
    lo, hi = ranges.T
    return (
        np.nanmedian(hi - lo),
        np.sum((lo <= truth) & (truth <= hi)),
        np.isnan(lo).sum(),
        np.nanmedian(abs((lo + hi) / 2 - truth)),
    )


def batch(seed, count=40):
    rng = np.random.default_rng(seed)
    results, answers = [], []
    for kind in KINDS:
        for _ in range(count):
            flow, wells, fresh, truth = draw(rng, kind)
            results.append(forecast(flow, wells, fresh))
            answers.append(truth)
    return np.array(results), np.array(answers)


def report(label, ranges, answers):
    print(
        label,
        "median absolute error of constant zero (cm)",
        np.median(abs(answers), axis=0),
    )
    width = ranges[..., 1] - ranges[..., 0]
    error = abs(ranges.mean(axis=-1) - answers[:, None, :])
    for name, metric in (("width", width), ("absolute error", error)):
        print(
            name,
            "paired 60 updated minus 10 updated, 60 free",
            np.nanmedian(metric[:, 2, 3, None] - metric[:, [1, 2], [3, 2]], axis=0),
        )
    print("arm stage width_cm covered empty absolute_error_cm")
    for i, arm in enumerate(ARMS):
        for j, stage in enumerate(STAGES):
            if i == 0 and stage == "updated":
                continue
            print(
                arm,
                stage,
                "{:.2f} {} {} {:.2f}".format(*scores(ranges[:, i, j], answers[:, j])),
            )


if __name__ == "__main__":
    runs = []
    for seed in (951, 952, 953):
        runs.append(batch(seed))
        report(seed, *runs[-1])
    ranges, answers = (np.concatenate(parts) for parts in zip(*runs))
    report("all", ranges, answers)
    for kind, mask in zip(KINDS, np.eye(3, dtype=bool)):
        select = np.tile(np.repeat(mask, 40), 3)
        report(kind, ranges[select], answers[select])
