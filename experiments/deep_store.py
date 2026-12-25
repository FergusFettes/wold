"""Chalk's store worked out from the summer of 1976, and Black Wood's beech in 1989 beside it (deep_store.yaml).

uv run python experiments/deep_store.py     WOLD_RAW_PATH set; seconds"""

import numpy as np

from wold.sources import Raw
from wold.sources.records import haduk_years

BRIDGETS, BLACK_WOOD = (451_500, 134_000), (453_500, 142_000)  # Hampshire, to a km or two
F = 187.0  # mm given in full
LENGTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)


def daily(month_mm):
    return np.repeat(np.asarray(month_mm) / LENGTH, LENGTH.astype(int))


def summer(rain, want, gone, free, store):
    """mm gone from the store and mm used, day by day."""
    out, used = [], []
    for p, e in zip(rain, want, strict=True):
        got = e * min(1.0, max(store - gone, 0.0) / max(store - free, 1e-9))
        gone = max(gone + got - p, 0.0)
        out.append(gone)
        used.append(got)
    return np.array(out), np.array(used)


def main():
    raw, usual = Raw.default(download=False), {}
    x, y = np.array([BRIDGETS, BLACK_WOOD], float).T
    at, v = haduk_years(raw, x, y, np.full((2, 12), 8.0), 1971, 2010)
    # shares of the mean of 1971 to 2010, laid on sizes that the papers give
    usual["pet"], usual["pr"] = np.array([10, 16, 34, 55, 82, 92, 97, 82, 50, 26, 12, 8.0]), np.array([80, 58, 62, 52, 52, 52, 48, 54, 62, 88, 86, 88.0])
    year = {k: {n: daily(usual[k] * v[k][n - 1971, at[i]]) for n, i in ((1976, 0), (1989, 1))} for k in ("pr", "pet")}
    day = lambda m, d: int(LENGTH[: m - 1].sum()) + d - 1  # noqa: E731
    span = slice(day(5, 10), day(9, 26) + 1)
    want = year["pet"][1976][span]
    want = want * 423 / want.sum()
    rain = year["pr"][1976][span]
    print(f"1976, 10 May to 26 September, by the grid: rain {rain.sum():.0f} mm, {rain[: day(9, 1) - span.start].sum():.0f} of it before September")
    august = slice(day(8, 1) - span.start, day(8, 31) + 1 - span.start)
    for free in (175.0, F, 200.0):
        for store in range(310, 460, 10):
            gone, used = summer(rain, want, 153.0, free, store)
            a, b, c = used.sum() / want.sum(), used[august].sum() / want[august].sum(), gone.max()
            fits = 0.72 <= a <= 0.74 and 0.4 <= b <= 0.5 and 295 <= c <= 315
            if free == F or fits:
                print(f"  free {free:.0f}, store {store}: used {a:.2f} of what the air asked, August {b:.2f}, most gone {c:.0f}, end {gone[-1]:.0f}", "<- within all three" if fits else "")
    gone, used = summer(rain, want, 153.0, F, 370)
    at = [day(5, 10), day(6, 1), day(7, 1), day(8, 1), day(9, 1), day(9, 27)]
    ours = [used[a - span.start : b - span.start].sum() / want[a - span.start : b - span.start].sum() for a, b in zip(at, at[1:], strict=False)]
    dry = slice(0, day(9, 1) - span.start)
    print("  store 370 by month, May to September:", np.round(ours, 2).tolist(), "measured", [0.86, 0.54, 0.78, 0.42, 2.1], f"; to the end of August {used[dry].sum() / want[dry].sum():.2f}, measured 0.62; gone then {gone[dry][-1]:.0f}, measured about 297")
    p, e = year["pr"][1989], year["pet"][1989]
    print(f"1989, Black Wood: June to September rain {p[day(6, 1) : day(9, 30) + 1].sum():.0f} mm (130 measured), air's demand from April {e[day(4, 1) : day(9, 30) + 1].sum():.0f}")
    q = p[day(4, 1) : day(9, 30) + 1].copy()
    q[day(6, 1) - day(4, 1) :] *= 130 / q[day(6, 1) - day(4, 1) :].sum()
    for caught, what in ((0.0, "grass's rain"), (0.3, "0.3 of the rain caught, as weald has it, and spared from the demand")):
        w = np.maximum(e[day(4, 1) : day(9, 30) + 1] - caught * q, 0)
        print("  ", what, {s: round(float(summer((1 - caught) * q, w, 0.0, F, s)[0].max())) for s in (300, 330, 360, 400)}, "mm gone; 290 measured")


if __name__ == "__main__":
    main()
