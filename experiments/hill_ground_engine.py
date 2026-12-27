"""What the leaks of hill_ground.py are in the engine's own terms: soil over a layer, run in the weather of hill squares (hill_ground.yaml, looked at after).

uv run python experiments/hill_ground_engine.py STORE SOILS     building squares; a minute or two"""

import sys

import numpy as np
from hill_ground import HILL_M, WINTER, fit, read
from scipy.stats import norm

from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.history.guard import BRITAIN
from wold.store import fetch

SQUARES, SOIL_M, WAY_M, NEAR_M, YEARS = 400, 0.6, 140.0, 0.4, 6  # soil over the layer as in hill_leak.py (its way is 275 m); way to a burn as in hill_held.py; gleyed within 0.4 m, as in pits_gley.py
LEAKS = np.geomspace(0.05, 30, 24)


def main(store: str, path: str) -> None:
    s = read(store, path, "build", where=True)
    pick = np.flatnonzero(s["high"] >= HILL_M)
    pick = np.sort(np.random.default_rng(0).permutation(pick)[:SQUARES])
    s = {k: v[pick] for k, v in s.items()}
    f, at = fetch(BRITAIN, "open", store).fields, (s["row"], s["col"])
    n, m = len(pick), len(LEAKS)
    long = lambda v: np.repeat(np.asarray(v, float), m, 0)  # noqa: E731
    one, year = np.ones((n * m, 1)), {k: long(f[k][at])[None] for k in ("tas", "pr", "pet")}
    for texture in ("sandy_loam", "clay_loam"):
        p = Places([str(i) for i in range(n * m)], ["steep"], one, SOIL_M * one, 20 * one, 0 * one, np.full((n * m, 1), texture), slope=long(np.tan(np.radians(s["slope"])))[:, None], to_channel=np.full(n * m, WAY_M), perch=SOIL_M * one,
                   perch_leak=np.tile(LEAKS, n)[:, None])
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 20})
        for _ in range(YEARS):
            got = e.year(year)
        assert np.abs(e.residual()).max() < 1e-6
        wet = (got["water_depth"][0, :, 0][:, WINTER].mean(-1) <= NEAR_M).reshape(n, m)
        top = np.maximum(m - 1 - np.argmax(wet[:, ::-1], 1), 0)  # the largest leak tried that still leaves the soil wet in winter
        most = np.where(wet.any(1), np.sqrt(LEAKS[top] * LEAKS[np.minimum(top + 1, m - 1)]), LEAKS[0] / 2)  # the crossing, midway in the log to the next leak tried; the printed run took the largest wet one, so read low
        tan = np.tan(np.radians(s["slope"]))
        for k in ("year", "winter"):
            print(f"{texture}: the largest leak that still holds water within {NEAR_M} m in winter is {np.median(most / s[k]):.2f} of the {k}'s spare rain, tenths {np.percentile(most / s[k], 10):.2f} to {np.percentile(most / s[k], 90):.2f}; log against log {np.corrcoef(np.log(most), np.log(s[k]))[0, 1]:.2f}")
        x = np.stack([np.ones(n), np.log(s["winter"]), tan], 1)
        b = np.linalg.lstsq(x, np.log(most), rcond=None)[0]
        print(f"  the engine lets a slope go exp({-b[2]:.1f} x tangent) as much")
        for name, z in (("engine", np.stack([np.ones(n), np.log(most)], 1)), ("engine and slope", np.stack([np.ones(n), np.log(most), tan], 1)), ("rain and slope", x)):
            c = fit(z, s["held"], 0)
            print(f"  {name}: squared miss {((norm.cdf(z @ c) - s['held']) ** 2).mean() / s['held'].var():.2f} of one share's; half held at a leak of {np.exp(-c[0] / c[1]):.2f} mm a day, spread, log {1 / c[1]:.2f}" + (f", and a slope exp({-c[2] / c[1]:.1f} x tangent) more" if len(c) > 2 else ""))


if __name__ == "__main__":
    main(*sys.argv[1:3])
