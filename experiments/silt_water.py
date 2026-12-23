"""Water held in floodplain silt at the three build sites of river_soil_water.yaml (floodplain_level.yaml, cause 2).

uv run python experiments/silt_water.py STORE"""

import math
import sys
from dataclasses import replace

import numpy as np

from wold.engine import Engine, Record, Weather
from wold.engine.params import TEXTURES
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate
from wold.store import fetch

# box (km), height, longitude and latitude, years; Boxford is one square, the others every floodplain square near at that height
SITES = {"Boxford": ((442, 171, 443, 172), None, (-1.384, 51.445), (2011, 2014), (0.18, 0.11)),
         "Robberby": ((350, 525, 366, 550), 130, (-2.67, 54.73), (2021, 2024), (0.3, 0.15)),
         "Tarland": ((340, 798, 354, 810), 158, (-2.86, 57.13), (2021, 2024), (0.9, 0.7)),
         "Invercauld": ((310, 786, 324, 796), 318, (-3.35, 57.0), (2021, 2024), (np.nan, np.nan)),
         "Carlisle": ((336, 552, 350, 562), 17, (-2.90, 54.92), (2021, 2024), (np.nan, np.nan))}


def held(p, far=None):
    """The places with a floor under the floodplain's soil."""
    h = p.habitats.index("floodplain")
    base, sy, days = np.zeros(p.area.shape), np.ones(p.area.shape), np.ones(p.area.shape)
    half = 1000 * p.area[:, h] / 2 if far is None else np.full(len(p.area), float(far))
    base[:, h] = np.where(p.area[:, h] > 0, p.soil_depth[:, h], 0)
    for j, t in enumerate(p.texture[:, h]):
        k, y = TEXTURES[t][2], TEXTURES[t][3]
        sy[j, h] = y
        days[j, h] = 4 * y * half[j] ** 2 / (math.pi**2 * k / 1000 * max(p.soil_depth[j, h], 1e-6))
    return replace(p, base=base, held_yield=sy, seep_days=np.maximum(days, 1e-3)), days[:, h]


def main(store: str) -> None:
    missed = {}
    for name, ((x0, y0, x1, y1), high, at, (first, last), seen) in SITES.items():
        f = fetch([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000], "open", store).fields
        r, c = np.nonzero((high is None) | ((np.abs(f["elevation"] - (high or 0)) <= 15) & (np.nan_to_num(f["site_fraction[class]"][..., 2]) > 0.05)))
        p, g = read([store] * len(r), [(f"{i}_{j}", (x0 + j) * 1000 + 500, (y1 - i) * 1000 - 500) for i, j in zip(r, c, strict=True)])
        w = terraclimate(Raw.default(), *at)
        on = (w["years"] >= first) & (w["years"] <= last)
        rec = Record.of([{k: v[on] for k, v in w.items() if isinstance(v, np.ndarray) and len(v) == len(on)}])
        h = p.habitats.index("floodplain")
        print(f"{name}, {len(r)} squares. measured summer {seen[0]:.2f}, winter {seen[1]:.2f}")
        for title, q in (("today", (p, None)), ("held", held(p)), ("held, 50 m", held(p, 50)), ("held, 300 m", held(p, 300))):
            e = Engine(q[0], ["detailed"], ["simple"], ["off"], cover="grass", bog=False)
            weather = Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(len(rec.years))[None], np.zeros(1, int), ["simple"])
            years = [e.year(weather.year(y), keep=True) for y in range(len(rec.years))][-2 if name != "Boxford" else -3:]
            d = np.stack([y["months"]["deep"][0, :, h] for y in years])
            s, t = (np.median(d[..., m].mean((0, 2))) for m in ([4, 5, 6, 7, 8], [11, 0, 1]))
            missed.setdefault(title, []).extend([abs(s - seen[0]), abs(t - seen[1])])
            print(f"  {title:12s} summer {s:5.2f} winter {t:5.2f}" + ("" if q[1] is None else f"   days to drain, middle {np.median(q[1]):.0f}"))
    print({k: round(float(np.nanmean(v)), 2) for k, v in missed.items()})


if __name__ == "__main__":
    main(sys.argv[1])
