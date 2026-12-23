"""wold's depth to water on floodplains near two build sites of river_soil_water.yaml, 2023 and 2024.

uv run python experiments/riparian_wold.py STORE"""

import sys

import numpy as np

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate
from wold.store import fetch

# No coordinates are published: a box round each river (km, National Grid), the site's height give or take 15 m, and its longitude and latitude
SITES = {"Tarland": ((340, 798, 354, 810), 158, (-2.86, 57.13)), "Robberby": ((350, 525, 366, 550), 130, (-2.67, 54.73))}


def main(store: str) -> None:
    for name, ((x0, y0, x1, y1), high, at) in SITES.items():
        f = fetch([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000], "open", store).fields
        r, c = np.nonzero((np.abs(f["elevation"] - high) <= 15) & (np.nan_to_num(f["site_fraction[class]"][..., 2]) > 0.05))
        cells = [(f"{i}_{j}", (x0 + j) * 1000 + 500, (y1 - i) * 1000 - 500) for i, j in zip(r, c, strict=True)]
        p, g = read([store] * len(cells), cells)
        w = terraclimate(Raw.default(), *at)
        on = (w["years"] >= 2021) & (w["years"] <= 2024)
        rec = Record.of([{k: v[on] for k, v in w.items() if isinstance(v, np.ndarray) and len(v) == len(on)}])
        h = p.habitats.index("floodplain")
        print(name, len(cells), "squares; floodplain over its stream, m", np.round(np.percentile(p.height[:, h], [25, 50, 75]), 2), "years", rec.years)
        for title, kw in (("default", {}), ("table by rock", {"rock_table": True})):
            e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", bog=False, **kw)
            weather = Weather(
                g["tas"],
                g["pr"],
                g["pet"],
                rec,
                np.arange(len(rec.years))[None],
                np.zeros(1, int),
                ["simple"],
            )
            t = np.stack([e.year(weather.year(y), keep=True)["months"]["table"][0] for y in range(len(rec.years))])[-2:] / 1000 / e._yield[None, :, None]
            d = p.height[:, h][None, :, None] - t
            for season, m in (("summer", [4, 5, 6, 7, 8]), ("winter", [11, 0, 1])):
                print(f"  {title:14s}{season}", np.round(np.percentile(d[..., m].mean((0, 2)), [10, 25, 50, 75, 90]), 2))


if __name__ == "__main__":
    main(sys.argv[1])
