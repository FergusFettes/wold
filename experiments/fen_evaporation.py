"""Wicken Fen's water by the fen rule, on evaporation from warmth and from sun, damp, wind and warmth (fen_evaporation.yaml).

uv run python experiments/fen_evaporation.py STORE     WOLD_RAW_PATH set"""

import sys

import numpy as np
from pyproj import Transformer
from wicken import CELL, SETTLE

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.climate import sunny
from wold.sources.records import haduk_rain, terraclimate


def main(store: str) -> None:
    raw = Raw.default(download=False)
    p, g = read([store], [("fen", *CELL)])
    s = terraclimate(raw, *Transformer.from_crs(27700, 4326, always_xy=True).transform(*CELL))
    rain = haduk_rain(raw, *CELL)
    both = np.intersect1d(s["years"], rain["years"])
    s = {k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]}
    rec = Record.of([s])
    x, y = (v // 1000 * 1000 for v in CELL)
    new = sunny(raw, Grid("EPSG:27700", 1000.0, x, y, x + 1000, y + 1000), np.array([[float(g["elevation"][0])]]))[0]
    n, h, years = len(rec.years), p.habitats.index("floodplain"), np.asarray(rec.years)
    at = int(np.flatnonzero(years == 2010)[0])
    for cover in (0.0, 0.5):
        for title, pet in {"warmth": g["pet"], "sun": new}.items():
            w = Weather(g["tas"], g["pr"], pet, rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
            e, out = Engine(p, ["simple"], ["limited"], ["grass"], fen=True, held_floodplain=True), []
            for q in range(-SETTLE, n):
                e.accept(np.full(e.seen.shape, cover))
                out.append(e.year(w.year(max(q, q % SETTLE)))["water_depth"][0, 0, h])
            d = np.array(out[SETTLE:])
            one = np.r_[d[at, 3:], d[at + 1, :3]]  # April first
            print(f"trees {cover:.1f} {title:7s} April 2010 on: summer {one[2:5].mean():.2f}, winter {one[8:11].mean():.2f}, lowest {one.max():.2f} in month {(one.argmax() + 3) % 12 + 1}, September's rise {one[4] - one[5]:+.2f}; "
                  f"usual year: summer {np.median(d[:, 5:8].mean(1)):.2f}, winter {np.median(d[:, [0, 1, 11]].mean(1)):.2f}, lowest {np.median(d.max(1)):.2f}; by month {np.median(d, 0).round(2)}")


if __name__ == "__main__":
    main(sys.argv[1])
