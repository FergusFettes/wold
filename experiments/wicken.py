"""Wicken Fen's water table by the fen rule, under open grass and under half tree cover, each recorded year. Foretold in wicken.yaml.

uv run python experiments/wicken.py STORE"""

import sys

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

CELL, SETTLE = (555500, 270500), 10


def levels(store: str, cover: float, **rule) -> tuple[np.ndarray, np.ndarray]:
    """(years,), (years, months): month ends, m below ground. The first years are run twice, to settle."""
    p, g = read([store], [("fen", *CELL)])
    rec = Record.of([terraclimate(Raw.default(), *Transformer.from_crs(27700, 4326, always_xy=True).transform(*CELL))])
    n, h = len(rec.years), p.habitats.index("floodplain")
    w = Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
    e, out = Engine(p, ["simple"], ["limited"], ["grass"], **rule), []
    for y in range(-SETTLE, n):
        e.accept(np.full(e.seen.shape, cover))
        out.append(e.year(w.year(max(y, y % SETTLE)))["water_depth"][0, 0, h])
    return np.asarray(rec.years), np.array(out[SETTLE:])


def main(store: str) -> None:
    for cover in (0.0, 0.5):
        for title, rule in {"grass alone": {}, "fen rule, 0": {"fen": True, "fen_supply_mm": 0.0}, "fen rule, 10": {"fen": True}, "fen rule, 20": {"fen": True, "fen_supply_mm": 20.0}}.items():
            years, d = levels(store, cover, **rule)
            summer, winter, low, high = d[:, 5:8].mean(1), d[:, [0, 1, 11]].mean(1), d.max(1), d.min(1)
            print(f"trees {cover:.1f} {title:13s} summer {np.median(summer):.2f}, winter {np.median(winter):.2f}, yearly lowest {np.median(low):.2f} ({np.quantile(low, 0.1):.2f} to {np.quantile(low, 0.9):.2f}), highest {np.median(high):.2f}")
            if title == "fen rule, 10":
                for a, b in ((1960, 1979), (1980, 1999), (2000, 2025)):
                    k = (years >= a) & (years <= b)
                    print(f"    {a}-{b}: summer {np.median(summer[k]):.2f}, winter {np.median(winter[k]):.2f}, lowest {np.median(low[k]):.2f}")
                print("    by year, summer / winter:", " ".join(f"{y}:{s:.2f}/{v:.2f}" for y, s, v in zip(years, summer, winter, strict=True) if y >= 1980))


if __name__ == "__main__":
    main(sys.argv[1])
