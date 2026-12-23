"""Depth of the held floodplain's water by tree cover, with bare ground or grass between the crowns (floodplain_level.yaml).

uv run python experiments/held_cover.py STORE"""

import sys

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

SQUARES = [("clay, Deeping Gate", 515405, 309305), ("chalk, Upavon", 413670, 155000), ("sand, Dirtness", 474955, 409795)]


def main(store: str) -> None:
    p, g = read([store] * len(SQUARES), SQUARES)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    rec = Record.of([terraclimate(Raw.default(), *to.transform(x, y)) for _, x, y in SQUARES])
    h, n = p.habitats.index("floodplain"), len(rec.years)
    w = Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
    print("median depth, m, April to September:", [s[0] for s in SQUARES], "floodplain's share of the square", p.area[:, h].round(2))
    for held, between in ((False, "on"), (True, "on"), (True, "grass")):
        for cover in (0, 0.3, 0.7, 1):
            e, depth = Engine(p, ["simple"], ["limited"], [between], held_floodplain=held), []
            for y in range(n):
                e.accept(np.full(e.seen.shape, float(cover)))
                depth.append(e.year(w.year(y))["water_depth"][0, :, h, 3:9])
            print(f"  {'held' if held else 'today':6s}{'bare' if between == 'on' else between:6s}between crowns, trees cover {cover:3.1f}: {np.median(depth[10:], (0, 2)).round(2)}")


if __name__ == "__main__":
    main(sys.argv[1])
