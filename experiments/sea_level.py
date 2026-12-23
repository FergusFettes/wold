"""The water under grass at the coast, with streams that run short and with a floor at sea level (sea_floor.yaml).

uv run python experiments/sea_level.py STORE LINES     (WOLD_RAW_PATH set)"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from held_fen import COVER
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.site import read_cells
from wold.engine.stream import limits
from wold.sources import Raw
from wold.sources.records import terraclimate


def main(store: str, lines: str) -> None:
    raw, to = Raw.default(download=False), Transformer.from_crs(27700, 4326, always_xy=True)
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open()) if r["name"] in ("coast", "fen", "dry_riverbank")]
    for name, x, y in [*points, ("fen_swaton", 516275.0, 336285.0)]:
        record = Record.of([terraclimate(raw, *to.transform(x, y))])
        x0, y0, n = int(x // 1000) * 1000, int(y // 1000) * 1000, len(record.years)
        box = [x0, y0, x0 + 1000, y0 + 1000]
        p, g = read_cells(store, box, [0], [0])
        s, h = limits(p, box, 1000, [0], [0], record, lines, store, raw), p.habitats.index("floodplain")
        p = replace(p, near=s.near)
        w = Weather(g["tas"], g["pr"], g["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
        print(f"{name}: sea over the stream {p.sea[0]:.2f} m, ground over the stream {p.height[0, h]:.2f}, fed by the stream {s.near[0]:.3f} of the land")
        for title, cover, kw in (("bare", "on", {}), ("grass", "grass", {}), ("grass, held", "grass", {"held_floodplain": True})):
            for floor in (False, True):
                e, d, i = Engine(p, ["simple"], ["limited"], [cover], sea_floor=floor, **kw), [], []
                for year in range(n):
                    e.accept(np.full(e.seen.shape, COVER))
                    o = e.year(w.year(year) | {"flow": s.flow[year, s.index][None]})
                    d.append(o["water_depth"][0, 0, h])
                    i.append(o["index"][0, 0, h])
                d = np.array(d)[10:]
                print(f"  {title + (', sea' if floor else ''):18s} Apr-Sep {np.median(d[:, 3:9]):.2f}, deepest {d.max():.2f}  Dec-Feb {np.median(d[:, [11, 0, 1]]):.2f}  index {np.mean(i[10:]):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
