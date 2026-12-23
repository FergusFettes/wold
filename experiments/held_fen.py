"""What holds water under grass at the fens, the coast and the dry riverbank: nothing, the held floodplain rule or the fen rule (floodplain_level.yaml).

uv run python experiments/held_fen.py STORE"""

import csv
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

COVER = 0.5


def main(store: str) -> None:
    rows = [r for r in csv.DictReader((Path(__file__).parent / "places.csv").open()) if r["name"] in ("fen", "coast", "dry_riverbank")]
    q = [(r["name"], float(r["x"]), float(r["y"])) for r in rows] + [("fen_swaton", 516275, 336285)]
    p, g = read([store] * len(q), q)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    rec = Record.of([terraclimate(Raw.default(), *to.transform(x, y)) for _, x, y in q])
    n, h = len(rec.years), p.habitats.index("floodplain")
    w = Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
    print("places", p.names, "floodplain's share", p.area[:, h].round(2), "fen peat", p.fen)
    cases = {"bare": ("on", {}), "grass": ("grass", {}), "grass, held": ("grass", {"held_floodplain": True}),
             "grass, fen rule, no supply": ("grass", {"fen": True, "fen_supply_mm": 0.0}), "grass, fen rule": ("grass", {"fen": True}), "grass, fen rule and held": ("grass", {"fen": True, "held_floodplain": True})}
    for title, (between, kw) in cases.items():
        e, d, i = Engine(p, ["simple"], ["limited"], [between], **kw), [], []
        for y in range(n):
            e.accept(np.full(e.seen.shape, COVER))
            o = e.year(w.year(y))
            d.append(o["water_depth"][0, :, h])
            i.append(o["index"][0, :, h])
        d = np.array(d)[10:]
        print(f"  {title:28s} Apr-Sep {np.median(d[..., 3:9], (0, 2)).round(2)}  Dec-Feb {np.median(d[..., [11, 0, 1]], (0, 2)).round(2)}  index {np.mean(i[10:], 0).round(2)}")


if __name__ == "__main__":
    main(sys.argv[1])
