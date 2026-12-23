"""Streams read off the national lines (wold.engine.stream.limits) against those routed for one place at a time (stream.py).

uv run python experiments/square_streams.py STORE LINES     (WOLD_RAW_PATH set; places whose stream has been routed and kept)"""

import csv
import sys
from pathlib import Path

import numpy as np
import stream as single
from pyproj import Transformer

from wold.engine import Engine, Record
from wold.engine.site import read_cells
from wold.engine.stream import limits
from wold.sources import Raw
from wold.sources.records import terraclimate


def main(store: Path, lines: Path) -> None:
    raw, to = Raw.default(download=False), Transformer.from_crs(27700, 4326, always_xy=True)
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open())]
    print("place            share fed: alone, square | mean flow, mm a year over 1 km2: alone, square")
    for q in [*points, ("fen_swaton", 516275.0, 336285.0)]:
        if not single.kept(store, q).exists():
            continue
        record = Record.of([terraclimate(raw, *to.transform(*q[1:]))])
        x, y = (int(v // 1000) * 1000 for v in q[1:])
        box = [x, y, x + 1000, y + 1000]
        places, _ = read_cells(store, box, [0], [0])
        z = np.load(single.kept(store, q))
        alone = single.near(Engine(places, ["off"], ["off"], ["off"]), [z["d"]], [z["a"]])[0][0]
        s = limits(places, box, 1000, [0], [0], record, lines, store, raw)
        print(f"{q[0]:16s} {alone:.3f} {s.near[0]:.3f} | {float(z['flow']):9.0f} {s.flow[:-1, 0].sum(-1).mean():9.0f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
