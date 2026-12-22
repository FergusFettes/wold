"""Which of the twelve cells hold a river the window cuts off, by the check `wold cut` makes.

uv run python experiments/cut_off.py out/e1-water     (WOLD_RAW_PATH set)"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import cut_off

CONTEXT = {"dry_riverbank": (380000, 280000, 500000, 400000), "pinewood_glen": (195000, 805000, 235000, 840000)}  # cut_rivers.sh


def main():
    raw = Raw.default(download=False)
    for p in csv.DictReader((Path(__file__).parent / "places.csv").open()):
        x, y = int(float(p["x"])) // 1000 * 1000, int(float(p["y"])) // 1000 * 1000
        g = Grid("EPSG:27700", 1000, x, y, x + 1000, y + 1000)
        b = json.loads((Path(sys.argv[1]) / p["name"] / "open/manifest.json").read_text())["bounds"]
        said = []
        for seen in ((b[0] - 1000, b[1] - 1000, b[2] + 1000, b[3] + 1000), CONTEXT.get(p["name"])):
            if seen:
                share, name = cut_off(raw, g, seen)
                said.append("no river" if np.isnan(share).all() else f"{np.nanmax(share):.0%} lost {name}")
        print(f"{p['name']:14s} " + " | with context: ".join(said), flush=True)


if __name__ == "__main__":
    main()
