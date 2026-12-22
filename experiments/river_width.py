"""Channel width by the rule against the width of the mapped river, where one crosses a place's cell.

uv run python experiments/river_width.py out/e1-river     (WOLD_RAW_PATH set)

By the rule: the bank height in the store, turned back into a width, so it is the mean along the bank. Mapped: twice the area of each OS VectorMap
water polygon in the cell over the length of its bank there; lakes and creeks are listed too."""

import csv
import sys
from pathlib import Path

import shapely

from wold.engine.site import read
from wold.grid import Grid
from wold.habitat import BANK, P
from wold.sources import Raw
from wold.sources.ground import _vmd


def main():
    raw = Raw.default(download=False)
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open())]
    p, _ = read([Path(sys.argv[1]) / q[0] for q in points], points)
    for j, (name, x, y) in enumerate(points):
        x, y = x // 1000 * 1000, y // 1000 * 1000
        cell, found = shapely.box(x, y, x + 1000, y + 1000), []
        for g in _vmd(raw, Grid("EPSG:27700", 1000, x, y, x + 1000, y + 1000), "SurfaceWater_Area").geometry:
            bank = g.boundary.intersection(cell).length
            if bank > 100:
                found.append((g.intersection(cell).area, 2 * g.intersection(cell).area / bank))
        rule = (p.height[j, BANK] / P["bank_top_coef"]) ** (1 / P["bank_top_exponent"]) if p.area[j, BANK] > 0 else float("nan")
        print(f"{name:14s} rule {rule:5.1f} m | mapped " + (", ".join(f"{w:.1f} m ({a / 1e4:.1f} ha)" for a, w in sorted(found, reverse=True)[:4]) or "none"))


if __name__ == "__main__":
    main()
