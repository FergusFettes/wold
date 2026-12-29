"""Extract a map predictor for survey_width.py from OS VectorMap District (OGL v3).

Run with a GB shapefile zip and a new output CSV. Only site coordinates are used.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import shapely

from wold.grid import Grid
from wold.sources.ground import _vmd_of


def width(tree, point):
    """Twice area over bank length inside a 100 m circle, for the nearest polygon within 25 m."""
    i = tree.nearest(point)
    if i is None:
        return None
    water = tree.geometries[i]
    if water.distance(point) > 25:
        return None
    circle = point.buffer(100)
    bank = water.boundary.intersection(circle).length
    if bank > 100:
        return 2 * water.intersection(circle).area / bank
    return None


def main(source, dest):
    groups = defaultdict(set)
    with Path("checks/data/river_survey.csv").open() as f:
        for row in csv.DictReader(f):
            if row["part"] in ("build", "test"):
                x, y = float(row["x"]), float(row["y"])
                groups[x // 100000 * 100000, y // 100000 * 100000].add((x, y))
    with dest.open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(("x", "y", "width"))
        for (e, n), points in sorted(groups.items()):
            grid = Grid("EPSG:27700", 50, e - 150, n - 150, e + 100150, n + 100150)
            shapes = _vmd_of(source, grid, "SurfaceWater_Area")
            tree = shapely.STRtree(shapely.make_valid(shapes.geometry.to_numpy()))
            for x, y in sorted(points):
                out.writerow((x, y, width(tree, shapely.Point(x, y))))
            print(e, n, len(points), len(shapes), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
