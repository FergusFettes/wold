"""Typical water width from perpendicular cuts across the mapped reach (building)."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from shapely.ops import nearest_points

from wold.grid import Grid
from wold.sources.ground import _vmd_of


def sections(water, point, radius):
    """Take the connected crossing nearest the reach axis at each station."""
    centre = np.array(nearest_points(water, point)[0].coords[0])
    # Start perpendicular to the long axis of the local bounding rectangle.
    local = water.intersection(shapely.Point(centre).buffer(radius))
    box = local.minimum_rotated_rectangle
    if box.geom_type != "Polygon":
        return None
    edges = np.diff(np.array(box.exterior.coords), axis=0)
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    stations = centre + np.linspace(-0.8, 0.8, 9)[:, None] * radius * axis
    clipped = water.intersection(shapely.Point(centre).buffer(2 * radius))

    def crossing(p, direction):
        ends = p + np.array([[-radius], [radius]]) * direction
        parts = shapely.get_parts(clipped.intersection(shapely.LineString(ends)))
        lines = [g for g in parts if g.geom_type == "LineString" and g.length > 0]
        if lines:
            line = min(lines, key=shapely.Point(p).distance)
            if not line.intersects(shapely.MultiPoint(ends)):
                return line
        return None

    mid = []
    for p in stations:
        line = crossing(p, normal)
        mid.append(None if line is None else np.array(line.centroid.coords[0]))
    widths = []
    for a, p, b in zip(mid, mid[1:], mid[2:]):
        if any(v is None for v in (a, p, b)):
            continue
        # Follow bends by turning perpendicular to the neighbouring midpoints.
        dx, dy = b - a
        line = crossing(p, np.array([-dy, dx]) / np.hypot(dx, dy))
        if line is not None and line.distance(shapely.Point(p)) < 1e-6:
            widths.append(line.length)
    return np.median(widths) if len(widths) >= 3 else None


def measure(tree, point):
    i = tree.nearest(point)
    if i is None or tree.geometries[i].distance(point) > 50:
        return [None] * 5
    water = tree.geometries[i]
    circle = point.buffer(100)
    bank = water.boundary.intersection(circle).length
    area = 2 * water.intersection(circle).area / bank if bank > 100 else None
    return [water.distance(point), area, *(sections(water, point, r) for r in (50, 100, 150))]


def extract(source, dest, *, lines=False, spent=False):
    groups = defaultdict(set)
    with Path("checks/data/river_survey.csv").open() as f:
        for row in csv.DictReader(f):
            if row["part"] == "build" or (spent and row["part"] == "test"):
                x, y = float(row["x"]), float(row["y"])
                groups[x // 100000 * 100000, y // 100000 * 100000].add((x, y))
    with dest.open("x", newline="") as f:
        out = csv.writer(f)
        fields = ["x", "y", "distance", "area", "r50", "r100", "r150"]
        out.writerow(fields + (["line_distance"] if lines else []))
        for (e, n), points in sorted(groups.items()):
            grid = Grid("EPSG:27700", 50, e - 150, n - 150, e + 100150, n + 100150)
            shapes = _vmd_of(source, grid, "SurfaceWater_Area")
            tree = shapely.STRtree(shapely.make_valid(shapes.geometry.to_numpy()))
            if lines:
                streams = _vmd_of(source, grid, "SurfaceWater_Line")
                index = shapely.STRtree(streams.geometry.to_numpy())
            for x, y in sorted(points):
                point = shapely.Point(x, y)
                row = [x, y, *measure(tree, point)]
                if lines:
                    i = index.nearest(point)
                    row.append(None if i is None else point.distance(index.geometries[i]))
                out.writerow(row)
            print(e, n, len(points), flush=True)


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]), lines="--lines" in sys.argv[3:], spent="--spent" in sys.argv[3:])
