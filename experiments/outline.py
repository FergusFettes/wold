"""Which points lie inside a country's outline (geojson, British National Grid)."""

import json

import numpy as np
from matplotlib.path import Path


def inside(path, x, y):
    at, hit = np.c_[x, y], np.zeros(len(x), bool)
    with open(path) as f:
        shapes = json.load(f)["features"]
    for s in shapes:
        g = s["geometry"]
        for poly in [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]:
            hit |= Path(np.array(poly[0])[:, :2]).contains_points(at)
    return hit
