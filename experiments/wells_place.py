"""Each well's height over the nearest channel, from its datum and that channel's own 50 m pixel. No level is read.

uv run --with scipy python experiments/wells_place.py RIVERS      RIVERS wights' network of Britain, britain.npz"""

import csv
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

from wold.sources import Raw
from wold.sources.ground import RIVERS, RIVERS_URL, _all_links

DATA = Path(__file__).parents[1] / "checks" / "data"
rows = [r for r in csv.DictReader(open(DATA / "wells.csv")) if r["part"] != "sealed"]
n = np.load(sys.argv[1])
row, col = n["cell"] // 13200, n["cell"] % 13200
away, near = cKDTree(np.c_[col * 50.0 + 25, 1_230_000 - row * 50.0 - 25]).query([[float(r["x"]), float(r["y"])] for r in rows])
# The nearest river OS Open Rivers maps and nobody dug; its bed is that of the valley line within 200 m of it.
tree, dug = _all_links(str(Raw.default().fetch_url("os_open_rivers", RIVERS, RIVERS_URL).resolve()))
lines, X = np.asarray(tree.geometries)[~np.asarray(dug, bool)], np.c_[col * 50.0 + 25, 1_230_000 - row * 50.0 - 25]
xy = np.array([[float(r["x"]), float(r["y"])] for r in rows])
P = shapely.points(xy)
k = shapely.STRtree(lines).nearest(P)
foot = shapely.get_coordinates(shapely.line_interpolate_point(lines[k], shapely.line_locate_point(lines[k], P)))
far, j = cKDTree(X).query(foot)
with open(DATA / "wells_place.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["id", "over_stream_m", "stream_away_m", "over_river_m", "river_away_m"])
    w.writerows([r["id"], f"{max(float(r['datum']) - float(z), 0):.2f}", f"{a:.0f}", f"{max(float(r['datum']) - float(b), 0):.2f}" if f < 200 else "", f"{np.hypot(*(q - e)):.0f}"]
                for r, z, a, b, f, q, e in zip(rows, n["z"][near], away, n["z"][j], far, foot, xy, strict=True))
