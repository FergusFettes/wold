"""Which places' windows cut a river off from its catchment, and the box that holds all of it.

uv run python experiments/catchments.py out/catchments.csv     (WOLD_RAW_PATH set)

Great Britain is routed once at 200 m with mapped rivers carved in. For each cell: the largest area drained by a mapped river
in it, nationally and inside the 23 km that a cut of the place sees, and the bounds of that catchment."""

import csv
import sys
from pathlib import Path

import numpy as np

from wold import habitat
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import river_courses
from wold.sources.terrain import os_terrain50

SEEN_M = 11_500  # half the window of cut_places.sh, with its 1 km margin


def routed(z, course, res):
    flw = habitat._flow(habitat.carve(z, course), res)
    return flw, flw.upstream_area("km2")


def main():
    raw, res = Raw.default(download=False), 200
    g = Grid("EPSG:27700", res, 60_000, 0, 660_000, 980_000)
    z, course = os_terrain50(raw, g), river_courses(raw, g)
    flw, area = routed(z, course, res)
    rows = []
    for p in csv.DictReader((Path(__file__).parent / "places.csv").open()):
        x, y = int(p["x"]) // 1000 * 1000, int(p["y"]) // 1000 * 1000
        c, r = (x - 60_000) // res, (980_000 - y - 1000) // res
        s = slice(r, r + 5), slice(c, c + 5)
        a = np.where(course[s] & np.isfinite(z[s]), area[s], 0)
        near = int(SEEN_M // res)
        w = slice(max(r + 2 - near, 0), r + 3 + near), slice(max(c + 2 - near, 0), c + 3 + near)
        _, inside = routed(z[w], course[w], res)
        i = tuple(v.start - o.start for v, o in zip(s, w, strict=True))
        seen = np.where(course[s] & np.isfinite(z[s]), inside[i[0]:i[0] + 5, i[1]:i[1] + 5], 0).max()
        box = ""
        if a.max() > 0:
            k = np.ravel_multi_index(np.add(np.unravel_index(a.argmax(), a.shape), (r, c)), z.shape)
            up = np.argwhere(np.asarray(flw.basins(idxs=np.array([k]))).reshape(z.shape) > 0)
            (r0, c0), (r1, c1) = up.min(0), up.max(0) + 1
            box = " ".join(str(int(v)) for v in (60_000 + c0 * res, 980_000 - r1 * res, 60_000 + c1 * res, 980_000 - r0 * res))
        rows.append({"place": p["name"], "largest_km2": round(float(a.max()), 1), "seen_km2": round(float(seen), 1), "catchment": box})
        print(rows[-1], flush=True)
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
