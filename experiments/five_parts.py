"""Five parts of a square: the library's rule on whole ground against the first one, worked in a window round each square (five_parts.yaml).

uv run python experiments/five_parts.py NAME XMIN YMIN     60 km from that corner, British grid; under a minute; WOLD_RAW_PATH set"""

import sys
import time

import numpy as np
from peat_streams import PAD, gathered
from scipy.ndimage import distance_transform_edt

from wold.grid import Grid
from wold.habitat import fifths, hollows
from wold.rivers import directions
from wold.sources import Raw
from wold.sources.ground import os_vmd_natural, river_courses
from wold.sources.terrain import os_terrain50

RES, KM, EDGE = 50.0, 60, 10


def window(z, r, c):
    """peat_streams.parts for one square: mean way, and mean way of each fifth."""
    a, b = r * 20 - PAD, c * 20 - PAD
    w = z[a : a + 20 + 2 * PAD, b : b + 20 + 2 * PAD]
    steep, me = np.hypot(*np.gradient(w, RES)), (slice(PAD, PAD + 20),) * 2
    hollow = gathered(directions(w, np.zeros(w.shape, bool)), w) * RES**2 >= 2000 / np.maximum(steep, 0.01) ** 2
    way = RES * np.maximum(distance_transform_edt(~hollow), 0.5) if hollow.any() else np.full(w.shape, RES * PAD)
    drain, way = (steep / way)[me].ravel(), way[me].ravel()
    return [way[k].mean() for k in np.array_split(np.argsort(drain, kind="stable"), 5)], hollow.any()


def main(name, x0, y0):
    t = time.time()
    raw, g = Raw.default(download=False), Grid("EPSG:27700", RES, x0, y0, x0 + KM * 1000, y0 + KM * 1000)
    z, course = os_terrain50(raw, g).astype("f4"), river_courses(raw, g)
    vmd = os_vmd_natural(raw, g)
    water, natural = vmd["inland"] | vmd["tidal"], course & ~vmd["dug"]
    flat = np.nan_to_num(z)
    area = gathered(directions(flat, course), flat) * RES**2 / 1e6
    land = np.where(water, 0.0, 1.0)  # a cut takes bank and floodplain off as well, by habitat.free_share
    dry, drains, new = (fifths(z, land, hollows(z, water, c, area, RES), RES, 20) for c in (np.zeros(g.shape, bool), course, natural))
    dry, drains = dry["part_to_hollow"], drains["part_to_hollow"]
    took = time.time() - t
    mostly = (np.isfinite(z) & ~water).reshape(KM, 20, KM, 20).mean((1, 3)) >= 0.5
    crossed = natural.reshape(KM, 20, KM, 20).any((1, 3))
    inner = np.zeros((KM, KM), bool)
    inner[EDGE:-EDGE, EDGE:-EDGE] = True
    at = np.argwhere(mostly & inner)
    at = at[np.random.default_rng(0).permutation(len(at))[:220]]
    old, seen = zip(*(window(flat, r, c) for r, c in at), strict=True)
    old, seen, i = np.array(old).mean(-1), np.array(seen), tuple(at.T)
    e = drains[i].mean(-1)
    a, b = new["part_to_hollow"][i].mean(-1), dry[i].mean(-1)
    print(f"{name}: {len(at)} squares; {took:.0f} s for {KM} km")
    print(f"  mean way to a channel, middle square: window {np.median(old):.0f} m, whole ground {np.median(b):.0f}, with natural rivers {np.median(a):.0f}, with dug ones too {np.median(e):.0f}")
    print(f"  middle of new over old {np.median(a / old):.3f}, without mapped rivers {np.median(b / old):.3f}; off by over a quarter {np.mean(np.abs(a / old - 1) > 0.25):.0%}, {np.mean(np.abs(b / old - 1) > 0.25):.0%}")
    x = crossed[i]
    print(f"  no hollow in the window {np.mean(~seen):.0%}; of {x.sum()} squares a natural river crosses, the longest mean way {a[x].max() if x.any() else 0:.0f} m, at or over 1,500 m: {(a[x] >= 1500).sum()}")
    s, d, w = (new[k][i] for k in ("part_slope", "part_drain", "part_to_hollow"))
    print(f"  drain x way over the true slope, fifths: {np.round(np.median(d * w / np.maximum(s, 1e-6), 0), 2)}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
