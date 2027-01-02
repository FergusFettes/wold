"""Which 1 km cells drain to each gauge of build and test, with their climate and rock, so that a rule for flow can be tried in seconds.
Routed at 200 m: that is enough to say which rock and rain a gauge drains, and takes a sixteenth of the memory.

uv run python experiments/gauge_basins.py out/rivers/basins.npz"""

import sys
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
from rivers_data import gauges  # noqa: E402

from wold import rivers  # noqa: E402
from wold.cut import climate_fields, plan_sources  # noqa: E402
from wold.grid import Grid, block_mean, blocks  # noqa: E402
from wold.sources import Raw  # noqa: E402
from wold.sources.ground import bgs625k, river_courses  # noqa: E402
from wold.sources.terrain import os_terrain50  # noqa: E402
from wold.split import stages  # noqa: E402


@nb.njit
def basins(d8, land, label):
    """Gives each pixel (d8, land and label are flat, d8 of shape ny, nx) the mark of the first marked pixel downstream, -2 if there is
    none. On entry marked pixels hold 0 or more and all others -1."""
    ny, nx = d8.shape
    way, ground = d8.ravel(), land.ravel()
    path = np.empty(1_000_000, np.int64)
    for i in range(way.size):
        n, j = 0, i
        while label[j] == -1:
            label[j] = -2
            path[n] = j
            n += 1
            dr, dc = rivers._to(way[j])
            r, c = j // nx + dr, j % nx + dc
            if not ground[j] or not (dr or dc) or not (0 <= r < ny and 0 <= c < nx):
                break
            j = r * nx + c
        for k in range(n):
            label[path[k]] = label[j]


class Data:
    def file(self, name):
        return Path(__file__).parents[1] / "checks/data" / name


def main():
    raw, box = Raw.default(download=False), rivers.BRITAIN
    say = stages()
    rivers.RES = 200.0
    fine, cells = Grid("EPSG:27700", 50.0, *box), Grid("EPSG:27700", 1000.0, *box)
    course = blocks(river_courses(raw, fine), 4).any(-1)
    z = block_mean(os_terrain50(raw, fine).astype("float32"), 4)
    land, d8 = np.isfinite(z), rivers.directions(z, course)
    n = rivers.network(z, d8, np.ones((12, *cells.shape)), box, 5)
    say("network")
    at, ids = [], []
    for part in ("build", "test"):
        g, a, _ = gauges(Data(), n, part)
        at.append(a)
        ids.append(g["id"])
    at, ids = np.concatenate(at), np.concatenate(ids)
    pixel, first = np.unique(n.cell[at], return_inverse=True)  # two gauges may share a pixel
    label = np.full(d8.size, -1, np.int32)
    label[pixel] = np.arange(pixel.size)
    basins(d8, land, label)
    say("basins")
    nx = z.shape[1]
    down = np.full(pixel.size, -1)
    for k, p in enumerate(pixel):
        dr, dc = rivers._to(d8[p // nx, p % nx])
        if dr or dc:
            down[k] = label[p + dr * nx + dc]
    f = round(1000 / rivers.RES)
    on = np.flatnonzero(label >= 0)
    cell = (on // nx // f) * cells.shape[1] + on % nx // f
    here = np.flatnonzero(np.bincount(cell, minlength=cells.shape[0] * cells.shape[1]))
    number = np.zeros(cells.shape[0] * cells.shape[1], np.int64)
    number[here] = np.arange(here.size)
    share = np.bincount(label[on] * np.int64(here.size) + number[cell], minlength=pixel.size * here.size).reshape(pixel.size, here.size)
    share = (share * (rivers.RES**2 / 1e6)).astype("float32")
    say("cells of each")
    for k in np.argsort(-depth(down)):  # the furthest up first
        if down[k] >= 0:
            share[down[k]] += share[k]
    clim, _ = climate_fields(raw, cells, plan_sources(cells, None, {"climate": ["hadukgrid"]})[1])
    rock = bgs625k(raw, cells)
    np.savez_compressed(sys.argv[1], id=ids, here=here, km2=share[first], **{k: clim[k].reshape(-1, 12)[here] for k in ("tas", "pr", "pet")},
                        **{k: rock[k].ravel()[here] for k in ("bedrock_class", "superficial_class")})
    print(ids.size, "gauges;", here.size, "cells; area over the network's, 5 to 95 %:", np.percentile(share[first].sum(1) / n.area_km2[at], [5, 50, 95]).round(3))


def depth(down):
    """Steps from each gauge to the last one downstream."""
    out = np.zeros(down.size, int)
    for i in range(down.size):
        j = i
        while down[j] >= 0:
            j, out[i] = down[j], out[i] + 1
    return out


if __name__ == "__main__":
    main()
