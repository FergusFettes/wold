"""Habitats for areas too big to hold in memory, with the same result as doing them in one piece.

Water never crosses a basin edge, so flow directions are found once for the whole area and each group
of river basins is then routed alone. What remains looks no further than a kilometre and runs in
blocks with that margin. Pixel layers live in a scratch directory as memory maps.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyflwdir
from affine import Affine
from pyflwdir import dem
from scipy import ndimage

from . import habitat
from .grid import Grid

GROUP_PX = 4096  # basins draining out within one square of this size are routed together
MARGIN_PX = 40


class Layers:
    def __init__(self, root: Path, shape: tuple[int, int]):
        self.root, self.shape = root, shape

    def new(self, name: str, dtype) -> np.ndarray:
        a = np.lib.format.open_memmap(self.root / f"{name}.npy", "w+", dtype=dtype, shape=self.shape)
        setattr(self, name, a)
        return a


@contextmanager
def scratch(parent: Path):
    parent.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="split-", dir=parent))
    try:
        yield d
    finally:
        shutil.rmtree(d)


def squares(shape: tuple[int, int], size: int, margin: int = 0):
    """(core in the array, window with margin, core in the window), row by row."""
    for r in range(0, shape[0], size):
        for c in range(0, shape[1], size):
            r1, c1 = min(r + size, shape[0]), min(c + size, shape[1])
            a, b = max(r - margin, 0), max(c - margin, 0)
            win = slice(a, min(r1 + margin, shape[0])), slice(b, min(c1 + margin, shape[1]))
            yield (slice(r, r1), slice(c, c1)), win, (slice(r - a, r1 - a), slice(c - b, c1 - b))


def basin_groups(d8: np.ndarray, layers: Layers, group_px: int) -> tuple[np.ndarray, list]:
    """Label pixels by group of basins. Basins whose outlets share a square go together."""
    flw = pyflwdir.from_array(d8, ftype="d8", check_ftype=False)
    pits = np.asarray(flw.idxs_pit).astype(np.int64)
    ncol = d8.shape[1]
    square = pits // ncol // group_px * (ncol // group_px + 1) + pits % ncol // group_px
    _, group = np.unique(square, return_inverse=True)
    lut = np.r_[0, group + 1].astype("int32")
    basins = np.asarray(flw.basins())
    del flw
    label = layers.new("group", "int32")
    for r in range(0, d8.shape[0], 1024):
        label[r:r + 1024] = lut[basins[r:r + 1024]]
    del basins
    return label, ndimage.find_objects(label)


def pixels(layers: Layers, grid: Grid, runoff: np.ndarray, f: int, share, group_px: int = GROUP_PX, log=print) -> None:
    """Fill the routing layers. Needs `z`, `water`, `dug`, `course` and geology in `layers`;
    `runoff` is per cell of `f` pixels and `share(window)` gives channel starts."""
    res, t0 = grid.res, time.perf_counter()
    z, dug = layers.z, layers.dug

    def say(what):
        log(f"  {what}: {time.perf_counter() - t0:.0f} s")

    burnt = np.where(np.isfinite(z), z, habitat.NODATA).astype("float32")
    np.subtract(burnt, np.float32(habitat.P["river_carve_m"]), out=burnt, where=np.asarray(layers.course) & (burnt != habitat.NODATA))
    d8 = dem.fill_depressions(burnt, nodata=habitat.NODATA)[1]
    del burnt
    say("flow directions")
    group, boxes = basin_groups(d8, layers, group_px)
    say(f"{len(boxes)} basin groups, largest window {max((s[0].stop - s[0].start) * (s[1].stop - s[1].start) for s in boxes if s) / 1e6:.0f} M pixels")

    count, flow = layers.new("count", "float64"), layers.new("flow", "float64")
    hand, flood, channel = layers.new("hand", "float32"), layers.new("flood", bool), layers.new("channel", bool)
    for i, w in enumerate(boxes, 1):
        if w is None:
            continue
        mine = group[w] == i
        flw = pyflwdir.from_array(np.where(mine, d8[w], 247).astype("uint8"), ftype="d8", check_ftype=False,
                                  transform=Affine(res, 0, 0, 0, -res, 0))
        q = runoff[np.ix_(np.arange(w[0].start, w[0].stop) // f, np.arange(w[1].start, w[1].stop) // f)]
        rt = habitat.route(flw, np.where(mine, z[w], np.nan).astype("float64"), res, layers.water[w], share(w), q, dug[w])
        for whole, part in ((count, rt.count), (flow, rt.flow), (hand, rt.hand), (flood, rt.flood), (channel, rt.channel)):
            whole[w][mine] = part[mine]
        del flw, rt
    del d8, group
    say("routing")

    narrow, met = layers.new("narrow", bool), layers.new("met", bool)
    for core, win, inner in squares(z.shape, 4096, MARGIN_PX):
        a, b = habitat.narrow_water(np.asarray(layers.water[win]) | ~np.isfinite(z[win]), np.asarray(channel[win]), res)
        narrow[core], met[core] = a[inner], b[inner]
    river = layers.new("river", bool)
    river[:] = habitat.joined_rivers(np.asarray(narrow), np.asarray(met))
    say("mapped rivers")


def routing(layers: Layers, w) -> habitat.Routing:
    return habitat.Routing(*(np.asarray(getattr(layers, k)[w]) for k in ("count", "flow", "hand", "flood", "channel")))
