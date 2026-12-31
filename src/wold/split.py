"""Habitats for areas too big to hold in memory, with the same result as doing them in one piece.

Water never crosses a basin edge, so flow directions are found once for the whole area and each group
of river basins is then routed alone. What remains looks no further than a kilometre and runs in
blocks with that margin. Pixel layers live in a scratch directory as memory maps.
"""

from __future__ import annotations

import resource
import shutil
import sys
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
ROUTED = ("count", "flow", "signed_hand", "flood", "channel", "drop")


def stages(log=print):
    """A function that logs the time since it was last called and the peak memory so far."""
    last = [time.perf_counter()]

    def say(what):
        now = time.perf_counter()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
        log(f"  {what}: {now - last[0]:.0f} s, peak {peak:.1f} GB", flush=True)
        last[0] = now

    return say


class Layers:
    def __init__(self, root: Path, shape: tuple[int, int]):
        self.root, self.shape, self.names = root, shape, []

    def new(self, name: str, dtype) -> np.ndarray:
        a = np.lib.format.open_memmap(self.root / f"{name}.npy", "w+", dtype=dtype, shape=self.shape)
        setattr(self, name, a)
        self.names.append(name)
        return a

    def release(self) -> None:
        """Map the files afresh, so pages already used stop counting as memory in use."""
        for k in self.names:
            setattr(self, k, None)
            setattr(self, k, np.lib.format.open_memmap(self.root / f"{k}.npy", "r+"))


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


def basin_groups(d8: np.ndarray, layers: Layers, group_px: int) -> list:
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
    return ndimage.find_objects(label)


def pixels(layers: Layers, grid: Grid, runoff: np.ndarray, f: int, share, group_px: int = GROUP_PX, stage=None, beds: str = "even", width_rule: str = "hey", over: int = 1) -> None:
    """Fill the routing layers. Needs `z`, `water`, `dug`, `course` and geology in `layers`;
    `runoff` is per cell of `f` pixels and `share(window)` gives channel starts."""
    res, stage = grid.res, stage or stages()

    def say(what):
        layers.release()
        stage(what)

    layers.release()
    burnt = np.where(np.isfinite(layers.z), layers.z, habitat.NODATA).astype("float32")
    land, deep = burnt != habitat.NODATA, np.float32(habitat.P["river_carve_m"])
    if hasattr(layers, "level"):  # as habitat.carve, in place
        np.add(burnt, deep, out=burnt, where=land)
        np.copyto(burnt, layers.level, where=land & np.isfinite(layers.level))
    else:
        np.subtract(burnt, deep, out=burnt, where=np.asarray(layers.course) & land)
    del land
    layers.release()
    d8 = dem.fill_depressions(burnt, nodata=habitat.NODATA)[1]
    del burnt
    if hasattr(layers, "level"):
        habitat.steer(d8, layers.z, layers)
    say("flow directions")
    boxes = basin_groups(d8, layers, group_px)
    say(f"{len(boxes)} basin groups, largest window {max((s[0].stop - s[0].start) * (s[1].stop - s[1].start) for s in boxes if s) / 1e6:.0f} M pixels")

    for k, dtype in (("count", "float64"), ("flow", "float64"), ("signed_hand", "float32"), ("flood", bool), ("channel", bool), ("drop", "float32")):
        layers.new(k, dtype)
    for i, w in enumerate(boxes, 1):
        if w is None:
            continue
        mine = np.asarray(layers.group[w]) == i
        flw = pyflwdir.from_array(np.where(mine, d8[w], 247).astype("uint8"), ftype="d8", check_ftype=False,
                                  transform=Affine(res, 0, 0, 0, -res, 0))
        q = runoff[np.ix_(np.arange(w[0].start, w[0].stop) // f, np.arange(w[1].start, w[1].stop) // f)]
        rt = habitat.route(flw, np.where(mine, layers.z[w], np.nan).astype("float64"), res, layers.water[w], share(w), q,
                           layers.dug[w], beds=beds, over=over, width_rule=width_rule)
        for k in ROUTED:
            getattr(layers, k)[w][mine] = getattr(rt, k)[mine]
        del flw, rt, mine
        layers.release()
    del d8
    say("routing")

    narrow, met = np.zeros(layers.shape, bool), np.zeros(layers.shape, bool)
    for core, win, inner in squares(layers.shape, 4096, MARGIN_PX):
        a, b = habitat.narrow_water(np.asarray(layers.water[win]) | ~np.isfinite(layers.z[win]), np.asarray(layers.channel[win]), res)
        narrow[core], met[core] = a[inner], b[inner]
    layers.release()
    layers.new("river", bool)[:] = habitat.joined_rivers(narrow, met)
    del narrow, met
    say("mapped rivers")


def routing(layers: Layers, w) -> habitat.Routing:
    return habitat.Routing(*(np.asarray(getattr(layers, k)[w]) for k in ROUTED))
