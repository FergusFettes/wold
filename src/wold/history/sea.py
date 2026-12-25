"""The sea's level through the last 13,000 years, and how far it backs up the rivers (experiments/peat_sea.yaml).

Mean sea level is Bradley et al. 2011 and the tide Ward et al. 2016, both as PALTIDE has them (CC BY 4.0). River beds are today's."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from ..rivers import RES
from ..sources import Raw

DATA = "paltide/paltide.domain.v2.npz"  # PALTIDE cut to the seas around Britain
KYR = np.arange(14)
SPRING = 1.34  # half a spring tide over the height of the moon's tide
SILT_M, SILT_E_M = 0.005, 25_000.0  # prior: silt laid a year at a river's mouth, m, and how far up the river that falls by e, m
LAID_M = {"peat": ((20.0, 1.0),), "alluvium": ((5.0, 6.0), (20.0, 1.0))}  # by drift: ground under so many m has so many m laid on it since the ice; the middle squares of the Fens, Payne et al. 2025. The national map of drift counts tidal silt as alluvium
POND = 0.5  # prior: where a fresh river stands at the coast, between mean sea level and high water of springs


@dataclass
class Behind:
    """The river beside each place: its bed `z` (m), the highest bed `sill` between it and the sea, how `far` that is (m), and where the river stands as it
    meets the sea, `levels` (thousand years, places)."""

    z: np.ndarray
    sill: np.ndarray
    far: np.ndarray
    levels: np.ndarray

    def __call__(self, age: float) -> np.ndarray:
        """How far (m) the sea holds each river up over its bed; 0 where it does not reach."""
        now = self._level(age)
        return np.where(now > self.sill, now - self.z, 0.0)

    def _level(self, age: float) -> np.ndarray:
        a = min(max(age / 1000, 0), KYR[-1])
        k = min(int(a), KYR[-1] - 1)
        return self.levels[k] + (a - k) * (self.levels[k + 1] - self.levels[k])

    def rise(self, age: float) -> np.ndarray:
        """How far (m) high water stood over today's: the mean sea's rise with the change of the tide in it, up to 0.7 m at 6,000 years ago in the Wash."""
        return self._level(age) - self.levels[0]

    def silt(self) -> np.ndarray:
        """Silt, m a year, that the tides can lay where the sea stands over the ground."""
        return SILT_M * np.exp(-self.far / SILT_E_M)

    def some(self, s) -> "Behind":
        return Behind(self.z[s], self.sill[s], self.far[s], self.levels[:, s])


def behind(lines: Path, raw: Raw, at, shape=(1230, 660), lower=None) -> Behind:
    """For kilometre squares `at` (row, column) of the national map. Squares without a river take the nearest. `lower`: how far (m) ground and beds of each
    square of the map lay under today's."""
    with np.load(lines) as r:
        z, down, cell = r["z"].astype(float), r["down"].astype(np.int64), r["cell"]
    side = 1000 // int(RES)  # pixels along a kilometre
    wide = shape[1] * side
    square = cell // wide // side * shape[1] + cell % wide // side
    if lower is not None:
        z -= np.ravel(lower)[square]
    sill, ends = z.copy(), np.where(down < 0, np.arange(len(z)), down)
    far = RES * np.hypot(cell // wide - cell[ends] // wide, cell % wide - cell[ends] % wide)
    while True:  # each pass looks twice as far down
        sill, further = np.maximum(sill, sill[ends]), ends[ends]
        far = far + far[ends]
        if np.array_equal(further, ends):
            break
        ends = further
    order = np.lexsort((z, sill, square))
    squares, first = np.unique(square[order], return_index=True)
    beside = np.full(shape[0] * shape[1], -1)
    beside[squares] = order[first]
    beside = beside.reshape(shape)
    i, j = distance_transform_edt(beside < 0, return_distances=False, return_indices=True)[:, at[:, 0], at[:, 1]]
    c = beside[i, j]
    out = cell[ends[c]]
    return Behind(z[c], sill[c], far[c], levels(raw, (out % wide + 0.5) * RES, shape[0] * 1000 - (out // wide + 0.5) * RES))


def laid_since(drift, elevation, fens=None) -> np.ndarray:
    """How far (m) the ground of 11,700 years ago lay under today's: what LAID_M has for the `drift` (names) of low squares, or `fens`, today's ground less
    the old, where it is a number. Read off today's maps: a run on it is given where, and how deep, peat can lie in the lowlands."""
    out = np.zeros(np.shape(elevation))
    for name, steps in LAID_M.items():
        for under, deep in reversed(steps):
            out[(np.asarray(drift) == name) & (np.asarray(elevation) < under)] = deep
    return out if fens is None else np.where(np.isfinite(fens), np.maximum(fens, 0), out)


def levels(raw: Raw, x, y) -> np.ndarray:
    """Where fresh rivers stand as they meet the sea, m over today's mean sea level, (thousand years, points)."""
    with np.load(raw.find(DATA)) as g:
        lon, lat, sea, moon, wet = g["lon"], g["lat"], g["rsl"][KYR].astype(float), g["amp_m2"][KYR], g["wet"][KYR] == 1
    points, one = np.unique(np.stack([x, y], 1), axis=0, return_inverse=True)
    lo, la = Transformer.from_crs(27700, 4326, always_xy=True).transform(*points.T)
    i, j = (np.abs(ax[:, None] - v).argmin(0) for ax, v in ((lat, la), (lon, lo)))
    across = float(np.cos(np.radians(lat.mean())))
    steps = [abs(lat[1] - lat[0]), abs(lon[1] - lon[0]) * across]
    out = []
    for k in KYR:
        ni, nj = distance_transform_edt(~(wet[k] & (moon[k] > 0)), sampling=steps, return_distances=False, return_indices=True)[:, i, j]
        out.append(sea[k][i, j] + POND * SPRING * moon[k][ni, nj])
    return np.stack(out)[:, one.ravel()]
