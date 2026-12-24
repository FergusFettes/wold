"""The sea's level through the last 13,000 years, and how far it backs up the rivers (experiments/peat_sea.yaml).

Mean sea level is Bradley et al. 2011 and the tide Ward et al. 2016, both as PALTIDE has them (CC BY 4.0). River beds are today's."""

from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from ..rivers import RES
from ..sources import Raw

DATA = "paltide/paltide.domain.v2.npz"  # PALTIDE cut to the seas around Britain
KYR = np.arange(14)
SPRING = 1.34  # half a spring tide over the height of the moon's tide
POND = 0.5  # prior: where a fresh river stands at the coast, between mean sea level and high water of springs


class Behind:
    """The river beside each kilometre square of `at` (row, column): its bed `z` (m), the highest bed `sill` between it and the sea, and where it comes
    out. Squares without a river take the nearest."""

    def __init__(self, lines: Path, raw: Raw, at, shape=(1230, 660)):
        with np.load(lines) as r:
            z, down, cell = r["z"].astype(float), r["down"].astype(np.int64), r["cell"]
        side = 1000 // int(RES)  # pixels along a kilometre
        wide = shape[1] * side
        sill, ends = z.copy(), np.where(down < 0, np.arange(len(z)), down)
        while True:  # each pass looks twice as far down
            sill, further = np.maximum(sill, sill[ends]), ends[ends]
            if np.array_equal(further, ends):
                break
            ends = further
        square = cell // wide // side * shape[1] + cell % wide // side
        order = np.lexsort((z, sill, square))
        squares, first = np.unique(square[order], return_index=True)
        beside = np.full(shape[0] * shape[1], -1)
        beside[squares] = order[first]
        beside = beside.reshape(shape)
        i, j = distance_transform_edt(beside < 0, return_distances=False, return_indices=True)[:, at[:, 0], at[:, 1]]
        c = beside[i, j]
        self.z, self.sill = z[c], sill[c]
        out = cell[ends[c]]
        self.x, self.y = (out % wide + 0.5) * RES, shape[0] * 1000 - (out // wide + 0.5) * RES
        self.levels = levels(raw, self.x, self.y)

    def __call__(self, age: float) -> np.ndarray:
        """How far (m) the sea holds each river up over its bed; 0 where it does not reach."""
        a = min(max(age / 1000, 0), KYR[-1])
        k = min(int(a), KYR[-1] - 1)
        now = self.levels[k] + (a - k) * (self.levels[k + 1] - self.levels[k])
        return np.where(now > self.sill, now - self.z, 0.0)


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
