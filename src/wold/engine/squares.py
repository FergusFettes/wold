"""Fine cells worked as square kilometres. Ground water passes between the kinds of ground of one square and not from place to place, so cells much under
SQUARE_M lose what their neighbours would send them (experiments/cell_rivers.yaml). Their water is worked by the square and laid back on them."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

import numpy as np
from numpy.typing import ArrayLike

from .core import Places
from .params import SQUARE_M


@dataclass
class Squares:
    """`places`: the squares, for an `Engine`. `rows`, `columns` and `bounds`: where they lie, as `limits` wants them with cells of SQUARE_M."""

    places: Places
    rows: np.ndarray
    columns: np.ndarray
    bounds: list[float]
    of: np.ndarray  # (cells,), the square of each cell
    land: np.ndarray  # (cells,), each cell's part of its square's land
    ground: np.ndarray  # (cells, habitats), each cell's part of its square's ground of each kind

    def _sum(self, v: np.ndarray, axis: int) -> np.ndarray:
        out = np.zeros((*v.shape[:axis], len(self.places.names), *v.shape[axis + 1 :]))
        np.add.at(np.moveaxis(out, axis, 0), self.of, np.moveaxis(v, axis, 0))
        return out

    def climate(self, v: ArrayLike) -> np.ndarray:
        """(cells, ...) as the squares have it, the mean over their land."""
        v = np.asarray(v, float)
        return self._sum(v * self.land.reshape(-1, *[1] * (v.ndim - 1)), 0)

    def cover(self, v: ArrayLike) -> np.ndarray:
        """(..., cells, habitats) as the squares have it: the mean over the ground of each kind, for `Engine.accept`."""
        return self._sum(np.asarray(v, float) * self.ground, np.ndim(v) - 2)

    def lay(self, v: ArrayLike) -> np.ndarray:
        """What `Engine` gives, (runs, squares, habitats, ...), on the cells: every cell of a square has the water its kind of ground has there; nan where it has none of
        that kind. Weighed by ground, the cells add up to the square."""
        v = np.asarray(v, float)[:, self.of]
        return np.where((self.ground > 0).reshape(1, *self.ground.shape, *[1] * (v.ndim - 3)), v, np.nan)


def squares(places: Places, land: ArrayLike, bounds: Sequence[float], res: float, rows: ArrayLike, columns: ArrayLike) -> Squares:
    """The cells of one box put together. `places` is what `read_cells` gave for `rows` and `columns`, which count cells of `res` metres from the north-west
    corner of `bounds`; `land` is the share of each cell that is land. Ground is the mean by area, soils the commonest, and a square is bog or fen if most of its land is. A
    square that the box cuts through is worked as the part inside."""
    if SQUARE_M % res:
        raise ValueError(f"cells must fit in {SQUARE_M} m, not {res}")
    land = np.asarray(land, float)
    if not (land > 0).all():
        raise ValueError("every cell must have land")
    out = [math.floor(v / SQUARE_M) * SQUARE_M for v in bounds[:2]] + [math.ceil(v / SQUARE_M) * SQUARE_M for v in bounds[2:]]
    r = ((out[3] - bounds[3] + (np.asarray(rows) + 0.5) * res) // SQUARE_M).astype(int)
    c = ((bounds[0] - out[0] + (np.asarray(columns) + 0.5) * res) // SQUARE_M).astype(int)
    across = round((out[2] - out[0]) / SQUARE_M)
    at, of = np.unique(r * across + c, return_inverse=True)
    n = len(at)
    total = lambda w: np.stack([np.bincount(of, x, n) for x in np.reshape(w, (len(of), -1)).T], 1)  # noqa: E731
    by_land = land / total(land)[of, 0]
    ground = places.area * land[:, None]
    by_ground = ground / np.maximum(total(ground)[of], 1e-30)
    kind = np.where(total(ground)[of] > 0, by_ground, by_land[:, None])  # ground that a square has none of keeps a value, never used

    def most(v, w):
        names, k = np.unique(v, return_inverse=True)
        return names[np.stack([np.bincount(of, w * (k == i), n) for i in range(len(names))]).argmax(0)]

    new = {}
    for f in fields(Places):
        v = getattr(places, f.name)
        if f.name in ("names", "habitats", "area") or v is None:
            continue
        v = np.asarray(v)
        if v.shape not in (land.shape, ground.shape):
            raise ValueError(f"{f.name} must be one value a place, or one a place and habitat")
        w = by_land if v.ndim == 1 else kind
        if v.ndim == 2 and v.dtype.kind == "f":
            v = np.where(ground > 0, v, np.nan_to_num(v))
        if v.dtype.kind in "OUS":
            new[f.name] = most(v, w) if v.ndim == 1 else np.stack([most(v[:, h], w[:, h]) for h in range(v.shape[1])], 1)
        elif v.dtype == bool:
            new[f.name] = (total(v * w) > 0.5).reshape(n, *v.shape[1:])
        elif f.name == "sea":  # the tide reaches a square that it reaches a part of
            wet = np.isfinite(v) * w
            new[f.name] = np.where(total(wet)[:, 0] > 0, total(np.nan_to_num(v) * wet)[:, 0] / np.maximum(total(wet)[:, 0], 1e-30), np.nan)
        else:
            new[f.name] = total(v * w).reshape(n, *v.shape[1:])
    if "rock" in new:
        new["rock"] = [str(k) for k in new["rock"]]
    whole = replace(places, names=[f"{i}_{j}" for i, j in zip(*np.divmod(at, across), strict=True)], area=total(ground) / total(land), **new)
    return Squares(whole, *np.divmod(at, across), out, of, by_land, by_ground)
