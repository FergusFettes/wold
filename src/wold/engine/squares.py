"""Fine cells worked as square kilometres. Ground water passes between the kinds of ground of one square and not from place to place, so cells much under
SQUARE_M lose what their neighbours would send them (experiments/cell_rivers.yaml). Their water is worked by the square and laid back on them."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

import numpy as np
from numpy.typing import ArrayLike

from .core import FLOODED, Places, _local_length, _look
from .params import SQUARE_M

PEATS = ("bog", "fen")
FLOOR = ("base", "perch")  # depths that are 0 where there is none, each with what hangs on it
HANGS = {"held_yield": "base", "seep_days": "base", "loose": "base", "feed": "base", "through": "base", "perch_leak": "perch"}


@dataclass
class Squares:
    """`places`: the squares, for an `Engine`; where bog or fen covers part of a square, that part has kinds of ground of its own, `lower_slope, bog`. `rows`, `columns` and `bounds`: where they lie, as `limits` wants them with cells of SQUARE_M."""

    places: Places
    rows: np.ndarray
    columns: np.ndarray
    bounds: list[float]
    of: np.ndarray  # (cells,), the square of each cell
    land: np.ndarray  # (cells,), each cell's part of its square's land
    ground: np.ndarray  # (cells, habitats), each cell's part of its square's ground of each kind
    kind: np.ndarray  # (cells, habitats), which of the squares' habitats that ground is

    def climate(self, v: ArrayLike) -> np.ndarray:
        """(cells, ...) as the squares have it, the mean over their land."""
        v = np.asarray(v, float)
        out = np.zeros((len(self.places.names), *v.shape[1:]))
        np.add.at(out, self.of, v * self.land.reshape(-1, *[1] * (v.ndim - 1)))
        return out

    def cover(self, v: ArrayLike) -> np.ndarray:
        """(..., cells, habitats) as the squares have it: the mean over the ground of each kind, for `Engine.accept`."""
        v = np.asarray(v, float) * self.ground
        out = np.zeros((*self.places.area.shape, *v.shape[:-2]))
        np.add.at(out, (self.of[:, None], self.kind), np.moveaxis(v, (-2, -1), (0, 1)))
        return np.moveaxis(out, (0, 1), (-2, -1))

    def lay(self, v: ArrayLike) -> np.ndarray:
        """What `Engine` gives, (runs, squares, habitats, ...), on the cells and their own habitats: every cell of a square has the water its kind of ground has there; nan
        where it has none of that kind. Weighed by ground, the cells add up to the square."""
        v = np.asarray(v, float)[:, self.of[:, None], self.kind]
        return np.where((self.ground > 0).reshape(1, *self.ground.shape, *[1] * (v.ndim - 3)), v, np.nan)


def squares(places: Places, land: ArrayLike, bounds: Sequence[float], res: float, rows: ArrayLike, columns: ArrayLike) -> Squares:
    """The cells of one box put together. `places` is what `read_cells` gave for `rows` and `columns`, which count cells of `res` metres from the north-west
    corner of `bounds`; `land` is the share of each cell that is land. Ground is the mean by area, soils the commonest. Bog and fen that cover part of a square are ground of their
    own; riverbank and floodplain stay whole, and are peat if most of them is. A floor or tight layer is there if most of the ground has one, at its mean depth where it is. A cell with no
    `to_channel` takes the mean of the others of its square. Where only some cells specify drainage length or conductivity, the rest contribute twice their channel distance or their texture conductivity.
    With no overrides the engine uses the square's own defaults. A square that the box cuts through is worked as the part inside."""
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
    n, H = len(at), len(places.habitats)
    ground = places.area * land[:, None]
    peat = {k: np.zeros(ground.shape, bool) if getattr(places, k) is None else np.broadcast_to(np.reshape(getattr(places, k), (len(of), -1)), ground.shape).astype(bool) for k in PEATS}
    column, names, own = np.broadcast_to(np.arange(H), ground.shape).copy(), list(places.habitats), ~np.isin(places.habitats, FLOODED)
    for k in PEATS:
        part = [np.bincount(of, (ground * own * w).sum(1), n) for w in (peat[k], ~peat[k])]
        mixed = ((part[0] > 0) & (part[1] > 0))[of]
        if mixed.any():
            column = np.where(mixed[:, None] & own & peat[k], np.arange(H) + len(names), column)
            names += [f"{h}, {k}" for h in places.habitats]
    shape, where = (n, len(names)), of[:, None] * len(names) + column
    land_of, ground_of = np.bincount(of, land, n), np.bincount(where.ravel(), ground.ravel(), math.prod(shape))
    by_land, by_ground = land / land_of[of], ground / np.maximum(ground_of[where], 1e-30)
    cells = np.bincount(where.ravel(), minlength=math.prod(shape))
    kind = np.where(ground_of[where] > 0, by_ground, 1 / cells[where])  # ground that a square has none of keeps a value, never used

    def total(v, w):
        """Values of cells by weight, added up by square, or by square and habitat; what weighs nothing does not count."""
        to, m = (of, (n,)) if v.ndim == 1 else (where.ravel(), shape)
        return np.bincount(to, np.where(w > 0, np.where(w > 0, v, 0) * w, 0).ravel(), math.prod(m)).reshape(m)

    def mean(v, w):
        over = total(np.ones(v.shape), w)
        return np.where(over > 0, total(v, w) / np.where(over > 0, over, 1), np.nan)

    def most(v, w):
        kinds = np.unique(v)
        return kinds[np.stack([total((v == k).astype(float), w) for k in kinds]).argmax(0)]

    new = {}
    for f in fields(Places):
        v = getattr(places, f.name)
        if f.name in ("names", "habitats", "area") or v is None:
            continue
        v = np.asarray(v)
        if v.shape not in (land.shape, ground.shape):
            raise ValueError(f"{f.name} must be one value a place, or one a place and habitat")
        w = by_land if v.ndim == 1 else kind
        if f.name in ("slab_length", "slope_length", "slab_k"):
            if f.name != "slab_k":
                v = _local_length(places, f.name)
                distance = np.full(land.shape, np.nan)
                if places.to_channel is not None:
                    distance = np.asarray(places.to_channel, float)
                    if not np.isfinite(distance).all():
                        average = mean(distance, by_land * np.isfinite(distance))
                        distance = np.where(np.isfinite(distance), distance, average[of])
                fallback = 2 * np.where(distance <= 0, 1.0, distance)[:, None]
                if f.name == "slope_length" and places.slab_length is not None:
                    slab = _local_length(places)
                    fallback = np.where(np.isnan(slab), fallback, slab)
            else:
                if v.shape != ground.shape or np.any(np.isfinite(v) & (v <= 0)):
                    raise ValueError("`slab_k` needs a positive conductivity per place and habitat where given")
                fallback = _look(places.texture, (2,))[..., 0] / 1000
            given = np.isfinite(v)
            new[f.name] = np.where(total(given, kind) > 0, mean(np.where(given, v, fallback), kind), np.nan)
        elif f.name in PEATS:
            new[f.name] = total(peat[f.name].astype(float), kind) > 0.5
        elif v.dtype.kind in "OUS":
            new[f.name] = most(v, w)
        elif v.dtype == bool:
            new[f.name] = total(v.astype(float), w) > 0.5
        elif v.ndim == 1:
            new[f.name] = mean(v, w * np.isfinite(v))
        elif f.name in FLOOR or f.name in HANGS:
            on = getattr(places, HANGS.get(f.name, f.name))
            on = np.ones(v.shape, bool) if on is None else np.asarray(on) > 0
            there = total(on.astype(float), kind) > 0.5
            new[f.name] = np.where(there, mean(v, w * on), 1.0 if f.name in ("held_yield", "seep_days") else 0.0)
        else:
            new[f.name] = np.nan_to_num(mean(v, w * np.isfinite(v)))
    if "rock" in new:
        new["rock"] = [str(k) for k in new["rock"]]
    if "texture" in new:  # habitats that no cell of a square has
        new["texture"] = np.where(cells.reshape(shape) > 0, new["texture"], new["texture"][:, np.arange(shape[1]) % H])
    whole = replace(places, names=[f"{i}_{j}" for i, j in zip(*np.divmod(at, across), strict=True)], habitats=names, area=ground_of.reshape(shape) / land_of[:, None], **new)
    return Squares(whole, *np.divmod(at, across), out, of, by_land, by_ground, column)
