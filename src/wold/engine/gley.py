"""Which ground is likely gleyed: wet long enough each year to lose its rust colour. An experiment, off unless asked for: `engine.site` and `exchange.MapGround` read it under gley_rule="likely" (experiments/gley_place.yaml, gley_panel.yaml). Tight ground, and winter's
spare rain over the slope that must shed it, each ranked among all of Britain's mineral ground and the two ranks added. It fell short of its own mark on how much is wet, and misses many wet soils."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from ..sources.climate import USUAL, asked_by
from ..sources.ground import DRIFT_UNITS
from ..store import fetch, load_manifest
from .held import WINTER, held_up

CUT = 1.162
GENTLEST = 0.1
KNOTS = 2000
FORMAT = "wold-gley-ranks/1"
_STORE_FIELDS = ("drift_unit", "rock_unit", "pr", "pet", "part_slope")


def store_slopes(fields: dict) -> np.ndarray:
    """Slopes in degrees from a store's `part_slope` (rise over run), falling back to cell mean `slope` (degrees) where all parts are NaN."""
    if "part_slope" not in fields:
        raise ValueError("likely gleyed ground needs `part_slope`; cut the store with `parts`")
    degrees = np.degrees(np.arctan(np.asarray(fields["part_slope"], float)))
    if "slope" not in fields:
        return degrees
    slope = np.asarray(fields["slope"], float)
    all_nan = ~np.isfinite(degrees).any(-1)
    return np.where(all_nan[..., None], slope[..., None], degrees)


def _require_store_fields(fields: dict, extra: tuple[str, ...] = ()) -> None:
    if missing := [k for k in (*_STORE_FIELDS, *extra) if k not in fields]:
        raise ValueError(f"likely gleyed ground needs {', '.join(missing)}")


def sheds(pr: ArrayLike, pet: ArrayLike, degrees: ArrayLike) -> np.ndarray:
    """The spare rain of December to March, mm, over the slope that sheds it. `pr`, `pet`: (..., 12), mm a month; `degrees`: (...) or (..., steps)."""
    degrees = np.asarray(degrees, float)
    spare = np.maximum(np.nan_to_num((np.asarray(pr, float) - np.asarray(pet, float))[..., WINTER].sum(-1)), 1.0)
    return spare.reshape(spare.shape + (1,) * (degrees.ndim - spare.ndim)) / np.tan(np.radians(np.maximum(degrees, GENTLEST)))


def _among(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a value stands among `values`, 0 to 1, ties at their middle: a line through some KNOTS of them, and through every tie wider than a step."""
    v, n = np.unique(values, return_counts=True)
    top = np.cumsum(n)
    step = top * KNOTS // top[-1]
    new = np.r_[True, step[1:] > step[:-1]]
    keep = new | np.r_[new[1:], True]  # the first over each step, and the last under it
    return v[keep], ((top - n / 2) / top[-1])[keep]


@dataclass(frozen=True)
class GleyRanks:
    """Where `held_up` (kept as `tight`) and shedding stand among the mineral ground of a whole country. A box alone cannot tell it: make it once from a national store (`of`) and keep it (`save`, `read`).
    `cut`: the sum of ranks from which ground counts as wet. The one given belongs to all of Britain, set on the published area of gleys in England and Wales."""

    tight: tuple[np.ndarray, np.ndarray]
    sheds: tuple[np.ndarray, np.ndarray]
    cut: float = CUT

    @classmethod
    def of(cls, drift: ArrayLike, rock: ArrayLike, pr: ArrayLike, pet: ArrayLike, degrees: ArrayLike, land_fraction: ArrayLike, cut: float = CUT) -> GleyRanks:
        """From a national store's `drift_unit`, `rock_unit`, `pr`, `pet` and `land_fraction`, and `degrees`, (rows, columns, steps): slopes at even steps through each square's own 50 m
        ground (experiments/gley_nation.py slopes)."""
        held, degrees = held_up(drift, rock, pr, pet), np.asarray(degrees, float)
        ok = _mineral(drift, held) & np.isfinite(degrees[..., 0]) & (np.nan_to_num(np.asarray(land_fraction, float)) >= 0.5)
        if not ok.any():
            raise ValueError("no mineral ground with a known slope")
        return cls(_among(held[ok]), _among(sheds(np.asarray(pr)[ok], np.asarray(pet)[ok], degrees[ok]).ravel()), cut)

    @classmethod
    def from_fields(cls, fields: dict, cut: float = CUT) -> GleyRanks:
        """Build national ranks from a store's `fields` dict using `part_slope` (with `slope` fallback where all parts are NaN)."""
        _require_store_fields(fields, ("land_fraction",))
        return cls.of(fields["drift_unit"], fields["rock_unit"], fields["pr"], fields["pet"], store_slopes(fields), fields["land_fraction"], cut=cut)

    @classmethod
    def from_store(cls, store: str | Path, profile: str = "open", evaporation: str = USUAL, cut: float = CUT) -> GleyRanks:
        """Build national ranks over a whole store from its `part_slope` (falling back to `slope` where all parts are NaN)."""
        m = load_manifest(store, profile)
        groups = tuple(g for g in ("static", "climate", "parts", "sun") if g in m["groups"])  # `wold sun` lays `pet_sun` in a group of its own
        fields = asked_by(fetch(m["bounds"], profile, store, groups=groups).fields, evaporation)
        return cls.from_fields(fields, cut=cut)

    def score(self, held: ArrayLike, shed: ArrayLike) -> np.ndarray:
        """The two ranks added, 0 to 2, from what `held_up` and `sheds` give."""
        return np.interp(np.asarray(held, float), *self.tight) + np.interp(np.asarray(shed, float), *self.sheds)

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            np.savez_compressed(f, format=np.array(FORMAT), tight=np.stack(self.tight), sheds=np.stack(self.sheds), cut=self.cut)

    @classmethod
    def read(cls, path: str | Path) -> GleyRanks:
        with np.load(path) as z:
            if "format" not in z or str(z["format"]) != FORMAT:
                raise ValueError(f"{path}: not ranks as this wold keeps them")
            return cls(tuple(z["tight"]), tuple(z["sheds"]), float(z["cut"]))


def _mineral(drift: ArrayLike, held: np.ndarray) -> np.ndarray:
    return np.isfinite(held) & (np.nan_to_num(np.asarray(drift, float)) != DRIFT_UNITS.index("peat"))


def likely_gleyed(ranks: GleyRanks, drift: ArrayLike, rock: ArrayLike, pr: ArrayLike, pet: ArrayLike, degrees: ArrayLike) -> np.ndarray:
    """The share, 0 to 1, of each place's ground that is likely gleyed. An opt-in rule, off by default: it fell short of its own mark on how much is wet, misses many wet soils, and changes no water in wold.
    `drift`, `rock`, `pr`, `pet` as a store has them; `degrees`: slopes of the place's ground, (...) or (..., steps), each over some 200 m (or `part_slope` fifths). The mean slope of a 1 km cell hides its flats and does worse.
    nan on peat, on unknown ground and where no slope is known."""
    held, degrees = held_up(drift, rock, pr, pet), np.asarray(degrees, float)
    if degrees.ndim == held.ndim:
        degrees = degrees[..., None]
    if degrees.shape[:-1] != held.shape:
        raise ValueError(f"slopes of {degrees.shape} for places of {held.shape}")
    known = np.isfinite(degrees)
    wet = (ranks.score(np.nan_to_num(held)[..., None], sheds(pr, pet, np.nan_to_num(degrees))) >= ranks.cut) & known
    return np.where(_mineral(drift, held) & known.any(-1), wet.sum(-1) / np.maximum(known.sum(-1), 1), np.nan)


def store_gleyed(ranks: GleyRanks, fields: dict) -> np.ndarray:
    """Likely gleyed share from a store's `fields` dict using `part_slope` (with `slope` fallback where all parts are NaN)."""
    _require_store_fields(fields)
    return likely_gleyed(ranks, fields["drift_unit"], fields["rock_unit"], fields["pr"], fields["pet"], store_slopes(fields))
