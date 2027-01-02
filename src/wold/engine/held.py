"""How much of the ground has its winter rain held up by its subsoil, near enough to the surface to soften it under trees (experiments/winter_held.yaml)."""

from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from ..sources.ground import (
    BEDROCK,
    DRIFT_FLOW,
    DRIFT_UNITS,
    ROCK_UNITS,
    SUPERFICIAL,
    bare_chalk,
)
from .params import DAYS

WINTER = [11, 0, 1, 2]
QUARTER = NormalDist().inv_cdf(0.75)
_MUD = (0.003, 0.01, 0.03)
_CLAY = (7.8e-5, 2.0e-4, 3.6e-3)
# m a day down: a quarter, half and three quarters of tests are under these
LETS_DOWN = {k: DRIFT_FLOW[k] for k in ("till", "other_diamicton", "brickearth", "head_colluvium", "alluvium")} | {
    "clayey_till": (1.2e-3, 2.5e-3, 6.8e-3), "mercia_mudstone": _MUD, "mudstone_shale": _MUD, "siltstone_heterolithic": _MUD, "coal_bearing": _MUD,
    "soft_clay": _CLAY, "tertiary_clay": _CLAY,
}
# m a day, the middle of tests in the soil's own subsoil, 0.3 to 1 m down
SUBSOIL = {"till": 0.008, "clayey_till": 0.008, "other_diamicton": 0.008} | dict.fromkeys(("mudstone_shale", "siltstone_heterolithic", "coal_bearing", "mercia_mudstone", "soft_clay", "tertiary_clay"), 0.005)
SPREAD = np.log(0.32 / 0.001) / 4.8  # the lowest and highest of 94 tests lie some 4.8 deviations apart
SHUT = ("glaciolacustrine", "lacustrine", "marine_estuarine", "peat")  # let down less than any winter's rain


def held_up(drift: ArrayLike, rock: ArrayLike, pr: ArrayLike, pet: ArrayLike, subsoil: bool = True, gradient: float = 1.0) -> np.ndarray:
    """The share, 0 to 1, of each place's ground held up by its subsoil in winter: where either its subsoil, or the drift under that, or the rock where no
    drift is mapped, lets down less than the spare rain of December to March, by the spread of conductivities measured in each. Without `subsoil`, by the ground below alone. `gradient` is the pull down on the water as a part of its weight: a
    layer lets down its conductivity times that; 0.5 in a Shropshire till in winter (Cuthbert 2010, p. 267). `drift` and `rock`: a store's `drift_unit` and `rock_unit`, NaN where unmapped; `pr`, `pet`: (..., 12), mm a month.
    For ground off bogs, floodplains and riverbanks, whose water the engine tells. nan where neither drift nor rock is known, or no climate.
    A map of what holds rain up, not of wet winters: it must not be read as telling wet times or places from dry. Scotland is not judged,
    and the lower layer of plain till stands on 13 tests in Morayshire."""
    drift, rock = (np.array(names)[np.nan_to_num(np.asarray(v, float)).astype(int)] for names, v in ((DRIFT_UNITS, drift), (ROCK_UNITS, rock)))
    unit = np.where(drift == "none_mapped", rock, drift)
    spare = (np.asarray(pr, float) - np.asarray(pet, float))[..., WINTER].sum(-1) / (DAYS * len(WINTER)) / 1000
    out = (np.isin(unit, SHUT) & (spare > 0)).astype(float)
    for k, (low, middle, high) in LETS_DOWN.items():
        on = (unit == k) & (spare > 0)
        below = NormalDist(np.log(middle), np.log(high / low) / 2 / QUARTER)
        soil = NormalDist(np.log(SUBSOIL[k]), SPREAD) if subsoil and k in SUBSOIL else None
        out[on] = [1 - (1 - below.cdf(v)) * (1 - (soil.cdf(v) if soil else 0)) for v in np.log(spare[on] / gradient)]
    return np.where(np.isfinite(spare) & (unit != "unknown"), out, np.nan)


# Water held in hill soil over a tight layer guessed from slope, a pan or dense subsoil (GAP 29): the leak as a spread over soils, from where soils are held wet, never from a peat map.
PERCH_DEPTH_M = 0.35  # the layer's depth: middles of 0.30 m (tight layers) and 0.35 (pans) in pits over 200 m (experiments/hill_held.yaml)
PERCH_LEAKS = (0.2, 1.0, 5.0)  # mm a day let down by each part of the ground: the ends and middle already in use for layers (experiments/hill_speed.yaml)
PERCH_MIDDLE = (0.6, 1.0, 1.5)  # mm a day, low, middle and high: the leak at which half of flat hill soil is held wet (experiments/hill_ground.yaml)
PERCH_SPREAD = 1.1  # deviation of the log leak: two soils in three within a third to three times the middle (experiments/hill_ground.yaml)
PERCH_SLOPE = 4.0  # a slope lets go exp(this x tangent) as much: twice at 10 degrees; the map allows 3 to 5 (experiments/hill_ground.yaml)


def perch_shares(tan: ArrayLike, middle: ArrayLike = PERCH_MIDDLE[1]) -> np.ndarray:
    """The tight layer guessed from slope: the share of a place's ground over a layer that lets down each of PERCH_LEAKS, (parts, ...), from its slope alone, rise over run.
    The leak of a soil is log-normal about `middle` mm a day on flat ground, rising with slope: steep soils are freer because fewer of them
    stand on a layer, or the layer leaks more, which no map tells apart. What is left over drains freely, so the shares add to under 1.
    Fitted to where Scotland's hill soils are held wet (gleys and peaty gleyed podzols, squares held back: rain and slope rank them at
    0.69, and the rock or drift under them was not shown to add anything, so no kind of ground is read here. Scotland has next to no chalk: see `lets_through`), with the depth of pans and
    tight layers from pits of England and Wales. Scotland's level held too much ground there by 0.09 to 0.18, so `middle` is carried as
    a band, PERCH_MIDDLE. Off unless a run asks for it. Scotland's peat map is drawn in part from the same soils, so it cannot judge this."""
    leaks = np.array(PERCH_LEAKS)
    edges = np.sqrt(leaks[:-1] * leaks[1:])
    edges = np.r_[edges, leaks[-1] * leaks[-1] / edges[-1]]
    centre = np.log(middle) + PERCH_SLOPE * np.asarray(tan, float)
    cum = ndtr((np.log(edges).reshape(-1, *np.ones(np.ndim(tan), int)) - centre) / PERCH_SPREAD)
    return np.diff(cum, axis=0, prepend=np.zeros_like(cum[:1]))


def lets_through(rock: Sequence[str], cover: Sequence[str]) -> np.ndarray:
    """Which places, by the names of their rock and of the loose deposit over it, have no layer that holds water up: bare chalk, as `sources.ground.bare_chalk`
    has it. Chalk lets water down (experiments/perched_chalk.yaml)."""
    if unknown := set(cover) - set(SUPERFICIAL):
        raise ValueError(f"unknown loose deposit {sorted(unknown)}")
    chalk = np.asarray(rock) == "chalk"
    code = np.array([SUPERFICIAL.index(c) for c in cover])
    return bare_chalk({"bedrock_class": np.where(chalk, BEDROCK.index("chalk"), 0), "superficial_class": code})


def ground_leak(rock: Sequence[str], cover: Sequence[str], middle: float) -> np.ndarray:
    """Trial median leak in mm/day before allowing for slope. Till takes precedence over the rock."""
    drift = np.asarray(cover)
    bare = (drift == "none_mapped") & np.isin(rock, ("limestone", "mudstone_shale"))
    return middle * np.where(drift == "till", 0.5, np.where(bare, 2.0, 1.0))
