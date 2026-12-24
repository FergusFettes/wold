"""How much of the ground has its winter rain held up by a tight subsoil, near enough to the surface to soften it under trees (experiments/winter_held.yaml)."""

from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

from ..sources.ground import DRIFT_FLOW, DRIFT_UNITS, ROCK_UNITS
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
SHUT = ("glaciolacustrine", "lacustrine", "marine_estuarine", "peat")  # let down less than any winter's rain


def held_up(drift: ArrayLike, rock: ArrayLike, pr: ArrayLike, pet: ArrayLike) -> np.ndarray:
    """The share, 0 to 1, of each place's ground that a tight subsoil keeps wet in winter: the part of the conductivities measured in its drift, or in its rock where no drift is mapped,
    that are under the spare rain of December to March. `drift` and `rock`: a store's `drift_unit` and `rock_unit`, NaN where unmapped; `pr`, `pet`: (..., 12), mm a month.
    For ground off bogs, floodplains and riverbanks, whose water the engine tells. nan where neither drift nor rock is known, or no climate.
    A map of tight ground, not of wet winters: with one rain everywhere it finds gleyed pits as well, so it must not be read as telling wet times or places from dry. A low estimate: 0.20 of ground, where
    0.42 of pits in England and Wales are gleyed. Scotland is not judged, and plain till stands on 13 tests in Morayshire."""
    drift, rock = (np.array(names)[np.nan_to_num(np.asarray(v, float)).astype(int)] for names, v in ((DRIFT_UNITS, drift), (ROCK_UNITS, rock)))
    unit = np.where(drift == "none_mapped", rock, drift)
    spare = (np.asarray(pr, float) - np.asarray(pet, float))[..., WINTER].sum(-1) / (DAYS * len(WINTER)) / 1000
    out = (np.isin(unit, SHUT) & (spare > 0)).astype(float)
    for k, (low, middle, high) in LETS_DOWN.items():
        on = (unit == k) & (spare > 0)
        out[on] = [NormalDist(np.log(middle), np.log(high / low) / 2 / QUARTER).cdf(v) for v in np.log(spare[on])]
    return np.where(np.isfinite(spare) & (unit != "unknown"), out, np.nan)
