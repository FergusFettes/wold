"""How deep a tree roots: the least of what its species does, the soil above rock or a hard layer, and the summer
water table. wold supplies the soil and the water; the species depth comes from the plant model."""

from __future__ import annotations

import numpy as np


def rooting_depth(species_m, soil_m=np.inf, water_m=np.inf):
    """Metres. Missing limits (NaN) do not bind."""
    limits = [np.asarray(x, float) for x in (species_m, soil_m, water_m)]
    return np.fmin(np.fmin(limits[0], limits[1]), limits[2])
