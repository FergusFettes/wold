"""How many days a river stands over its bank in one year against another."""

from __future__ import annotations

import numpy as np

from .params import VALUE


def flood_years(winter, axis: int = -1) -> np.ndarray:
    """Each year's flood days over the mean of all years, from the river's flow in October to March of each: the cube of the flow,
    set so that the mean is 1. Fitted to 3,791 years at 139 English gauges (experiments/floods_years.py)."""
    f = np.maximum(np.asarray(winter, float), 0.0) ** VALUE["flood_power"]
    mean = f.mean(axis, keepdims=True)
    return np.divide(f, mean, out=np.ones_like(f), where=mean > 0)
