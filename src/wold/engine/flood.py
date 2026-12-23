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


def flood_months(flow) -> np.ndarray:
    """Flood days of each month over a mean year's, (years, ..., 12), from the river's flow by month, the same shape. A year has its share by
    `flood_years`. Of that October to March have `flood_winter`; within either half a month counts by the same power of its flow."""
    f = np.moveaxis(np.maximum(np.asarray(flow, float), 0.0), -1, 0)
    cold = np.isin(np.arange(12), (0, 1, 2, 9, 10, 11))
    year, out = flood_years(f[cold].sum(0), 0), np.zeros_like(f)
    for on, part in ((cold, VALUE["flood_winter"]), (~cold, 1 - VALUE["flood_winter"])):
        w = f[on] ** VALUE["flood_power"]
        total = w.sum(0)
        out[on] = part * year * np.divide(w, total, out=np.full_like(w, 1 / on.sum()), where=total > 0)
    return np.moveaxis(out, 0, -1)
