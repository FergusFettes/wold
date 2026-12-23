"""How many days a river stands over its bank in one year against another."""

from __future__ import annotations

from dataclasses import replace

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
    `flood_years`. Of that October to March have `flood_winter`; within either half a month counts by the same power of its flow. `flow` runs
    January to December, but a year here starts in October, so that no winter is cut in two; the last autumn goes with the first January."""
    f = np.maximum(np.asarray(flow, float), 0.0)
    f = np.moveaxis(np.concatenate([np.roll(f[..., 9:], 1, 0), f[..., :9]], -1), -1, 0)
    cold = np.arange(12) < 6
    year, out = flood_years(f[cold].sum(0), 0), np.zeros_like(f)
    for on, part in ((cold, VALUE["flood_winter"]), (~cold, 1 - VALUE["flood_winter"])):
        w = f[on] ** VALUE["flood_power"]
        total = w.sum(0)
        out[on] = part * year * np.divide(w, total, out=np.full_like(w, 1 / on.sum()), where=total > 0)
    out = np.moveaxis(out, 0, -1)
    return np.concatenate([out[..., 3:], np.roll(out[..., :3], -1, 0)], -1)


def river(places, weather) -> np.ndarray:
    """What a place's own ground sends the river, mm, (years, places, 12), under grass, the recorded years run in order."""
    from .core import DRY_GROUND, Engine
    from .weather import Weather

    e, r = Engine(replace(places, near=None), ["detailed"], ["simple"], ["off"], cover="grass", bog=False, **DRY_GROUND), weather.record
    plain = Weather(weather.tas, weather.pr, weather.pet, r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    out = np.zeros((len(r.years), len(places.names), 12))
    for y in range(-1, len(r.years)):  # the first year twice, to settle
        c = plain.year(max(y, 0))
        for m in range(12):
            before = e.books[0, :, 3].copy()
            e.month(*(c[k][..., m] for k in ("tas", "pr", "pet")))
            if y >= 0:
                out[y, :, m] = e.books[0, :, 3] - before
    return out
