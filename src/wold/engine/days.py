"""The days inside a recorded month: one hidden run of wetness a seed, which each place cuts by its own month's rain.

A month's rain says most of how many of its days are wet, on hills and low ground and in every season alike. So a day is wet
where the hidden wetness stands over a level set by the place's monthly rain, and the further over, the more falls: wet days
come together, the heavy ones in the midst of them, and dry months have long dry spells. Amounts are then scaled, so the
month's total stays as it was. Fitted on open hill stations (experiments/drawn_days.yaml)."""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from scipy.special import ndtri

# How like the next day's wetness is, in passing weather and in settled spells, and the settled spells' share of the variance.
WET_MEMORY = (0.42, 0.87)
WET_SETTLED = 0.19
WET_DAYS = (0.50, 0.61)  # a and b in: share of days with rain = 1 - exp(-a (mm a day)^b)
WET_POWER = 1.9  # a day's rain goes as its wetness over the level, to this power
# Likeness of wetness and warmth within a month: its mean over the year, its swing, and how many months before mid January it is highest.
WET_WARM = (0.07, 0.36, 0.5)
BACK_DAYS = 88  # days of the past that count. What is older weighs under 1e-5, and three months always hold them


def _innovations(seed: int, month: int, n: int) -> np.ndarray:
    """(2, n) for model month `month`, which may be one of the three before the first. A stream of its own, apart from the temperature's."""
    return np.random.default_rng([seed, 1, month + 3]).normal(size=(2, n))


def _weights() -> np.ndarray:
    """(2, BACK_DAYS + 1): what each of the last days counts, today first. Both kinds of weather together have a variance of 1."""
    r = np.array(WET_MEMORY)[:, None]
    w = r ** np.arange(BACK_DAYS + 1) * np.sqrt(np.array([1 - WET_SETTLED, WET_SETTLED]))[:, None]
    return w * np.sqrt(1 - r**2)


def wetness(seed: int, month: int, lengths: list[int], noise: np.ndarray) -> np.ndarray:
    """Hidden wetness of each day of one model month, standard normal. `lengths` are the days of the three months before and of this one, and `noise`
    the month's daily warmth. Made from the days before afresh each time, so nothing need be saved for a restart."""
    e = np.concatenate([_innovations(seed, month - 3 + i, n) for i, n in enumerate(lengths)], 1)[:, -(BACK_DAYS + lengths[-1]):]
    x = sum(np.convolve(a, w, "valid") for a, w in zip(e, _weights(), strict=True))
    mean, swing, early = WET_WARM
    r = mean + swing * math.cos(2 * math.pi * (month % 12 + early) / 12)
    return r * noise + math.sqrt(1 - r * r) * x


def wet_level(pr: np.ndarray, days: np.ndarray) -> np.ndarray:
    """What is added to the hidden wetness, so that days over nought are wet: from rain `pr` in mm a month (..., months)."""
    a, b = WET_DAYS
    return ndtri(-np.expm1(-a * (np.maximum(pr, 0.0) / days) ** b))


@nb.njit(cache=True)
def shares(wet, level, n, out, power=WET_POWER):
    """Each of a month's `n` days' share of its rain, into `out`. Where no day is over the level, the wettest has it all."""
    total, best = 0.0, 0
    for d in range(n):
        over = wet[d] + level
        out[d] = over**power if over > 0 else 0.0
        total += out[d]
        if wet[d] > wet[best]:
            best = d
    if total > 0:
        for d in range(n):
            out[d] /= total
    else:
        out[best] = 1.0


@nb.njit(parallel=True, cache=True)
def all_shares(wet, level, days):
    """`shares` for (places, months): (places, months, 31), nothing after a month's last day."""
    places, months = level.shape
    out = np.zeros((places, months, wet.shape[1]))
    for j in nb.prange(places):
        for m in range(months):
            shares(wet[m], level[j, m], days[m], out[j, m])
    return out
