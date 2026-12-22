"""Weather: the average year repeated (`off`), or recorded years drawn again (`simple`). `heat` and `water`
draw the same years but let only temperature, or only rain and potential evaporation, depart.

A drawn year keeps its twelve months together and is the same year at every place. The record gives
only departures: added for temperature, multiplied for rain and potential evaporation. Each calendar
month's trend is removed and its departures average exactly nothing, so variability does not move
the mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _trend(x: np.ndarray) -> np.ndarray:
    t = np.arange(len(x)) - (len(x) - 1) / 2
    return x.mean(0) + np.tensordot(t, x, 1) / (t @ t) * t.reshape(-1, *[1] * (x.ndim - 1))


LEVELS = {"off": (), "simple": ("tas", "pr", "pet"), "heat": ("tas",), "water": ("pr", "pet")}


@dataclass
class Record:
    """Departures from the average year: (years, places, 12)."""

    years: np.ndarray
    tas: np.ndarray  # degC, added
    pr: np.ndarray  # multiplied
    pet: np.ndarray  # multiplied

    @classmethod
    def of(cls, series: list[dict]) -> Record:
        """From one dict a place with 'years', 'tas', 'pr' and 'pet' (years, 12)."""
        years = series[0]["years"]
        if any(not np.array_equal(s["years"], years) for s in series):
            raise ValueError("places must share the record's years")
        x = {k: np.stack([s[k] for s in series], 1).astype(float) for k in ("tas", "pr", "pet")}
        for k, v in x.items():
            if not np.isfinite(v).all():
                raise ValueError(f"the record has gaps in {k}")
        ratio = {k: x[k] / np.maximum(_trend(x[k]), 1e-3) for k in ("pr", "pet")}
        return cls(np.asarray(years), x["tas"] - _trend(x["tas"]), *(ratio[k] / ratio[k].mean(0) for k in ("pr", "pet")))


def draw(seed: int, n: int, years: int, block: int = 1) -> np.ndarray:
    """Which recorded year each of `years` model years is. The record is cut into runs of `block` years,
    dealt out in random order, all of them before any comes again; so every recorded year is used
    equally often. The cuts start at a new year in each deal."""
    out, k = [], 0
    while sum(map(len, out)) < years:
        rng = np.random.default_rng([seed, k])
        ring = np.roll(np.arange(n), -int(rng.integers(n)))
        runs = [ring[i:i + block] for i in range(0, n, block)]
        out += [runs[i] for i in rng.permutation(len(runs))]
        k += 1
    return np.concatenate(out)[:years]


@dataclass
class Weather:
    """The climate of each run and place. `tas`, `pr`, `pet` are average years (places, 12). `level` names
    each run's level; `picks` (sequences, years) says which recorded year it is, and `sequence` which of
    them a run follows."""

    tas: np.ndarray
    pr: np.ndarray
    pet: np.ndarray
    record: Record
    picks: np.ndarray
    sequence: np.ndarray
    level: list[str]

    def __post_init__(self):
        self._on = {k: np.array([k in LEVELS[v] for v in self.level]) for k in ("tas", "pr", "pet")}

    def year(self, y: int) -> dict[str, np.ndarray]:
        """(runs, places, 12) each."""
        out, rec = {}, self.picks[self.sequence, y]
        for k, on in self._on.items():
            out[k] = np.repeat(getattr(self, k)[None], len(on), 0).astype(float)
            d = getattr(self.record, k)[rec[on]]
            out[k][on] = out[k][on] + d if k == "tas" else out[k][on] * d
        return out


def spells(bad: np.ndarray) -> np.ndarray:
    """Lengths of the runs of True in a series."""
    b = np.r_[False, bad, False].astype(int)
    d = np.diff(b)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
