"""Weather: the average year repeated (`off`), or recorded years drawn again (`simple`). `heat` and `water`
draw the same years but let only temperature, or only rain and potential evaporation, depart.

A drawn year keeps its twelve months together and is the same year at every place. The record gives
only departures: added for temperature, multiplied for rain and potential evaporation. Each calendar
month's trend is removed and its departures average exactly nothing, so variability does not move
the mean.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


def _trend(x: np.ndarray) -> np.ndarray:
    t = np.arange(len(x)) - (len(x) - 1) / 2
    return x.mean(0) + np.tensordot(t, x, 1) / (t @ t) * t.reshape(-1, *[1] * (x.ndim - 1))


LEVELS = {"off": (), "simple": ("tas", "pr", "pet", "tmax"), "heat": ("tas", "tmax"), "water": ("pr", "pet")}
ADDED = ("tas", "tmax")


@dataclass
class Record:
    """Departures from the average year: (years, places, 12)."""

    years: np.ndarray
    tas: np.ndarray  # degC, added
    pr: np.ndarray  # multiplied
    pet: np.ndarray  # multiplied
    tmax: np.ndarray | None = None  # degC, added: monthly mean of the daily maximum

    @classmethod
    def of(cls, series: list[dict]) -> Record:
        """From one dict a place with 'years', 'tas', 'pr', 'pet' and perhaps 'tmax' (years, 12)."""
        years = series[0]["years"]
        if any(not np.array_equal(s["years"], years) for s in series):
            raise ValueError("places must share the record's years")
        x = {k: np.stack([s[k] for s in series], 1).astype(float) for k in ("tas", "pr", "pet", "tmax") if k in series[0]}
        for k, v in x.items():
            if not np.isfinite(v).all():
                raise ValueError(f"the record has gaps in {k}")
        ratio = {k: x[k] / np.maximum(_trend(x[k]), 1e-3) for k in ("pr", "pet")}
        return cls(np.asarray(years), x["tas"] - _trend(x["tas"]), *(ratio[k] / ratio[k].mean(0) for k in ("pr", "pet")),
                   x["tmax"] - _trend(x["tmax"]) if "tmax" in x else None)


# What rain's departures are multiplied by, April to September and October to March, so that a square's rain swings as a gauge's does.
RAIN_SWING = (1.27, 1.23)
RUN_OF_YEARS = 5  # recorded years dealt together, so that cold years come in runs as they do (checks/c5_2_runs.py)


def swing(record: Record, by: tuple[float, float] = RAIN_SWING) -> Record:
    """The record with its rain's departures stretched, no month under zero, and each calendar month's mean kept."""
    k = np.where((np.arange(12) >= 3) & (np.arange(12) < 9), *by)
    pr = np.maximum(1 + (record.pr - 1) * k, 0.0)
    return replace(record, pr=pr * record.pr.mean(0) / pr.mean(0))


def draw(seed: int, n: int, years: int, block: int = RUN_OF_YEARS) -> np.ndarray:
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


# Tail shapes tried for rain and for warmth (generalised extreme value, positive for a long tail), and the share of years stretched. Priors.
TAIL_SHAPES = {"low": (-0.2, -0.2), "working": (-0.1, -0.1), "high": (0.0, 0.0)}
TAIL_SHARE = 0.05


def severity(record: Record) -> dict[str, np.ndarray]:
    """How bad each recorded year is in five ways, the mean of all places, larger for worse, zero on average."""
    rain, warm = record.pr.mean(1), record.tas.mean(1)
    winter, half = [0, 1, 11], [0, 1, 2, 9, 10, 11]
    out = {"dry summer": -rain[:, 3:9].mean(1), "wet winter": rain[:, half].mean(1), "dry winter": -rain[:, half].mean(1),
           "hot summer": warm[:, 5:8].mean(1), "cold winter": -warm[:, winter].mean(1)}
    return {k: v - v.mean() for k, v in out.items()}


def _curve(x: np.ndarray, shape: float):
    """Quantiles of the generalised extreme value curve of this shape with the L-moments of `x`."""
    x, n = np.sort(x), len(x)
    spread = 2 * (np.arange(n) * x).sum() / (n * (n - 1)) - x.mean()
    if abs(shape) < 1e-6:
        scale = spread / math.log(2)
        return lambda p: x.mean() - 0.5772156649 * scale - scale * np.log(-np.log(p))
    g = math.gamma(1 - shape)
    scale = spread * shape / (g * (2**shape - 1))
    return lambda p: x.mean() + scale * ((-np.log(p)) ** -shape - g) / shape


def stretch(record: Record, picks: np.ndarray, shapes: tuple[float, float], seed: int = 0) -> np.ndarray:
    """What each dealt year's departures are multiplied by, the shape of `picks`. A year among the worst twentieth in any of five ways is
    dealt stronger or milder: its rank covers 1/n of the curve fitted to that way of being bad, and each deal falls somewhere in it. The
    factor averages 1 over that stretch, so the average year stays. All of a year's weather is stretched by the one factor."""
    bad, n = severity(record), len(record.years)
    rank = {k: np.argsort(np.argsort(v)) for k, v in bad.items()}
    worst = np.array(list(rank)).take(np.argmax(np.stack(list(rank.values())), 0))
    grid = (np.arange(2000) + 0.5) / 2000
    u = np.stack([np.random.default_rng([seed, 7, i]).random(picks.shape[1]) for i in range(len(picks))])
    out = np.ones(picks.shape)
    for year in range(n):
        k = worst[year]
        r = rank[k][year]
        if r < n - round(TAIL_SHARE * n):
            continue
        q = _curve(bad[k], shapes[k in ("hot summer", "cold winter")])
        mean = q((r + grid) / n).mean()
        at = picks == year
        out[at] = np.maximum(q((r + u[at]) / n) / mean, 0.0)
    return out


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
    tmax: np.ndarray | None = None  # given only if wanted; its departures are of the same years
    stretch: np.ndarray | None = None  # the shape of `picks`: what each dealt year's departures are multiplied by; all 1 if not given
    drift: dict[str, np.ndarray] | None = None  # by field, a shift of the mean in each model year: degC added, or a share multiplied; none if not given

    def __post_init__(self):
        self._on = {k: np.array([k in LEVELS[v] for v in self.level]) for k in ("tas", "pr", "pet", "tmax") if getattr(self, k) is not None}
        if self.tmax is not None and self.record.tmax is None:
            raise ValueError("the record has no tmax")

    def year(self, y: int) -> dict[str, np.ndarray]:
        """(runs, places, 12) each."""
        out, rec = {}, self.picks[self.sequence, y]
        for k, on in self._on.items():
            out[k] = np.repeat(getattr(self, k)[None], len(on), 0).astype(float)
            d = getattr(self.record, k)[rec[on]]
            if self.stretch is not None:
                f = self.stretch[self.sequence[on], y][:, None, None]
                d = d * f if k in ADDED else np.maximum(1 + (d - 1) * f, 0.0)
            out[k][on] = out[k][on] + d if k in ADDED else out[k][on] * d
            if self.drift is not None and k in self.drift:
                out[k] = out[k] + self.drift[k][y] if k in ADDED else out[k] * self.drift[k][y]
        return out


def spells(bad: np.ndarray) -> np.ndarray:
    """Lengths of the runs of True in a series."""
    b = np.r_[False, bad, False].astype(int)
    d = np.diff(b)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
