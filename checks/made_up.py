"""Made-up land and weather, shared by the checks of card 0."""

import itertools

import numpy as np

from wold.engine import Engine, Places, Record, Weather, draw
from wold.engine.core import FEEDBACK, SOIL, TABLE

CASES = list(itertools.product(SOIL, TABLE, FEEDBACK))
MONTH = np.arange(12)
LAND = Places(
    ["dry", "wet", "fen"], ["water", "riverbank", "mid_slope", "steep"],
    np.array([[0, 0.1, 0.8, 0.1], [0, 0.05, 0.35, 0.6], [0, 1.0, 0, 0]]),
    np.array([[1.5, 1.5, 1.2, 0.6], [1.5, 1.5, 0.9, 0.3], [1.5, 1.5, 1.4, 0.5]]),
    np.array([[0, 1.2, 14, 40.0], [0, 0.8, 20, 60], [0, 0.4, 5, 9]]),
    np.array([[1, 0.3, 0.05, 0]] * 3),
    np.array([["silt_loam", "silt_loam", "loamy_sand", "clay"], ["silt_loam", "silt_loam", "sandy_loam", "loam"], ["silt_loam", "silt_loam", "sand", "clay"]]),
)


def engine(cases) -> Engine:
    return Engine(LAND, *zip(*cases, strict=True))


def weather(seeds, years: int) -> Weather:
    """Three made-up climates, and years dealt from 76 by each run's own seed."""
    rng = np.random.default_rng(1)
    tas = np.stack([m - 7 * np.cos((MONTH - 0.5) / 6 * np.pi) for m in (10.0, 5.0, 10.0)])
    rain = np.stack([np.full(12, v) for v in (50.0, 150.0, 46.0)])
    pet = np.stack([np.maximum(55 - 45 * np.cos((MONTH - 0.3) / 6 * np.pi), 2)] * 3)
    record = Record.of([{"years": np.arange(1950, 2026), "tas": tas[j] + rng.normal(0, 1.3, (76, 12)), "pr": rng.gamma(4, rain[j] / 4, (76, 12)),
                         "pet": np.maximum(pet[j] + rng.normal(0, 8, (76, 12)), 0)} for j in range(3)])
    return Weather(tas, rain, pet, record, np.stack([draw(s, 76, years) for s in range(3)]), np.asarray(seeds), ["simple"] * len(seeds))
