"""0.1 Water and soil bases on made-up land: every soil and water table rule together, 60 years, then 500 years of soil acidity."""

import itertools

import numpy as np

from wold.engine import Engine, Places, Record, Weather, draw
from wold.engine.chemistry import Chemistry
from wold.engine.core import FEEDBACK, SOIL, TABLE

CHECK = dict(
    id="0.1", mark="under a millionth of a millimetre of water, and of an equivalent of bases a square metre", data=[], licence="none needed",
    kind="open", expected="about 1e-8", levels=["full"], minutes=1,
)
MONTH = np.arange(12)
LAND = Places(
    ["dry", "wet", "fen"], ["water", "riverbank", "mid_slope", "steep"],
    np.array([[0, 0.1, 0.8, 0.1], [0, 0.05, 0.35, 0.6], [0, 1.0, 0, 0]]),
    np.array([[1.5, 1.5, 1.2, 0.6], [1.5, 1.5, 0.9, 0.3], [1.5, 1.5, 1.4, 0.5]]),
    np.array([[0, 1.2, 14, 40.0], [0, 0.8, 20, 60], [0, 0.4, 5, 9]]),
    np.array([[1, 0.3, 0.05, 0]] * 3),
    np.array([["silt_loam", "silt_loam", "loamy_sand", "clay"], ["silt_loam", "silt_loam", "sandy_loam", "loam"], ["silt_loam", "silt_loam", "sand", "clay"]]),
)


def water(years: int = 60) -> float:
    rng = np.random.default_rng(1)
    tas = np.stack([m - 7 * np.cos((MONTH - 0.5) / 6 * np.pi) for m in (10.0, 5.0, 10.0)])
    rain = np.stack([np.full(12, v) for v in (50.0, 150.0, 46.0)])
    pet = np.stack([np.maximum(55 - 45 * np.cos((MONTH - 0.3) / 6 * np.pi), 2)] * 3)
    record = Record.of([{"years": np.arange(1950, 2026), "tas": tas[j] + rng.normal(0, 1.3, (76, 12)), "pr": rng.gamma(4, rain[j] / 4, (76, 12)),
                         "pet": np.maximum(pet[j] + rng.normal(0, 8, (76, 12)), 0)} for j in range(3)])
    cases = list(itertools.product(SOIL, TABLE, FEEDBACK))
    e = Engine(LAND, *zip(*cases, strict=True))
    w = Weather(tas, rain, pet, record, np.stack([draw(s, 76, years) for s in range(3)]), np.arange(len(cases)) % 3, ["simple"] * len(cases))
    for y in range(years):
        e.year(w.year(y))
    return float(np.abs(e.residual()).max())


def bases(years: int = 500) -> float:
    litter = np.array([0.0, 0.05, 0.35])
    shape = (3, *LAND.area.shape)
    c = Chemistry(LAND, ["chalk", "mudstone", "sandstone"], ["none", "till", "blown_sand"], np.full(3, 9.0), litter, start=0.9, carbonate=np.full((3, 2), 0.01))
    for _ in range(years):
        c.year(np.full(shape[:2], 0.9), np.stack([np.full(shape, 0.6), np.full(shape, 0.4)], -1))
    return float(np.abs(c.residual()).max())


def run(level, data):
    parts = {"water_mm": water(), "bases_eq": bases()}
    return dict(value=max(parts.values()), unit="worst gap", passed=max(parts.values()) < 1e-6, parts=parts, note="sediment is not in wold yet")
