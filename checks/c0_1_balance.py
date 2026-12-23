"""0.1 Water and soil bases on made-up land: every soil and water table rule together, 60 years, then 500 years of soil acidity."""

import numpy as np
from made_up import CASES, LAND, engine, weather

from wold.engine.chemistry import Chemistry

CHECK = dict(
    id="0.1", mark="under a millionth of a millimetre of water, and of an equivalent of bases a square metre", data=[], licence="none needed",
    kind="open", expected="about 1e-8", levels=["full"], minutes=1,
)


def water(years: int = 60) -> float:
    e = engine(CASES)
    w = weather(np.arange(len(CASES)) % 3, years)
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
