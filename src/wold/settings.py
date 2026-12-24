"""How finely a national run is worked, by name. What each value costs and gets wrong is in checks/SCORECARDS.md, 0.7; every axis may be set by itself."""

from dataclasses import dataclass, replace

from .engine.core import STEPS


@dataclass(frozen=True)
class Settings:
    cell_m: int  # side of a square
    water_steps: int  # steps a month for water under trees
    peat_steps: int  # the same for growing peat
    every: int  # years between moves of the slow ground
    years: int  # years of water worked for each move
    block: int  # years between meetings of trees and water

    def water(self) -> dict:
        """`Engine`'s options for present-day ground."""
        return {"steps": STEPS | {"simple": self.water_steps, "detailed": self.water_steps}, "level": "start" if self.water_steps == 1 else "mean"}

    def peat(self) -> dict:
        """And for peat that grows."""
        return {"steps": STEPS | {"simple": self.peat_steps, "detailed": self.peat_steps}, "level": "mean", "free_steps": 1}

    def but(self, **axes) -> "Settings":
        return replace(self, **axes)


NAMED = {
    "quick": Settings(cell_m=1000, water_steps=1, peat_steps=10, every=100, years=10, block=10),
    "standard": Settings(cell_m=1000, water_steps=4, peat_steps=20, every=100, years=20, block=1),
    "full": Settings(cell_m=250, water_steps=20, peat_steps=80, every=10, years=10, block=1),
}
