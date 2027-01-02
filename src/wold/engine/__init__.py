"""The water engine: soil water and the water table, from weather and leaf cover; and each year's strongest gust."""

from .core import DRY_GROUND, Engine, Places
from .flood import flood_years
from .water import drawn_days
from .weather import Record, Weather, draw, spells, swing

__all__ = ["DRY_GROUND", "Engine", "Places", "Record", "Weather", "draw", "drawn_days", "flood_years", "spells", "swing"]
