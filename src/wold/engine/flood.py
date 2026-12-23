"""How long rivers stand over their natural bank, the flood passed in two years of three (experiments/floods.yaml)."""

import numpy as np

from .params import FLOOD


def flood_days(chalk, months) -> dict:
    """Days a year over the bank from the share of the basin on chalk and the river's months (..., 12) in an average year. Also the longest
    unbroken flood in an average year, the days in the wettest year of ten, and the share of days in October to March."""
    months = np.asarray(months, float)
    swing = np.log(months.max(-1) / np.maximum(months.min(-1), 1e-9))
    days = np.exp(FLOOD["days"] + FLOOD["chalk"] * np.asarray(chalk, float) + FLOOD["swing"] * swing)
    return {"days": days, "longest": FLOOD["longest"] * days, "wet_year": FLOOD["wet_year"] * days, "winter": np.full(days.shape, FLOOD["winter"])}
