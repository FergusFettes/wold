"""How a year's highest daily flow grows with rarity, over the flood passed in two years of three, at the build flood gauges (flood_reach.yaml).
uv run python experiments/floods_growth.py"""

import numpy as np
from floods_seen import gauges

CHANCE = (0.5, 0.2, 0.1, 0.05, 0.02)  # of being passed in a year

rows = []
for g in gauges("build"):
    peak = np.array([g["q"][g["year"] == y].max() for y in np.unique(g["year"])])
    rows.append((np.quantile(peak, [1 - c for c in CHANCE]) / np.quantile(peak, 1 / 3), g["years"]))
grow, years = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
print(f"{len(rows)} gauges of {years.min()} to {years.max()} years")
for c, x in zip(CHANCE, grow.T, strict=True):
    print(f"one year in {1 / c:.0f}: middle {np.median(x):.2f}, eight gauges in ten {np.quantile(x, .1):.2f} to {np.quantile(x, .9):.2f}")
