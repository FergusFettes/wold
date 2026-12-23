"""weald's falling rule against windthrow measured in five planted British upland forests.

uv run python experiments/storm_rates.py

Quine 2001 (thesis, Edinburgh), tables 4.11 and 5.9 and p. 84: 50-year gust and share of the area windthrown by an age of about 46, taken over the 26 years
since age 20. The gusts here are those of hilltop masts, above and more exposed than the stands, so this table cannot choose a: see storm_masts.py.
Planted Sitka spruce, one felling cycle. No natural wood in Britain has a measured rate that we could read."""

import numpy as np
from storm_loss import chance

from wold.engine import storm

SITES = {"Glentrool": (47.8, 23.0), "Carradale, Kintyre": (45.7, 16.5), "Kielder": (42.0, 8.9), "Cwm Berwyn": (40.7, 7.3), "Rosarie": (36.8, 9.5)}
YEARS = 26

p = (np.arange(200_000) + 0.5) / 200_000
how = (0, 0.25, 0.5, 0.75, 1)
print("site                 50-year gust   measured, % a year   rule, % of tall trees a year at a = " + ", ".join(map(str, how)))
for name, (fifty, lost) in SITES.items():
    rule = [100 * chance(storm.gust(fifty, p), fifty, a).mean() for a in how]
    print(f"{name:20s} {fifty:9.1f} {lost / YEARS:17.2f}              " + "  ".join(f"{r:5.2f}" for r in rule))
