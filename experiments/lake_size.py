"""How much of Britain's land is lake in a store's natural water.
uv run python experiments/lake_size.py STORE"""

import sys
from pathlib import Path

import numpy as np

from wold.store import fetch

f = fetch((0, 0, 660000, 1230000), "open", Path(sys.argv[1])).fields
land = np.nan_to_num(f["land_fraction"])
s = np.nan_to_num(f["open_water_fraction"])
here = land > 0
print(f"land {land.sum():,.0f} km2 in {here.sum():,} squares; open water inland {s[here].sum():,.0f} km2, {100 * s[here].sum() / land.sum():.2f} %")
for a, b in ((0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 1.01)):
    m = here & (s > a) & (s <= b)
    print(f"  water over {a:g} to {min(b, 1):g} of the square: {m.sum():,} squares, {s[m].sum():,.0f} km2")
for name, top, foot in (("north of 700 km", 1230, 700), ("400 to 700 km", 700, 400), ("south of 400 km", 400, 0)):
    row = slice(1230 - top, 1230 - foot)
    print(f"  {name}: {s[row][here[row]].sum():,.0f} km2")
