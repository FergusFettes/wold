"""Which way the water table's depth is wrong, by rock and by distance from the channel. Build wells whose record does not look pumped.

uv run python experiments/rock_water_depth.py"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from c2_4_water_table import compare, pumped  # noqa: E402

from wold.cards import Data  # noqa: E402

warnings.simplefilter("ignore")
place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/wells_place.csv"))}
data = Data(ROOT / "checks/data", "build")
for rock_table in (False, True):
    d, depth, guess, _, _ = compare(data, rock_table)
    level = d["level"].astype(float)
    free = ~pumped(np.where((~np.isnan(level)).sum(-1, keepdims=True) >= 8, level, np.nan))
    seen, made, rock = depth[free, 0], guess[free, 0], d["rock"][free].astype(str)
    away, over = (np.array([float(place[i][k]) for i in d["id"][free]]) for k in ("stream_away_m", "over_stream_m"))
    a, b = np.digitize(seen, [1, 3]), np.digitize(made, [1, 3])
    print("\ntable by rock" if rock_table else "table by soil", len(seen), "wells. Summer depth, rows measured, columns wold: under 1 m, 1 to 3, deeper")
    print(np.array([[int(((a == i) & (b == j)).sum()) for j in range(3)] for i in range(3)]))
    print("found:", [f"{np.mean(b[a == i] == i):.0%}" for i in range(3)], " right when it says so:", [f"{np.mean(a[b == i] == i):.0%}" if (b == i).any() else "-" for i in range(3)],
          f" all {np.mean(a == b):.0%}, always the commonest {np.bincount(a).max() / len(a):.0%}")
    lift = over - seen  # height of the table over the channel
    print("wold's depth less measured, middle (10 to 90 %), and the table's height over the channel, measured and wold")
    for name, q in [*((r, rock == r) for r in np.unique(rock)), *((f"{lo}-{hi} m away", (away >= lo) & (away < hi)) for lo, hi in ((0, 100), (100, 300), (300, 1000), (1000, 9999)))]:
        if q.sum() >= 8:
            e = (made - seen)[q]
            print(f"  {name:26s}{q.sum():4d}  {np.median(e):6.1f} ({np.quantile(e, 0.1):6.1f} to {np.quantile(e, 0.9):6.1f})   over channel {np.median(lift[q]):6.1f}  {np.median((over - made)[q]):6.1f}")
