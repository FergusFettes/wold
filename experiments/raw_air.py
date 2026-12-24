"""Whether an air made from HadCM3's own months keeps their shape at the dates that are odd in the usual air (raw_air.yaml).

uv run python experiments/raw_air.py FOLDER     seconds; FOLDER as for raw_months.py, WOLD_RAW_PATH set"""

import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from raw_months import CELLS, SETS, raw_set

from wold.history.climate import BRIDGE_SETS, changes

ODD, AT = (1, 7, 9, 11), {1: 1, 7: 4, 9: 6, 11: 8}  # thousands of years ago, and where they stand among raw_months.DATES
la, lo = np.array(list(CELLS.values())).T
x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(lo, la)
for model, runs in zip(("hadcm3", *BRIDGE_SETS), (None, *SETS.values()), strict=True):
    warm, rain, pet = changes(x, y, model=model)
    # rain by month as a share of today's; the raw file's share is of the summer's sum, so each month is weighted by the model's own year 0
    july, summer, dry = warm[:, 6], rain[:, 4:9].mean(1), pet[:, 4:9].mean(1)
    for d in ODD:
        off = lambda v, k: v[k] - (v[k - 1] + v[k + 1]) / 2  # noqa: E731
        line = f"{model:18s} {d:2d}: July {off(july, d).round(1)} C, May to Sept rain {(100 * off(summer / summer[0], d)).round()} %, evaporation {(100 * off(dry / dry[0], d)).round()} %"
        if runs:
            t, p, _ = raw_set(Path(sys.argv[1]), runs)
            a, b = off(july, d) - off(t, AT[d]), 100 * (off(summer / summer[0], d) - off(p / p[0], AT[d]))
            line += f" | less the raw months: {a.round(1)} C, {b.round()} points"
        print(line)
