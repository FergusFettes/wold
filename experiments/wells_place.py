"""Each well's height over the nearest channel, from its datum and that channel's own 50 m pixel. No level is read.

uv run --with scipy python experiments/wells_place.py RIVERS      RIVERS wights' network of Britain, britain.npz"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DATA = Path(__file__).parents[1] / "checks" / "data"
rows = [r for r in csv.DictReader(open(DATA / "wells.csv")) if r["part"] != "sealed"]
n = np.load(sys.argv[1])
row, col = n["cell"] // 13200, n["cell"] % 13200
away, near = cKDTree(np.c_[col * 50.0 + 25, 1_230_000 - row * 50.0 - 25]).query([[float(r["x"]), float(r["y"])] for r in rows])
with open(DATA / "wells_place.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["id", "over_stream_m", "stream_away_m"])
    w.writerows([r["id"], f"{max(float(r['datum']) - float(z), 0):.2f}", f"{a:.0f}"] for r, z, a in zip(rows, n["z"][near], away, strict=True))
