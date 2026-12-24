"""HadCM3's climate with and without the dates between its finer model's: how far each stands off the line between them (past_summers.yaml).
uv run python experiments/past_fine_dates.py"""

import numpy as np

from wold.history.climate import FINE_KYR, KYR, changes

REGIONS = {"south-east": (480, 130, 640, 340), "south-west": (180, 20, 400, 200), "north": (300, 420, 460, 620), "Highlands": (180, 700, 340, 940)}  # km
for name, (w, s, e, n) in REGIONS.items():
    x, y = (v.ravel() * 1000.0 for v in np.meshgrid(np.arange(w, e + 1, 20), np.arange(s, n + 1, 20)))
    was, now = (changes(x, y, model=m) for m in ("hadcm3", "hadcm3_fine"))
    print(f"{name}: kyr, off the line: July C, January C, rain of the year %, July evaporation %")
    for k in KYR:
        if k not in FINE_KYR:
            d = np.nanmean(was[0][k] - now[0][k], -1)
            r, p = (np.nanmean(was[i][k] / now[i][k] - 1, -1) * 100 for i in (1, 2))
            print(f"  {k:2d}  {d[6]:+.1f}  {d[0]:+.1f}  {r.mean():+.0f}  {p[6]:+.0f}")
