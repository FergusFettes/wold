"""How far a thirty-year mean wanders by chance over the south-east, from the Met Office's own years with their trend taken off (past_summers.yaml).
uv run python experiments/past_chance.py HADUK_5KM     the folder that holds tas/ and rainfall/"""

import sys
from pathlib import Path

import h5py
import numpy as np

WEST, SOUTH, EAST, NORTH = 480e3, 130e3, 640e3, 340e3


def months(name):
    """Years, and the box's mean by month, (years, 12)."""
    years, out = [], []
    for f in sorted((Path(sys.argv[1]) / name).glob("*.nc")):
        with h5py.File(f) as h:
            x, y = h["projection_x_coordinate"][:], h["projection_y_coordinate"][:]
            v = h[name][:, (y > SOUTH) & (y < NORTH)][:, :, (x > WEST) & (x < EAST)].astype(float)
        out.append(np.nanmean(np.where(np.abs(np.nan_to_num(v, nan=1e20)) < 1e10, v, np.nan), (1, 2)))
        years.append(int(f.name.split("_")[-1][:4]))
    return np.array(years), np.array(out)


def tell(name, y, v):
    left = v - np.polyval(np.polyfit(y, v, 2), y)
    sd = left.std(ddof=3)
    print(f"{name:20s} {len(y)} years; one year {sd:6.2f}, thirty {sd / 30**0.5:6.2f}, thirty against the mean of two others {sd * (1.5 / 30) ** 0.5:6.2f};"
          f" one year with the next {np.corrcoef(left[1:], left[:-1])[0, 1]:.2f}")


y, t = months("tas")
tell("July, C", y, t[:, 6])
y, r = months("rainfall")
tell("rain, mm a year", y, r.sum(1))
tell("rain May-August, mm", y, r[:, 4:8].sum(1))
