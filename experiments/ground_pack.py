"""Lidar of lidar_squares.py brought to wold's 50 m pixels, small enough for git: mean, lowest 2 m point, and mean slope at 10 m.
Environment Agency, Open Government Licence v3.

uv run python experiments/ground_pack.py LIDAR.npz checks/data/ground_PART.npz"""

import sys

import numpy as np

from wold.habitat import slope_deg


def fifty(a, how):
    return how(a.reshape(20, 5, 20, 5).swapaxes(1, 2).reshape(20, 20, 25), -1).astype("float32")


if __name__ == "__main__":
    d = np.load(sys.argv[1])
    mean, low = d["mean"].astype(float), d["low"].astype(float)
    np.savez_compressed(sys.argv[2], kind=d["kind"], x=d["x"], y=d["y"], mean=np.stack([fifty(m, np.nanmean) for m in mean]),
                        low=np.stack([fifty(m, np.nanmin) for m in low]), slope10=np.stack([fifty(slope_deg(m, 10)[0], np.nanmean) for m in mean]))
