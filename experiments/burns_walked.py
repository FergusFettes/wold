"""The open map's stream length in two catchments whose streams were walked (burns.yaml, mark 2). uv run python experiments/burns_walked.py POINTS.npz WALKED.csv
WALKED.csv: name, east, north, km2, km walked a km2; WOLD_RAW_PATH set. Seconds."""

import csv
import sys

import numpy as np

from wold.grid import Grid
from wold.habitat import hollows
from wold.rivers import directions
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

HALF, RES, NEAR = 6000, 50, 500  # m
STEPS = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


def main(found: str, walked: str) -> None:
    raw = Raw.default(download=False)
    with np.load(found) as z:
        p, metres = z["at"], z["metres"]
    for name, east, north, km2, real in csv.reader(open(walked)):
        x, y, km2, real = float(east), float(north), float(km2), float(real)
        west, top = (x // 1000) * 1000 - HALF, (y // 1000) * 1000 + HALF
        z = np.nan_to_num(os_terrain50(raw, Grid("EPSG:27700", float(RES), west, top - 2 * HALF, west + 2 * HALF, top)))
        d8, (ny, nx) = directions(z, np.zeros(z.shape, bool)), z.shape
        down = np.arange(z.size)
        for code, (dr, dc) in STEPS.items():
            r, c = np.nonzero(d8 == code)
            ok = (r + dr >= 0) & (r + dr < ny) & (c + dc >= 0) & (c + dc < nx)
            down[(r * nx + c)[ok]] = ((r + dr) * nx + c + dc)[ok]
        up = np.ones(z.size)
        for i in np.argsort(-z.ravel(), kind="stable"):
            if down[i] != i:
                up[down[i]] += up[i]
        r, c = np.divmod(np.arange(z.size), nx)
        near = np.hypot(west + (c + 0.5) * RES - x, top - (r + 0.5) * RES - y) < NEAR
        area = up * RES**2 / 1e6
        mouth = np.flatnonzero(near)[np.argmin(abs(np.log(area[near] / km2)))]
        end = down.copy()
        end[mouth] = mouth
        for _ in range(16):
            end = end[end]
        on = (end == mouth).reshape(ny, nx)
        i, j = ((top - p[:, 1]) // RES).astype(int), ((p[:, 0] - west) // RES).astype(int)
        ok = (i >= 0) & (i < ny) & (j >= 0) & (j < nx)
        i, j, m = i[ok], j[ok], metres[ok]
        drawn = m[on[i, j]].sum() / 1000 / (on.sum() * RES**2 / 1e6)
        rule = hollows(z, np.zeros(z.shape, bool), np.zeros(z.shape, bool), area.reshape(ny, nx), float(RES)) & on
        print(f"{name}: {on.sum() * RES**2 / 1e6:.2f} km2 for {km2:.2f}, mouth {np.hypot(west + (c[mouth] + 0.5) * RES - x, top - (r[mouth] + 0.5) * RES - y):.0f} m off; walked {real:.2f} km a km2, the map {drawn:.2f}, walked over map {real / drawn:.2f}; rule for hollows {rule.sum() * RES * 1.2 / 1000 / (on.sum() * RES**2 / 1e6):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
