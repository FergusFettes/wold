"""Would streams that the map leaves out tell steep ground from gentle? (peat_early.yaml). No peat is grown and no peat map is read.

uv run python experiments/peat_streams.py IN.npz     WOLD_RAW_PATH with os_terrain50; a minute or two"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from wold.engine.core import _look
from wold.grid import Grid
from wold.history.guard import BRITAIN
from wold.rivers import directions
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

RES, PAD, KEEP, GENTLE, STEEP = (
    50,
    30,
    0.85,
    10,
    20,
)  # m; pixels round a square; share of gentle squares that must stay bog; degrees
SPARE_MM, SOIL_M = 800, 0.5
WAYS = {
    f"{ha:g} ha": (lambda tan, ha=ha: np.full(tan.shape, ha)) for ha in (1, 2.5, 5, 10)
} | {
    "falling": lambda tan: 5 * np.tan(np.radians(10)) ** 2 / np.maximum(tan, 0.01) ** 2
}
STEPS = {
    1: (0, 1),
    2: (1, 1),
    4: (1, 0),
    8: (1, -1),
    16: (0, -1),
    32: (-1, -1),
    64: (-1, 0),
    128: (-1, 1),
}


def gathered(d8, z):
    """Pixels that drain through each, itself with them."""
    n, (ny, nx) = np.ones(z.shape), z.shape
    down = np.full(z.size, -1)
    for code, (dr, dc) in STEPS.items():
        r, c = np.nonzero(d8 == code)
        inside = (r + dr >= 0) & (r + dr < ny) & (c + dc >= 0) & (c + dc < nx)
        down[(r * nx + c)[inside]] = ((r + dr) * nx + c + dc)[inside]
    waits, flat = np.bincount(down[down >= 0], minlength=z.size), n.ravel()
    ready = list(np.flatnonzero(waits == 0))
    while ready:
        i = ready.pop()
        j = down[i]
        if j >= 0:
            flat[j] += flat[i]
            waits[j] -= 1
            if not waits[j]:
                ready.append(j)
    return flat.reshape(z.shape)


def main(path):
    z = np.load(path)
    s = np.load(Path(__file__).with_name("peat_sample.npz"))["square"]
    s = s[(z["k_pr"][s] - z["k_pet"][s]).sum(1) > SPARE_MM]
    s = s[z["p_tight"][s, 0]]
    at, tan, far = z["at"][s], z["p_slope"][s, 0], z["p_to_channel"][s]
    spare, k = (
        (z["k_pr"][s] - z["k_pet"][s]).sum(1) / 365.25,
        _look(z["p_texture"][s], (2,))[..., 0, 0],
    )
    dem = os_terrain50(
        Raw.default(download=False), Grid("EPSG:27700", float(RES), *BRITAIN)
    ).astype("f4")
    dist = {n: np.full(len(s), np.nan) for n in WAYS}
    for i, (r, c) in enumerate(at):
        a, b = max(r * 20 - PAD, 0), max(c * 20 - PAD, 0)
        w = np.nan_to_num(dem[a : r * 20 + 20 + PAD, b : c * 20 + 20 + PAD])
        dy, dx = np.gradient(w, RES)
        up, steep, me = (
            gathered(directions(w, np.zeros(w.shape, bool)), w) * RES**2 / 1e4,
            np.hypot(dx, dy),
            (slice(r * 20 - a, r * 20 - a + 20), slice(c * 20 - b, c * 20 - b + 20)),
        )
        for name, need in WAYS.items():
            hollow = up >= need(steep)
            if hollow.any():
                dist[name][i] = (
                    RES * np.maximum(distance_transform_edt(~hollow)[me], 0.5).mean()
                )
    deg, one = np.degrees(np.arctan(tan)), np.ones(len(s), bool)
    print(
        f"{len(s)} wet tight squares; {np.sum(deg < GENTLE)} under {GENTLE} degrees, {np.sum(deg >= STEEP)} over {STEEP}"
    )
    for name, d in ({"mapped": far} | dist).items():
        for how, by in (("soil by texture", k), ("one soil", one)):
            share = by * SOIL_M * tan / (2 * d) / spare
            bar = np.nanquantile(share[deg < GENTLE], KEEP)
            under = [
                100 * np.mean(share[(deg >= lo) & (deg < hi)] <= bar)
                for lo, hi in ((10, 15), (15, 20), (20, 90))
            ]
            print(
                f"{name:8s} {how:15s} metres to it, under 5, 10-15, over 20 degrees: {np.nanmedian(d[deg < 5]):.0f} {np.nanmedian(d[(deg >= 10) & (deg < 15)]):.0f} {np.nanmedian(d[deg >= 20]):.0f}; still under the bar 10-15, 15-20, over 20: {under[0]:.0f} {under[1]:.0f} {under[2]:.0f} %"
            )


if __name__ == "__main__":
    main(sys.argv[1])
