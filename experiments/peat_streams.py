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
FALLS = (
    500,
    1000,
    2000,
    4000,
    8000,
    16000,
)  # m2, area x slope squared where a channel begins: Montgomery and Foufoula-Georgiou 1993; 2,000 matches channels mapped in the field
WAYS = {
    f"{ha:g} ha": (lambda tan, ha=ha: np.full(tan.shape, ha)) for ha in (1, 2.5, 5, 10)
}
WAYS |= {
    f"C {m2:g}": (lambda tan, m2=m2: m2 / 1e4 / np.maximum(tan, 0.01) ** 2)
    for m2 in FALLS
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


def parts(at, many, m2=2000):
    """Each square cut in `many` equal parts by slope over distance to a hollow: that distance, m, and the slope that gives the part its drainage, (squares, parts)."""
    dem = os_terrain50(Raw.default(download=False), Grid("EPSG:27700", float(RES), *BRITAIN)).astype("f4")
    far, tan = np.zeros((2, len(at), many))
    for i, (r, c) in enumerate(at):
        a, b = max(r * 20 - PAD, 0), max(c * 20 - PAD, 0)
        w = np.nan_to_num(dem[a : r * 20 + 20 + PAD, b : c * 20 + 20 + PAD])
        dy, dx = np.gradient(w, RES)
        steep, me = np.hypot(dx, dy), (slice(r * 20 - a, r * 20 - a + 20), slice(c * 20 - b, c * 20 - b + 20))
        hollow = gathered(directions(w, np.zeros(w.shape, bool)), w) * RES**2 >= m2 / np.maximum(steep, 0.01) ** 2
        way = RES * np.maximum(distance_transform_edt(~hollow), 0.5) if hollow.any() else np.full(w.shape, float(RES * PAD))
        drains, way = (steep / way)[me].ravel(), way[me].ravel()
        cut = np.array_split(np.argsort(drains), many)
        far[i] = [way[k].mean() for k in cut]
        tan[i] = [drains[k].mean() for k in cut] * far[i]
    return far, tan


def hollows(at):
    """Mean distance, m, from the ground of each square to where a channel begins, and km of hollows in it, for each of WAYS."""
    dem = os_terrain50(
        Raw.default(download=False), Grid("EPSG:27700", float(RES), *BRITAIN)
    ).astype("f4")
    dist, dense = ({n: np.full(len(at), np.nan) for n in WAYS} for _ in range(2))
    for i, (r, c) in enumerate(at):
        a, b = max(r * 20 - PAD, 0), max(c * 20 - PAD, 0)
        w = np.nan_to_num(dem[a : r * 20 + 20 + PAD, b : c * 20 + 20 + PAD])
        dy, dx = np.gradient(w, RES)
        up, steep = (
            gathered(directions(w, np.zeros(w.shape, bool)), w) * RES**2 / 1e4,
            np.hypot(dx, dy),
        )
        me = (slice(r * 20 - a, r * 20 - a + 20), slice(c * 20 - b, c * 20 - b + 20))
        for name, need in WAYS.items():
            hollow = up >= need(steep)
            dense[name][i] = (
                hollow[me].sum() * RES * 1.2 / 1000
            )  # a step from pixel to pixel is 1.2 of them long, straight and slanting together
            dist[name][i] = (
                RES * np.maximum(distance_transform_edt(~hollow)[me], 0.5).mean()
                if hollow.any()
                else RES * PAD
            )
    return dist, dense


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
    dist, dense = hollows(at)
    deg, one = np.degrees(np.arctan(tan)), np.ones(len(s), bool)
    print(
        f"{len(s)} wet tight squares; {np.sum(deg < GENTLE)} under {GENTLE} degrees, {np.sum(deg >= STEEP)} over {STEEP}"
    )
    print(
        "km of hollows in a square, middle:",
        {k: round(float(np.median(v)), 1) for k, v in dense.items()},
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
