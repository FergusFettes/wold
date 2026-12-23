"""What the ground checks share: wold's terrain and rivers over the lidar squares of experiments/split_ground.py."""

from pathlib import Path

import numpy as np
from scipy import ndimage

from wold.grid import Grid
from wold.habitat import bank_top, channel_width, slope_deg
from wold.rivers import YEAR_S, Network
from wold.sources.terrain import os_terrain50

LINES = Path(__file__).resolve().parents[1] / "out/rivers/britain.npz"
RIVER_KM2, BESIDE_M = 20.0, 250.0
KINDS = ("low", "chalk river", "river", "hill", "other")
EVEN = 5  # pixels up and down the river
AROUND_M = 3000  # for slopes at 1 km


def lidar(data) -> dict:
    if data.part == "sealed":
        raise FileNotFoundError("sealed: none of its lidar has been fetched. experiments/split_ground.py lists the squares")
    d = np.load(data.file(f"ground_{data.part}.npz"))
    return {k: d[k] for k in d.files}


def terrain(data, x: int, y: int, pad: int) -> np.ndarray:
    return os_terrain50(data.raw, Grid("EPSG:27700", 50, x - pad, y - pad, x + 1000 + pad, y + 1000 + pad))


def slope_at(z: np.ndarray, pad: int, res: int) -> float:
    """Mean slope over the middle square kilometre of 50 m terrain, first averaged to pixels of `res` m."""
    f = res // 50
    s = slope_deg(z.reshape(z.shape[0] // f, f, z.shape[1] // f, f).mean((1, 3)), res)[0]
    k = pad // res
    return float(np.nanmean(s[k : k + 1000 // res, k : k + 1000 // res]))


def evened(net: Network, at: np.ndarray) -> np.ndarray:
    """Terrain at river pixels as the median over EVEN pixels up and down the main river."""
    up = np.full(len(net.cell), -1)
    o = np.argsort(net.area_km2, kind="stable")
    d = net.down[o]
    up[d[d >= 0]] = o[d >= 0]  # the largest comes last
    rows, a, b = [net.floor[at]], at.copy(), at.copy()
    for _ in range(EVEN):
        for v, by in ((a, net.down), (b, up)):
            v[:] = np.where(v >= 0, by[v], -1)
            rows.append(np.where(v >= 0, net.floor[v], np.nan))
    return np.nanmedian(np.stack(rows), 0)


def river(data) -> list[dict]:
    """For each square with a channel that drains RIVER_KM2: ground and water by wold and by lidar. The lidar's water is the lowest point in the
    channel pixel and the eight round it, as our line may lie a pixel off; that reads 0.1 to 0.2 m low where a river falls."""
    d, net, out = lidar(data), Network.load(LINES), []
    row, col = np.divmod(net.cell, net.shape[1])
    for i, (x, y) in enumerate(zip(d["x"].astype(int), d["y"].astype(int), strict=True)):
        r0, c0 = (1_230_000 - y - 1000) // 50, x // 50
        on = np.flatnonzero((row >= r0) & (row < r0 + 20) & (col >= c0) & (col < c0 + 20) & (net.area_km2 >= RIVER_KM2))
        if not len(on):
            continue
        r, c = row[on] - r0, col[on] - c0
        wide = channel_width(net.mean[on] * YEAR_S / 1000)
        bank = bank_top(wide) * np.maximum(1 - wide / 50, 0)  # as habitat.route takes it off
        seen = ndimage.minimum_filter(d["low"][i].astype(float), size=3, mode="nearest")[r, c]
        out.append(dict(kind=str(d["kind"][i]), r=r, c=c, bank=bank, floor=net.floor[on], evened=evened(net, on), seen=seen,
                        pixel=d["mean"][i][r, c].astype(float), ours=terrain(data, x, y, 0), lidar=d["mean"][i].astype(float)))
    return out


def beside(s: dict, water: np.ndarray, ground: np.ndarray) -> np.ndarray:
    """Height of the land within BESIDE_M of a channel over the nearest channel pixel's water."""
    on, level = np.ones((20, 20), bool), np.zeros((20, 20))
    on[s["r"], s["c"]], level[s["r"], s["c"]] = False, water
    far, at = ndimage.distance_transform_edt(on, return_indices=True)
    near = on & (far * 50 <= BESIDE_M)
    return (ground - level[tuple(at)])[near]
