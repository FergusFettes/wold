"""Cells of 100 m on Arran that pass between land and sea each century (arran_shore.yaml).

uv run python experiments/arran_shore.py [ring]     WOLD_RAW_PATH set; seconds"""

import sys

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from scipy.ndimage import distance_transform_edt, label, map_coordinates

from wold.grid import Grid, block_mean
from wold.history.coast import FLOOR
from wold.history.sea import DATA, KYR, SPRING
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

BOX = (178_000, 611_000, 214_000, 659_000)
RING = (160_000, 590_000, 240_000, 690_000)
AGES = np.arange(11_700, -1, -100)
SHELVES = 0.01  # prior: the least a foreshore falls by, where GEBCO's squares hold land and sea together


def heights(raw: Raw, box, ring: bool) -> tuple[np.ndarray, np.ndarray, Grid]:
    """Land and sea floor on pixels of 50 m, and which of it is Arran and its islets today."""
    g = Grid("EPSG:27700", 50, *box)
    z, floor = os_terrain50(raw, g), np.full(g.shape, np.nan, "f4")
    with rasterio.open(raw.find(FLOOR)) as f:
        reproject(rasterio.band(f, 1), floor, dst_crs=g.crs, dst_transform=g.transform, resampling=Resampling.bilinear)
    dry = np.nan_to_num(z, nan=-1) > 0
    if ring:
        return np.where(dry, z, np.minimum(floor, -0.1)), dry, g
    parts, n = label(dry, np.ones((3, 3)))
    size = np.bincount(parts.ravel())
    main_ = parts[round((g.ymax - 641_000) / 50), round((199_000 - g.xmin) / 50)]  # under Goatfell
    rim = np.unique(np.concatenate([parts[:, 0], parts[0], parts[-1], parts[:, -1]]))
    r, c = np.nonzero(parts == main_)
    box = [int(g.xmin + c.min() * 50), int(g.ymax - (r.max() + 1) * 50), int(g.xmin + (c.max() + 1) * 50), int(g.ymax - r.min() * 50)]
    if main_ in rim:
        raise ValueError("the box cuts Arran")
    to = distance_transform_edt(parts != main_) * 50
    islets = [k for k in range(1, n + 1) if k != main_ and k not in rim and to[parts == k].min() < 3000]
    ours = np.isin(parts, [main_, *islets])
    print(f"Arran {size[main_] / 400:.1f} km2 within {box}; {len(islets)} islets, {size[islets].sum() / 400:.1f} km2; other land in the box {(dry & ~ours).sum() / 400:.1f}")
    return np.where(dry, z, np.minimum(floor, -0.1)), ours, g


def level(raw: Raw, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean sea over today's, and half a spring tide, m, by thousand years at a point."""
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    with np.load(raw.find(DATA)) as g:
        at = [[np.interp(v, *((ax, np.arange(len(ax))) if ax[1] > ax[0] else (ax[::-1], np.arange(len(ax))[::-1])))] for v, ax in ((lat, g["lat"]), (lon, g["lon"]))]
        sea = np.array([map_coordinates(g["rsl"][k].astype(float), at, order=1)[0] for k in KYR])
        wet = (g["wet"][KYR] == 1) & (g["amp_m2"][KYR] > 0)
        i, j = np.meshgrid(np.arange(len(g["lat"])), np.arange(len(g["lon"])), indexing="ij")
        near = [np.where(w, np.hypot(i - at[0][0], j - at[1][0]), np.inf).argmin() for w in wet]
        tide = SPRING * np.array([a.ravel()[n] for a, n in zip(g["amp_m2"][KYR], near, strict=True)])
    return sea, tide


def drowned(z: np.ndarray, at: np.ndarray) -> np.ndarray:
    parts, _ = label(z < at, np.ones((3, 3)))
    rim = np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]])
    return np.isin(parts, rim[rim > 0])


def main(ring: bool) -> None:
    raw = Raw.default(download=False)
    box = RING if ring else BOX
    z, ours, g = heights(raw, box, ring)
    sea, tide = level(raw, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    corners = [level(raw, x, y)[0] for y in (box[3], box[1]) for x in (box[0], box[2])]
    ny, nx = z.shape
    down, right = np.linspace(0, 1, ny)[:, None], np.linspace(0, 1, nx)[None, :]
    tilt = lambda k: (1 - down) * ((1 - right) * corners[0][k] + right * corners[1][k]) + down * ((1 - right) * corners[2][k] + right * corners[3][k])  # noqa: E731
    field = np.stack([tilt(k) for k in KYR])
    whole, span = field, [np.ptp(v[ours]) for v in field]
    print("mean sea over today's, m, by thousand years:", sea.round(1), "\n  over the island it differs by", np.round(span, 1), "\n  half a spring tide", tide.round(1))
    shelf = np.where(z > 0, z, np.minimum(z, -SHELVES * 50 * distance_transform_edt(z <= 0)))
    other = (z > 0) & ~ours
    near = distance_transform_edt(~ours) <= distance_transform_edt(~other) if other.any() else np.ones_like(ours)  # sea floor nearer to Arran than to Kintyre, Bute or Ayrshire
    n = block_mean(ours.astype(float), 2) >= 0.5
    print(f"cells of 100 m that are land today {n.sum():,}; cells of 1 km with any {np.count_nonzero(block_mean(ours.astype(float), 20))}")
    for name, ground, lift, factor in (("mean sea", shelf, 0 * tide, 2), ("mean sea, the sea floor as GEBCO has it", z, 0 * tide, 2), ("high water of springs", shelf, tide, 2), ("mean sea, cells of 1 km", shelf, 0 * tide, 20), ("level times 0.5", shelf, 0.5, 2), ("level times 1.5", shelf, 1.5, 2)):
        field, lift = (whole * lift, 0 * tide) if np.ndim(lift) == 0 else (whole, lift)
        at = lambda a: (1 - a / 1000 % 1) * (field[int(a // 1000)] + lift[int(a // 1000)]) + a / 1000 % 1 * (field[int(a // 1000) + 1] + lift[int(a // 1000) + 1])  # noqa: E731, B023
        land = np.stack([block_mean((~drowned(ground, at(a)) & near).astype(float), factor) >= 0.5 for a in AGES])
        now = land[-1]
        move = land[1:] != land[:-1]
        share = 100 * move.sum((1, 2)) / now.sum()
        flips = move.sum(0)
        lost, won = (land[:-1] & ~land[1:]).sum((1, 2)), (~land[:-1] & land[1:]).sum((1, 2))
        print(f"{name}: land {land[0].sum() / now.sum():.3f} of today's {now.sum():,} cells at the start, least {land.sum((1, 2)).min() / now.sum():.3f}, most {land.sum((1, 2)).max() / now.sum():.3f}")
        print(f"  cells that change a century, % of the land: middle {np.median(share):.2f}, worst {share.max():.2f} (to {AGES[1:][share.argmax()]:,} years ago), none in {np.sum(share == 0)} of {len(share)}; sea took {lost.sum():,}, gave {won.sum():,}")
        print(f"  ever changed {100 * (flips > 0).sum() / now.sum():.1f} %, times changed {dict(enumerate(np.bincount(flips[flips > 0].ravel())))}; by thousand years", {int(a): float(share[i : i + 10].sum().round(2)) for i, a in enumerate(AGES[:-1]) if a % 1000 == 700})
        once = land.any(0) & ~now
        print(f"  land once and sea today {once.sum():,} cells; land today and sea once {(now & ~land.all(0)).sum():,}")


if __name__ == "__main__":
    main("ring" in sys.argv[1:])
