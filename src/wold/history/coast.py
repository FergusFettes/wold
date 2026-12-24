"""Land and sea by age on the national map (experiments/coast.yaml). The sea floor is GEBCO 2024's, as it is today."""

from dataclasses import dataclass

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    label,
    map_coordinates,
)

from ..sources import Raw
from .sea import DATA, KYR

FLOOR = "gebco2024/gebco2024_domain.tif"
RES = 1000
ABROAD_KM2 = 100  # prior


@dataclass
class Coast:
    """`height` (m, rows from the north, by columns) of land and sea floor today, the sea's level by thousand years, m over today's,
    and which squares lie nearer to Britain than to Ireland, Man or the Continent."""

    height: np.ndarray
    level: np.ndarray
    britain: np.ndarray

    def sea(self, age: float) -> np.ndarray:
        """Where the sea lies: ground under its level that it can reach from the edge of the map."""
        k = min(int(age // 1000), len(KYR) - 2)
        a = min(age / 1000, KYR[-1]) - k
        under = self.height < self.level[k] * (1 - a) + self.level[k + 1] * a
        parts, _ = label(under, np.ones((3, 3)))
        rim = np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]])
        return under & np.isin(parts, rim[rim > 0])


def coast(raw: Raw, land, elevation, bounds=(0, 0, 660_000, 1_230_000)) -> Coast:
    """`land` (share of each square) and `elevation` (m, over the land) of a national store. Squares half land or more keep that height."""
    shape = land.shape
    floor = np.full(shape, np.nan, "f4")
    with rasterio.open(raw.find(FLOOR)) as f:
        reproject(rasterio.band(f, 1), floor, dst_crs="EPSG:27700", dst_transform=rasterio.transform.from_origin(bounds[0], bounds[3], RES, RES), resampling=Resampling.average)
    dry = np.nan_to_num(land) >= 0.5
    y, x = np.mgrid[bounds[3] - RES / 2 : bounds[1] : -RES, bounds[0] + RES / 2 : bounds[2] : RES]
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    with np.load(raw.find(DATA)) as g:
        at = [np.interp(v, ax, np.arange(len(ax))) if ax[1] > ax[0] else np.interp(v, ax[::-1], np.arange(len(ax))[::-1]) for v, ax in ((lat, g["lat"]), (lon, g["lon"]))]
        level = np.stack([map_coordinates(g["rsl"][k].astype(float), at, order=1, mode="nearest") for k in KYR])
    ours = binary_dilation(np.nan_to_num(land) > 0, iterations=2)  # beyond it, dry land today is another country's
    parts, _ = label(~ours & (floor > 0))
    abroad = (parts > 0) & (np.bincount(parts.ravel())[parts] >= ABROAD_KM2)  # less is a bank or a rock
    wet = np.where(~abroad, np.minimum(floor, -0.1), floor)
    near = distance_transform_edt(~dry) <= distance_transform_edt(~abroad)
    return Coast(np.where(dry & np.isfinite(elevation), np.maximum(elevation, 0.1), np.where(dry, np.maximum(floor, 0.1), wet)), level, near)
