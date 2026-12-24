"""Does today's sea floor still lie lower in the mapped old channels? Build half only (drowned_rivers.yaml).

uv run python experiments/drowned_channels_floor.py BUILD.gpkg     WOLD_RAW_PATH set. Seconds"""

import sys

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from wold.history.coast import FLOOR
from wold.sources import Raw

RES, NEAR_KM, SHIFT = 250, 3, 40  # m; km around it; squares of RES, 10 km


def main(build: str) -> None:
    g = gpd.read_file(build).to_crs(27700)
    for region, s in g.groupby("region"):
        rows = []
        for _, one in s.groupby("river"):
            w, b, e, n = (np.array(one.total_bounds) + np.array([-1, -1, 1, 1]) * 20_000) // RES * RES
            shape, to = (int((n - b) / RES), int((e - w) / RES)), rasterio.transform.from_origin(w, n, RES, RES)
            z = np.full(shape, np.nan, "f4")
            with rasterio.open(Raw.default(download=False).find(FLOOR)) as f:
                reproject(rasterio.band(f, 1), z, dst_crs="EPSG:27700", dst_transform=to, resampling=Resampling.bilinear, dst_nodata=np.nan)
            z = np.nan_to_num(z, nan=float(np.nanmedian(z)))
            size = 2 * NEAR_KM * 1000 // RES + 1
            low = z - ndimage.uniform_filter(z, size)  # against the mean of the ground around
            on = rasterize(one.geometry, shape, transform=to, all_touched=True) > 0
            off = [low[ndimage.shift(on.astype("u1"), k, order=0) > 0].mean() for k in ((SHIFT, 0), (-SHIFT, 0), (0, SHIFT), (0, -SHIFT))]
            rows.append((low[on].mean(), *off))
        r = np.array(rows)
        beat = (r[:, :1] < r[:, 1:]).mean()
        print(f"{region}: {len(r)} rivers; floor in the channel against {NEAR_KM} km around it, m, median {np.median(r[:, 0]):+.2f}, quartiles {np.percentile(r[:, 0], [25, 75]).round(2)}; same shapes moved 10 km {np.median(r[:, 1:]):+.2f}; the channel is the lower in {beat:.0%} of pairs (chance 50 %)")


if __name__ == "__main__":
    main(*sys.argv[1:])
