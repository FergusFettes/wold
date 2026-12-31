"""Raster helpers shared by the adapters."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.errors import RasterioIOError
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from ..grid import Grid

GDAL_HTTP = dict(
    GDAL_HTTP_USERAGENT="wold", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
    GDAL_HTTP_CONNECTTIMEOUT="20", GDAL_HTTP_LOW_SPEED_TIME="60", GDAL_HTTP_LOW_SPEED_LIMIT="1",
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
)


def _window(src, grid: Grid, pad: int = 4) -> Window | None:
    b = transform_bounds(grid.crs, src.crs, *grid.bounds, densify_pts=101)
    w = from_bounds(*b, transform=src.transform)
    r0, c0 = int(np.floor(w.row_off)) - pad, int(np.floor(w.col_off)) - pad
    r1 = int(np.ceil(w.row_off + w.height)) + pad
    c1 = int(np.ceil(w.col_off + w.width)) + pad
    r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, src.height), min(c1, src.width)
    return Window(c0, r0, c1 - c0, r1 - r0) if r1 > r0 and c1 > c0 else None


def covers(path: Path, grid: Grid) -> bool:
    with rasterio.open(path) as src:
        b = transform_bounds(grid.crs, src.crs, *grid.bounds, densify_pts=101)
        s = src.bounds
    return s.left <= b[0] and s.bottom <= b[1] and s.right >= b[2] and s.top >= b[3]


def warp(a: np.ndarray, transform: Affine, crs, grid: Grid, method: str) -> np.ndarray:
    """Exact per-pixel transforms (tolerance 0), so a value does not depend on the box cut."""
    out = np.full(grid.shape, np.nan)
    reproject(a.astype("float64"), out, src_transform=transform, src_crs=crs, src_nodata=np.nan,
              dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=np.nan,
              resampling=Resampling[method], tolerance=0.0)
    return out


def read(path: Path, grid: Grid, method: str = "average", nodata: tuple = (), scale: float = 1.0,
         offset: float = 0.0) -> np.ndarray:
    """A raster on the grid as float64 physical values, NaN where missing or outside the file."""
    with rasterio.open(path) as src:
        w = _window(src, grid)
        if w is None:
            return np.full(grid.shape, np.nan)
        a = src.read(1, window=w).astype("float64")
        t, crs = src.window_transform(w), src.crs
        for v in (src.nodata, *nodata):
            if v is not None:
                a[a == v] = np.nan
    return warp(a * scale + offset, t, crs, grid, method)


def crop_remote(url: str, grid: Grid, out: Path, tries: int = 5, times: int = 1) -> None:
    """Copy the part of a remote raster under the grid into a local GeoTIFF, values untouched but for `times`, for a file whose unit is that much larger than the one wold keeps. A line that drops can leave a file open without its projection, so what breaks is read afresh."""
    for left in reversed(range(tries)):
        try:
            with rasterio.Env(**GDAL_HTTP, CPL_VSIL_CURL_NON_CACHED="/vsicurl/"), rasterio.open(f"/vsicurl/{url}") as src:
                if src.crs is None:
                    raise RasterioIOError(f"{url}: the file came without its projection")
                w = _window(src, grid)
                if w is None:
                    raise ValueError(f"{url} does not cover {grid.bounds}")
                prof = dict(driver="GTiff", dtype=src.dtypes[0], count=1, width=w.width, height=w.height,
                            crs=src.crs, transform=src.window_transform(w), nodata=src.nodata, compress="deflate")
                a = src.read(1, window=w)
                if times != 1:
                    here = a != src.nodata
                    if a[here].size and int(a[here].max()) * times >= np.iinfo(a.dtype).max:
                        raise ValueError(f"{url}: its numbers times {times} do not fit {a.dtype}")
                    a = np.where(here, a * a.dtype.type(times), a)
            break
        except RasterioIOError:
            if not left:
                raise
            time.sleep(2)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(a, 1)
