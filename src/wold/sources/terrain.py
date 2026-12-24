"""Elevation adapters. Each returns metres on a fine grid, NaN over sea and outside coverage."""

from __future__ import annotations

import io
import math
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import distance_transform_edt, map_coordinates

from ..grid import Grid, block_mean
from . import Raw
from .rasters import GDAL_HTTP, _window, warp

LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # OS grid letters, no I


def os_square(ref: str) -> tuple[int, int]:
    """'hp40' -> SW corner (m) of the OS 10 km square."""
    a, b = LETTERS.index(ref[0].upper()), LETTERS.index(ref[1].upper())
    return (((a - 2) % 5) * 5 + b % 5) * 100_000 + int(ref[2]) * 10_000, (
        19 - (a // 5) * 5 - b // 5) * 100_000 + int(ref[3]) * 10_000


def _os_letters(e: float, n: float) -> str:
    e1, n1 = int(e // 100_000), int(n // 100_000)
    a = (19 - n1) - (19 - n1) % 5 + (e1 + 10) // 5
    b = (19 - n1) * 5 % 25 + e1 % 5
    return LETTERS[a] + LETTERS[b]


TERRAIN50 = "os_terrain50/terr50_gagg_gb.zip"


def os_terrain50(raw: Raw, grid: Grid) -> np.ndarray:
    """50 m bare-earth DTM of Great Britain on a British National Grid, bilinear if finer."""
    if grid.crs != "EPSG:27700":
        raise ValueError("os_terrain50 needs EPSG:27700")
    z, x0, y1 = _terrain50(raw, "os_terrain50", grid, 100)
    if grid.res == 50 and grid.xmin % 50 == 0 and grid.ymin % 50 == 0:
        r, c = round((y1 - grid.ymax) / 50), round((grid.xmin - x0) / 50)
        return z[r:r + grid.shape[0], c:c + grid.shape[1]]
    method = "bilinear" if grid.res <= 50 else "average"
    return warp(z, Affine(50, 0, x0, 0, -50, y1), grid.crs, grid, method)


def os_terrain50_smooth(raw: Raw, grid: Grid) -> np.ndarray:
    """OS Terrain 50 on finer pixels, by a cubic spline through its heights. It adds no shape that the 50 m map lacks."""
    if grid.crs != "EPSG:27700" or grid.res > 50:
        raise ValueError("os_terrain50_smooth needs EPSG:27700 and pixels of 50 m or less")
    z, x0, y1 = _terrain50(raw, "os_terrain50_smooth", grid, 1000)  # so wide that the edge is not felt
    sea = ~np.isfinite(z)
    if sea.all():
        return np.full(grid.shape, np.nan)
    if sea.any():
        z = z[tuple(distance_transform_edt(sea, return_distances=False, return_indices=True))]
    ny, nx = grid.shape
    r, c = (y1 - grid.ymax + (np.arange(ny) + 0.5) * grid.res) / 50, (grid.xmin - x0 + (np.arange(nx) + 0.5) * grid.res) / 50
    out = map_coordinates(z, np.meshgrid(r - 0.5, c - 0.5, indexing="ij"), order=3, mode="nearest")
    return np.where(sea[np.ix_(r.astype(int), c.astype(int))], np.nan, out)


def _terrain50(raw: Raw, source: str, grid: Grid, pad: int) -> tuple[np.ndarray, int, int]:
    """The 50 m squares over a box and `pad` m more, nan where the map has none, and their left and top edge."""
    x0, y0 = (math.floor(v / 50) * 50 - pad for v in (grid.xmin, grid.ymin))
    x1, y1 = (math.ceil(v / 50) * 50 + pad for v in (grid.xmax, grid.ymax))
    z = np.full((round((y1 - y0) / 50), round((x1 - x0) / 50)), np.nan)
    with zipfile.ZipFile(raw.get(source, TERRAIN50)) as outer:
        for name in outer.namelist():
            if not name.endswith(".zip"):
                continue
            e, n = os_square(name.rsplit("/", 1)[-1][:4])
            if e >= x1 or e + 10_000 <= x0 or n >= y1 or n + 10_000 <= y0:
                continue
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                lines = inner.read(next(f for f in inner.namelist() if f.endswith(".asc"))).decode().split("\n", 5)
            head = {k.lower(): float(v) for k, v in (ln.split() for ln in lines[:5])}
            t = np.array(lines[5].split(), "float64").reshape(int(head["nrows"]), int(head["ncols"]))
            r = round((y1 - head["yllcorner"]) / 50) - t.shape[0]
            c = round((head["xllcorner"] - x0) / 50)
            r1, c1 = max(r, 0), max(c, 0)
            r2, c2 = min(r + t.shape[0], z.shape[0]), min(c + t.shape[1], z.shape[1])
            z[r1:r2, c1:c2] = t[r1 - r:r2 - r, c1 - c:c2 - c]
    return z, x0, y1


GLO30 = "https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com"


def copernicus_glo30(raw: Raw, grid: Grid) -> np.ndarray:
    """30 m global surface model. Exact zeros are the product's sea."""
    w, s, e, n = grid.lonlat_bounds(margin_deg=0.002)
    out = np.full(grid.shape, np.nan)
    parts = []
    for lat in range(math.floor(s), math.floor(n) + 1):
        for lon in range(math.floor(w), math.floor(e) + 1):
            name = (f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_"
                    f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM")
            p = raw.fetch_url("copernicus_glo30", f"copernicus_glo30/{name}.tif", f"{GLO30}/{name}/{name}.tif")
            if p is not None:
                parts.append(p)
    # Tiles are mosaicked by the warper so that bilinear weights cross their shared edges.
    for p in parts:
        with rasterio.open(p) as src:
            win = _window(src, grid)
            if win is None:
                continue
            a = src.read(1, window=win).astype("float64")
            a[a == 0] = np.nan
            v = np.full(grid.shape, np.nan)
            reproject(a, v, src_transform=src.window_transform(win), src_crs=src.crs, src_nodata=np.nan,
                      dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=np.nan,
                      resampling=Resampling.bilinear, tolerance=0.0)
        out = np.where(np.isfinite(out), out, v)
    return out


EA = "https://data.source.coop/rebalance-earth/ea-dem/DTM/DEFLATE"


def ea_lidar(raw: Raw, grid: Grid) -> np.ndarray:
    """10 m means of the 1 m bare-earth composite, one raw file per 5 km tile. Pixels of 12.5 m are means of the ground they cover."""
    if grid.crs != "EPSG:27700":
        raise ValueError("ea_lidar needs EPSG:27700")
    if grid.res != 12.5 and (grid.res < 10 or grid.res % 10):
        raise ValueError("ea_lidar is held at 10 m: ask for a multiple of 10 m, or 12.5 m")
    fine = Grid(grid.crs, 10, *grid.bounds)
    z = np.full(fine.shape, np.nan)
    corners = [(e, n) for e in range(int(grid.xmin // 5000) * 5000, math.ceil(grid.xmax), 5000)
               for n in range(int(grid.ymin // 5000) * 5000, math.ceil(grid.ymax), 5000)]

    def tile(en):
        e, n = en
        code = (f"{_os_letters(e, n)}{e % 100_000 // 10_000}{n % 100_000 // 10_000}"
                f"{'n' if n % 10_000 else 's'}{'e' if e % 10_000 else 'w'}")
        rel, url = f"ea_lidar/{code}_10m.tif", f"{EA}/{code}_DTM_1m.tif"
        if raw.exists(rel):
            return raw.get("ea_lidar", rel)
        return raw.add("ea_lidar", rel, url, lambda tmp: _ea_tile(url, e, n, tmp))

    with ThreadPoolExecutor(6) as ex:
        paths = list(ex.map(tile, corners))
    for (e, n), p in zip(corners, paths, strict=True):
        with rasterio.open(p) as src:
            t = src.read(1).astype("float64")
            t[t == src.nodata] = np.nan
        r, c = round((grid.ymax - n - 5000) / 10), round((e - grid.xmin) / 10)
        r1, c1, r2, c2 = max(r, 0), max(c, 0), min(r + 500, z.shape[0]), min(c + 500, z.shape[1])
        z[r1:r2, c1:c2] = t[r1 - r:r2 - r, c1 - c:c2 - c]
    if grid.res == 12.5:
        return block_mean(z.repeat(4, 0).repeat(4, 1), 5)
    return z if grid.res == 10 else block_mean(z, round(grid.res / 10))


def _ea_tile(url: str, e: int, n: int, out) -> None:
    with rasterio.Env(**GDAL_HTTP), rasterio.open(f"/vsicurl/{url}", overview_level=1) as src:
        a = src.read(1, masked=True).astype("float64").filled(np.nan)
        z = warp(a, src.transform, "EPSG:27700", Grid("EPSG:27700", 10, e, n, e + 5000, n + 5000), "average")
    with rasterio.open(out, "w", driver="GTiff", dtype="float32", count=1, width=500, height=500,
                       crs="EPSG:27700", transform=Affine(10, 0, e, 0, -10, n + 5000), nodata=-9999,
                       compress="deflate", predictor=3) as dst:
        dst.write(np.where(np.isfinite(z), z, -9999).astype("float32"), 1)


ELEVATION = {"os_terrain50": os_terrain50, "os_terrain50_smooth": os_terrain50_smooth, "copernicus_glo30": copernicus_glo30, "ea_lidar": ea_lidar}
HOLDS_M = {"os_terrain50_smooth": 50.0}  # how far apart its heights were measured, where that is more than a pixel
NATIVE_M = {"os_terrain50": 50.0, "os_terrain50_smooth": 12.5, "copernicus_glo30": 30.0, "ea_lidar": 10.0}
