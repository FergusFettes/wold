"""Monthly climate adapters: {'tas': degC, 'pr': mm/month}, arrays (ny, nx, 12)."""

from __future__ import annotations


from concurrent.futures import ThreadPoolExecutor

import numpy as np
from affine import Affine

from ..grid import Grid
from . import Raw, rasters
from .ground import cropped

HADUK = {"tas": "tas", "pr": "rainfall"}


def hadukgrid(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    import xarray as xr

    out = {}
    for v, h in HADUK.items():
        p = raw.get("hadukgrid", f"hadukgrid/{h}_hadukgrid_uk_1km_mon-30y_198101-201012.nc")
        with xr.open_dataset(p) as d:
            a = d[h].values.astype(float)
            x, y = d.projection_x_coordinate.values, d.projection_y_coordinate.values
        if y[0] < y[-1]:
            y, a = y[::-1], a[:, ::-1]
        res = float(x[1] - x[0])
        t = Affine(res, 0, x[0] - res / 2, 0, -res, y[0] + res / 2)
        method = "average" if grid.res >= res else "bilinear"
        out[v] = np.stack([rasters.warp(m, t, "EPSG:27700", grid, method) for m in a], -1)
    return out


CHELSA = "https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010"


def chelsa_v21(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    method = "average" if grid.res >= 1000 else "bilinear"
    keys = [(v, m) for v in ("tas", "pr") for m in range(1, 13)]
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(lambda k: cropped(
            raw, "chelsa_v21", f"chelsa_v21/{k[0]}_{k[1]:02d}.tif",
            f"{CHELSA}/{k[0]}/CHELSA_{k[0]}_{k[1]:02d}_1981-2010_V.2.1.tif", grid), keys))
    out = {}
    for (v, _), p in zip(keys, paths, strict=True):
        kw = dict(scale=0.1) if v == "pr" else dict(scale=0.1, offset=-273.15)
        out.setdefault(v, []).append(rasters.read(p, grid, method, nodata=(65535,), **kw))
    return {v: np.stack(a, -1) for v, a in out.items()}


def chelsa_trace21k(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """The 11.7 ka slice (time id -117), raw model output without bias correction."""
    method = "average" if grid.res >= 1000 else "bilinear"

    def months(v, **kw):
        return np.stack([rasters.read(raw.get("chelsa_trace21k", f"chelsa_trace21k/t-117/{v}_{m:02d}.tif"),
                                      grid, method, **kw) for m in range(1, 13)], -1)

    t = dict(nodata=(0, 65535), scale=0.1, offset=-273.15)
    return {"tas": (months("tasmin", **t) + months("tasmax", **t)) / 2, "pr": months("pr", nodata=(65535,))}


CLIMATE = {"hadukgrid": hadukgrid, "chelsa_v21": chelsa_v21, "chelsa_trace21k": chelsa_trace21k}
PERIOD = {"hadukgrid": "1981-2010", "chelsa_v21": "1981-2010", "chelsa_trace21k": "11.7 ka BP"}
