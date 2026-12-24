"""North-up metre grids and the parent lattice that gives every cell a stable global index."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from affine import Affine
from pyproj import CRS, Transformer

YEAR_S = 31_556_952.0  # a year of 365.2425 days, for flows
YEAR_DAYS = 365.25  # for rates by the day. engine.params.DAYS is a month's, as ForClim has it

# Parent extents (xmin, ymin, xmax, ymax), m. Britain matches landsim's national window, so cell
# ids agree with national runs. Other CRSs fall back to one UTM zone.
LATTICE_EXTENTS = {"EPSG:27700": (-250_000, -60_000, 850_000, 1_240_000)}
UTM_EXTENT = (0, 0, 1_000_000, 10_000_000)


@dataclass(frozen=True)
class Grid:
    """Row 0 is the northern edge."""

    crs: str
    res: float
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def __post_init__(self):
        if self.xmax <= self.xmin or self.ymax <= self.ymin:
            raise ValueError(f"empty box {self.bounds}")
        for v in self.bounds:
            if abs(v / self.res - round(v / self.res)) > 1e-6:
                raise ValueError(f"box edge {v} is not a multiple of the {self.res} m cell")

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.xmin, self.ymin, self.xmax, self.ymax

    @property
    def shape(self) -> tuple[int, int]:
        return round((self.ymax - self.ymin) / self.res), round((self.xmax - self.xmin) / self.res)

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0, self.xmin, 0, -self.res, self.ymax)

    def refine(self, factor: int, pad_cells: int = 0) -> Grid:
        """Cells `factor` times smaller over the same box, padded by whole coarse cells."""
        p = pad_cells * self.res
        g = object.__new__(Grid)
        for k, v in dict(crs=self.crs, res=self.res / factor, xmin=self.xmin - p, ymin=self.ymin - p,
                         xmax=self.xmax + p, ymax=self.ymax + p).items():
            object.__setattr__(g, k, v)
        return g

    def lonlat_bounds(self, margin_deg: float = 0.0) -> tuple[float, float, float, float]:
        t = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        w, s, e, n = t.transform_bounds(*self.bounds, densify_pts=51)
        return w - margin_deg, s - margin_deg, e + margin_deg, n + margin_deg

    def latitudes(self) -> np.ndarray:
        ny, nx = self.shape
        x, y = np.meshgrid(self.xmin + (np.arange(nx) + 0.5) * self.res, self.ymax - (np.arange(ny) + 0.5) * self.res)
        return Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True).transform(x, y)[1]

    @property
    def lattice(self) -> dict:
        """Parent lattice: this grid's (y0, x0) offset in it and its size (NY, NX)."""
        x0, y0, x1, y1 = LATTICE_EXTENTS.get(self.crs, UTM_EXTENT)
        out = {
            "xmin": x0, "ymax": y1,
            "y0": round((y1 - self.ymax) / self.res), "x0": round((self.xmin - x0) / self.res),
            "NY": math.ceil((y1 - y0) / self.res), "NX": math.ceil((x1 - x0) / self.res),
        }
        ny, nx = self.shape
        if out["y0"] < 0 or out["x0"] < 0 or out["y0"] + ny > out["NY"] or out["x0"] + nx > out["NX"]:
            raise ValueError(f"box {self.bounds} leaves the {self.crs} lattice {(x0, y0, x1, y1)}")
        return out


def utm_grid(lon0: float, lat0: float, lon1: float, lat1: float, res: float) -> Grid:
    """The box in the UTM zone of its centre, snapped outward to whole cells."""
    lon, lat = (lon0 + lon1) / 2, (lat0 + lat1) / 2
    crs = f"EPSG:{(32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1}"
    t = Transformer.from_crs("EPSG:4326", CRS.from_string(crs), always_xy=True)
    w, s, e, n = t.transform_bounds(lon0, lat0, lon1, lat1, densify_pts=51)
    return Grid(crs, res, math.floor(w / res) * res, math.floor(s / res) * res,
                math.ceil(e / res) * res, math.ceil(n / res) * res)


def blocks(a: np.ndarray, f: int) -> np.ndarray:
    """(ny*f, nx*f) -> (ny, nx, f*f)."""
    ny, nx = a.shape[0] // f, a.shape[1] // f
    return a.reshape(ny, f, nx, f).swapaxes(1, 2).reshape(ny, nx, f * f)


def block_mean(a: np.ndarray, f: int) -> np.ndarray:
    """Mean of the finite sub-cells; NaN where there are none."""
    b = blocks(np.asarray(a, "float64"), f)
    ok = np.isfinite(b)
    n = ok.sum(-1)
    return np.where(n > 0, np.where(ok, b, 0).sum(-1) / np.maximum(n, 1), np.nan)
