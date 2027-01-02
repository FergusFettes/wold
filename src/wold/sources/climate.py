"""Monthly climate adapters, arrays (ny, nx, 12): 'tas' degC, 'pr' mm/month, 'dtr' (daily maximum less
minimum) K, and 'rsds' (sunshine at the surface) MJ/m2/day where the source has it."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from affine import Affine
from scipy.spatial import cKDTree

from ..grid import Grid
from . import Raw, rasters
from .ground import cropped
from .terrain import os_terrain50

HADUK = {"tas": "tas", "pr": "rainfall", "tasmin": "tasmin", "tasmax": "tasmax"}


@lru_cache(maxsize=len(HADUK) + 3)
def _uk(path: str, name: str) -> tuple[np.ndarray, Affine, float]:
    """One variable for the whole UK, north up."""
    import xarray as xr

    with xr.open_dataset(path) as d:
        a = d[name].values
        x, y = d.projection_x_coordinate.values, d.projection_y_coordinate.values
    if y[0] < y[-1]:
        y, a = y[::-1], a[:, ::-1]
    res = float(x[1] - x[0])
    return a, Affine(res, 0, x[0] - res / 2, 0, -res, y[0] + res / 2), res


def hadukgrid(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    out = {}
    for v, h in HADUK.items():
        p = raw.get("hadukgrid", f"hadukgrid/{h}_hadukgrid_uk_1km_mon-30y_198101-201012.nc")
        a, t, res = _uk(str(p), h)
        method = "average" if grid.res >= res else "bilinear"
        out[v] = np.stack([rasters.warp(m.astype(float), t, "EPSG:27700", grid, method) for m in a], -1)
    out["dtr"] = out.pop("tasmax") - out.pop("tasmin")
    return out


CHELSA = "https://zhc-c.s3.cloud.switch.ch/chelsa02/chelsa/global/climatologies"


def chelsa_url(name: str, month: int) -> str:
    return f"{CHELSA}/{name}/1981-2010/CHELSA_{name}_{month:02d}_1981-2010_V.2.1.tif"


def chelsa_v21(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    method = "average" if grid.res >= 1000 else "bilinear"
    keys = [(v, m) for v in ("tas", "pr", "tasmin", "tasmax", "rsds") for m in range(1, 13)]
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(lambda k: cropped(
            raw, "chelsa_v21", f"chelsa_v21/{k[0]}_{k[1]:02d}.tif",
            chelsa_url(*k), grid, times=100 if k[0] == "rsds" else 1), keys))  # sunshine comes in 0.1 MJ; wold's copies are in 0.001
    out = {}
    for (v, _), p in zip(keys, paths, strict=True):
        kw = {"pr": dict(scale=0.1), "rsds": dict(scale=0.001)}.get(v, dict(scale=0.1, offset=-273.15))
        out.setdefault(v, []).append(rasters.read(p, grid, method, nodata=(65535,), **kw))
    out = {v: np.stack(a, -1) for v, a in out.items()}
    out["dtr"] = out.pop("tasmax") - out.pop("tasmin")
    return out


def chelsa_trace21k(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """The slice of 13,700 BP (time id -117; 20 is 0 BP), raw model output without bias correction."""
    method = "average" if grid.res >= 1000 else "bilinear"

    def months(v, **kw):
        return np.stack([rasters.read(raw.get("chelsa_trace21k", f"chelsa_trace21k/t-117/{v}_{m:02d}.tif"),
                                      grid, method, **kw) for m in range(1, 13)], -1)

    t = dict(nodata=(0, 65535), scale=0.1, offset=-273.15)
    lo, hi = months("tasmin", **t), months("tasmax", **t)
    return {"tas": (lo + hi) / 2, "pr": months("pr", nodata=(65535,)), "dtr": hi - lo}


DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


MID_MONTH = np.cumsum(DAYS) - DAYS / 2


def extraterrestrial(lat_deg: np.ndarray, j: np.ndarray = MID_MONTH) -> np.ndarray:
    """Sunshine at the top of the atmosphere, MJ/m2/day, on days `j` of the year (FAO-56 eq. 21-25)."""
    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)
    dec = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    lat = np.radians(np.asarray(lat_deg, float))[..., None]
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(dec), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.sin(ws))


def day_length(lat_deg: np.ndarray, j: np.ndarray = MID_MONTH) -> np.ndarray:
    """Hours of daylight on days `j` of the year (FAO-56 eq. 24, 25, 34)."""
    dec = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)
    return 24 / np.pi * np.arccos(np.clip(-np.tan(np.radians(np.asarray(lat_deg, float)))[..., None] * np.tan(dec), -1, 1))


def thornthwaite(tas: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Potential evaporation, mm/month, from monthly temperature and latitude (Thornthwaite 1948;
    Thornthwaite and Mather 1957). Above 26.5 C their table is replaced by the fit of Willmott et al. 1985."""
    t = np.maximum(tas, 0)
    heat = np.maximum(((t / 5) ** 1.514).sum(-1, keepdims=True), 1e-9)
    a = 6.75e-7 * heat**3 - 7.71e-5 * heat**2 + 1.792e-2 * heat + 0.49239
    month = np.where(t < 26.5, 16 * (10 * t / heat) ** a, -415.85 + 32.24 * t - 0.43 * t**2)
    return month * day_length(lat_deg) / 12 * DAYS / 30


def hargreaves(tas: np.ndarray, dtr: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Potential evaporation of a short grass, mm/month (Hargreaves and Samani 1985; FAO-56 eq. 52)."""
    per_day = 0.0023 * np.maximum(tas + 17.8, 0) * np.sqrt(np.maximum(dtr, 0)) * 0.408 * extraterrestrial(lat_deg)
    return per_day * DAYS


def steam(t: np.ndarray) -> np.ndarray:
    """Vapour pressure of air that can hold no more, kPa (FAO-56 eq. 11)."""
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def penman_monteith(tas, dtr, sun, damp, wind, lat_deg, elevation) -> np.ndarray:
    """Potential evaporation of a short grass with water enough, mm/month, (..., 12) (FAO-56 eq. 6, by the month). `tas` degC, `dtr` K,
    `sun` hours of bright sunshine a day, `damp` vapour pressure, kPa, `wind` m/s at 10 m, `elevation` m."""
    high, low, up = tas + dtr / 2, tas - dtr / 2, np.asarray(elevation, float)[..., None]
    ra = extraterrestrial(lat_deg)
    light = (0.25 + 0.50 * np.clip(sun / day_length(lat_deg), 0, 1)) * ra
    clear = np.clip(light / ((0.75 + 2e-5 * up) * ra), 0.3, 1)
    lost = 4.903e-9 * ((high + 273.16) ** 4 + (low + 273.16) ** 4) / 2 * (0.34 - 0.14 * np.sqrt(np.maximum(damp, 0))) * (1.35 * clear - 0.35)
    into_ground = 0.07 * (np.roll(tas, -1, -1) - np.roll(tas, 1, -1))
    u2 = wind * 4.87 / np.log(67.8 * 10 - 5.42)
    rise = 4098 * steam(tas) / (tas + 237.3) ** 2
    dry = 0.665e-3 * 101.3 * ((293 - 0.0065 * up) / 293) ** 5.26
    short = np.maximum((steam(high) + steam(low)) / 2 - damp, 0)
    day = (0.408 * rise * (0.77 * light - lost - into_ground) + dry * 900 / (tas + 273) * u2 * short) / (rise + dry * (1 + 0.34 * u2))
    return np.maximum(day, 0) * DAYS


LENDERS, LENDER_M, AROUND_KM, BLOCK_KM, FITTED = 30, 200.0, 100.0, 10, 3000


def carried_in(seen: np.ndarray, at: np.ndarray, high: np.ndarray, want: np.ndarray, want_high: np.ndarray) -> np.ndarray:
    """Averages `seen` on squares of land, (n, k), carried to places with none: the mean of the LENDERS nearest squares under LENDER_M, by one over distance squared, moved to
    the place's height by how the layer goes with height within AROUND_KM of the nearest land. `at`, `want`: km east and north; heights in m. A place has the same number whichever others are asked for."""
    tree, low = cKDTree(at), np.flatnonzero(high < LENDER_M)
    n = min(LENDERS, len(low))
    far, some = cKDTree(at[low]).query(want, range(1, n + 1))
    some, w = low[some], 1 / np.maximum(far, 1) ** 2
    w /= w.sum(1, keepdims=True)
    names, which = np.unique(np.floor(want / BLOCK_KM), axis=0, return_inverse=True)
    rise = np.empty((len(names), seen.shape[1]))
    for b, name in enumerate(names):
        mid = (name + 0.5) * BLOCK_KM
        on = np.sort(tree.query_ball_point(mid, tree.query(mid)[0] + AROUND_KM))
        on = on[:: max(len(on) // FITTED, 1)]
        d = at[on] - mid
        root = 1 / np.sqrt(np.maximum(np.hypot(*d.T), 1))[:, None]
        rise[b] = np.linalg.lstsq(np.c_[np.ones(len(on)), d / 100, high[on] / 100] * root, seen[on] * root, rcond=None)[0][3] / 100
    return (seen[some] * w[..., None]).sum(1) + rise[which.ravel()] * (want_high - (high[some] * w).sum(1))[:, None]


def _heights(raw: Raw) -> np.ndarray:
    """Mean height of every square kilometre of Great Britain, (1230, 660), nan off the map; read by squares of 100 km, once for a `raw`."""
    if (out := vars(raw).get("_heights")) is not None:
        return out
    out = np.full((1230, 660), np.nan)
    for n in range(0, 1230, 100):
        for e in range(0, 660, 100):
            n1, e1 = min(n + 100, 1230), min(e + 100, 660)
            out[1230 - n1:1230 - n, e:e1] = os_terrain50(raw, Grid("EPSG:27700", 1000.0, e * 1000, n * 1000, e1 * 1000, n1 * 1000))
    raw._heights = out
    return out


def beside_the_sea(raw: Raw, grid: Grid, want: np.ndarray, elevation: np.ndarray, layers: tuple[str, ...] = ("tas", "pr")) -> dict[str, np.ndarray]:
    """HadUK-Grid's monthly `layers`, of 'tas', 'pr' and 'dtr', carried by `carried_in` to the cells `want`, (cells, 12), from all the squares it gives in Great Britain; so a cell has the same whatever box it is cut in."""
    whole = Grid("EPSG:27700", 1000.0, 0, 0, 660_000, 1_230_000)
    high, had = _heights(raw), hadukgrid(raw, whole)
    r, c = np.nonzero(np.isfinite(high) & np.isfinite(had["tas"]).all(-1) & np.isfinite(had["pr"]).all(-1))
    i, j = np.nonzero(want)
    to = np.c_[grid.xmin + (j + 0.5) * grid.res, grid.ymax - (i + 0.5) * grid.res] / 1000
    got = carried_in(np.concatenate([had[k][r, c] for k in layers], 1).astype(float), np.c_[c + 0.5, 1229.5 - r], high[r, c], to, elevation[want].astype(float))
    return {k: a if k == "tas" else np.maximum(a, 0) for k, a in zip(layers, np.split(got, len(layers), 1), strict=True)}


def sunny(raw: Raw, grid: Grid, elevation: np.ndarray, carry: np.ndarray | None = None, want: np.ndarray | None = None) -> np.ndarray:
    """Potential evaporation by `penman_monteith`, mm/month, (ny, nx, 12), on the Met Office's averages of 1981 to 2010. NaN off the United Kingdom's land, unless `carry`:
    the height of every square kilometre of Britain, (1230, 660), NaN where unknown. Then all five averages are carried by `carried_in` to each place that lacks one of them, or to those of `want` alone, which over all Britain spares the open sea."""
    return penman_monteith(**sun_drivers(raw, grid, elevation, carry, want))


def sun_drivers(raw: Raw, grid: Grid, elevation: np.ndarray, carry=None, want=None) -> dict:
    """The monthly inputs to sunny, in penman_monteith units."""
    v, whole = {}, {}
    for k in ("tas", "tasmax", "tasmin", "sun", "pv", "sfcWind"):
        a, t, res = _uk(str(raw.get("hadukgrid", f"hadukgrid/{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc")), k)
        method = "average" if grid.res >= res else "bilinear"
        v[k], whole[k] = np.stack([rasters.warp(m.astype(float), t, "EPSG:27700", grid, method) for m in a], -1), a
    if carry is not None:
        lost = ~np.isfinite(np.stack(list(v.values()))).all((0, -1)) & (True if want is None else want)
        layers = np.concatenate([a.astype(float) for a in whole.values()])
        r, c = np.nonzero(np.isfinite(layers).all(0))
        x, y = t.c + (c + 0.5) * res, t.f - (r + 0.5) * res
        i, j = np.floor(carry.shape[0] - y / 1000).astype(int), np.floor(x / 1000).astype(int)
        on = (i >= 0) & (i < carry.shape[0]) & (j >= 0) & (j < carry.shape[1])
        on[on] = np.isfinite(carry[i[on], j[on]])
        if lost.any():
            east, north = grid.xmin + (np.arange(grid.shape[1]) + 0.5) * grid.res, grid.ymax - (np.arange(grid.shape[0]) + 0.5) * grid.res
            to = np.stack(np.meshgrid(east, north), -1)[lost] / 1000
            got = carried_in(layers[:, r[on], c[on]].T, np.c_[x[on], y[on]] / 1000, carry[i[on], j[on]].astype(float), to, elevation[lost].astype(float))
            for k, part in zip(v, np.split(got, len(v), 1), strict=True):
                v[k][lost] = part
    return dict(tas=v["tas"], dtr=v["tasmax"] - v["tasmin"], sun=v["sun"] / DAYS,
                damp=v["pv"] / 10, wind=v["sfcWind"], lat_deg=grid.latitudes(), elevation=elevation)


def sunny_land(raw: Raw, grid: Grid, elevation: np.ndarray, land: np.ndarray, heights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """`sunny` on every cell of `land`, and which of them the Met Office's grids do not reach, coast and drowned ground, where it is carried. `heights`: of every square kilometre
    of Britain, from the raw terrain if not given."""
    out = sunny(raw, grid, elevation)
    off = land & ~np.isfinite(out).all(-1)
    if off.any():
        out[off] = sunny(raw, grid, elevation, carry=_heights(raw) if heights is None else heights, want=off)[off]
    if lost := int((land & ~np.isfinite(out).all(-1)).sum()):
        raise ValueError(f"no evaporation by the sun on {lost} of {land.sum()} land cells")
    return out, off


EVAPORATION = {"warmth": "pet", "sun": "pet_sun"}  # by name, the field of a store that has it: Thornthwaite's, and `penman_monteith`'s from sun, damp, wind and warmth
USUAL = "sun"  # the one a run has that names none; every default reads it here


def asked_by(fields: dict, evaporation: str = USUAL) -> dict:
    """A store's fields with one evaporation, `pet`: the one named."""
    if evaporation not in EVAPORATION:
        raise ValueError(f"evaporation is one of {', '.join(EVAPORATION)}, not {evaporation!r}")
    if evaporation != "warmth" and "pet" in fields and EVAPORATION[evaporation] not in fields:
        raise ValueError("the store has no evaporation by the sun, wold's usual one: make a British store that has it with `wold sun STORE --out OUT`, or ask for evaporation='warmth'")
    rest = {k: v for k, v in fields.items() if k != "pet_sun"}
    return rest | {"pet": fields["pet_sun"]} if evaporation == "sun" and "pet_sun" in fields else rest


CLIMATE = {"hadukgrid": hadukgrid, "chelsa_v21": chelsa_v21, "chelsa_trace21k": chelsa_trace21k}
PERIOD = {"hadukgrid": "1981-2010", "chelsa_v21": "1981-2010", "chelsa_trace21k": "13.7 ka BP"}
