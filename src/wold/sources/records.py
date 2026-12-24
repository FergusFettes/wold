"""Year-by-year climate at single points."""

from __future__ import annotations

import csv
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import h5py
import numpy as np
import requests
from scipy.spatial import cKDTree

from . import AGENT, Raw

TERRACLIMATE = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_terraclimate_{}_1950_CurrentYear_GLOBE.nc"
VARIABLES = ("tmax", "tmin", "ppt", "srad", "pet")
FIRST_YEAR = 1950
GRID_REACH_M = 15_000  # three cells of the 5 km grid
ISLAND_REACH_M = 75_000  # St Kilda and Lundy are not on the 5 km grid, and take the good and bad years of the nearest coast
REACH = 3  # nodes to look outward for land when the nearest is sea


def _ask(var: str, what: str, kind: str = "ascii") -> str:
    r = requests.get(f"{TERRACLIMATE.format(var)}.{kind}" + (f"?{what}" if what else ""), headers=AGENT, timeout=120)
    r.raise_for_status()
    return r.text


@lru_cache(maxsize=1)
def _axes() -> tuple[np.ndarray, np.ndarray, int]:
    def axis(name):
        return np.array(_ask("ppt", name).split(f"{name}[")[-1].split("\n", 1)[1].replace("\n", " ").split(","), float)

    return axis("lat"), axis("lon"), len(axis("time"))


@lru_cache(maxsize=None)
def _packing(var: str) -> tuple[float, float, int]:
    text = _ask(var, "", "das").split(f"    {var} {{")[1].split("}")[0]
    return tuple(float(re.search(rf"\b{k} (\S+);", text).group(1)) for k in ("scale_factor", "add_offset", "_FillValue"))


def _series(var: str, i: int, j: int, n: int) -> np.ndarray:
    text = _ask(var, f"{var}.{var}[0:1:{n - 1}][{i}:1:{i}][{j}:1:{j}]")
    v = np.array([float(x) for x in re.findall(r"^\[\d+\]\[0\], (\S+)$", text, re.M)])
    if len(v) != n:
        raise ValueError(f"terraclimate {var}: {len(v)} months, expected {n}")
    scale, offset, fill = _packing(var)
    return np.where(v == fill, np.nan, v * scale + offset)


def _download(lon: float, lat: float, out) -> None:
    lats, lons, n = _axes()
    n -= n % 12
    i0, j0 = int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())
    near = sorted(((i, j) for i in range(i0 - REACH, i0 + REACH + 1) for j in range(j0 - REACH, j0 + REACH + 1)),
                  key=lambda p: np.hypot(lats[p[0]] - lat, (lons[p[1]] - lon) * np.cos(np.radians(lat))))
    i, j = next(p for p in near if np.isfinite(_series("ppt", *p, 12)).all())
    with ThreadPoolExecutor(3) as ex:
        cols = list(ex.map(lambda v: _series(v, i, j, n), VARIABLES))
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["year", "month", *VARIABLES, "node_lat", "node_lon"])
        for k in range(n):
            w.writerow([FIRST_YEAR + k // 12, k % 12 + 1, *[f"{c[k]:.2f}" for c in cols], f"{lats[i]:.5f}", f"{lons[j]:.5f}"])


def terraclimate(raw: Raw, lon: float, lat: float) -> dict[str, np.ndarray]:
    """'years', and (years, 12) arrays: 'tas' degC (mean of the daily extremes), 'tmax' degC (mean daily maximum), 'pr' mm, 'srad' W/m2 and
    'pet' mm (Penman-Monteith reference), at the nearest land node, about 4 km apart."""
    rel = f"terraclimate/{lat:.3f}_{lon:.3f}.csv"
    p = raw.get("terraclimate", rel) if raw.exists(rel) else raw.add(
        "terraclimate", rel, TERRACLIMATE.format("{" + ",".join(VARIABLES) + "}"), lambda tmp: _download(lon, lat, tmp))
    a = np.genfromtxt(p, delimiter=",", names=True)
    c = {k: a[k].reshape(-1, 12) for k in ("year", *VARIABLES)}
    return {"years": c["year"][:, 0].astype(int), "tas": (c["tmax"] + c["tmin"]) / 2, "tmax": c["tmax"], "pr": c["ppt"],
            "srad": c["srad"], "pet": c["pet"]}


def haduk_rain(raw: Raw, x: float, y: float, first: int = FIRST_YEAR, last: int = 2025) -> dict[str, np.ndarray]:
    """'years', and 'pr', mm, (years, 12): the Met Office's 5 km grid at the land cell nearest to a National Grid point. It swings from year to year
    as gauges do, where TerraClimate has about 0.8 of it (experiments/rain_grid.yaml)."""
    out, at = [], None
    for year in range(first, last + 1):
        with h5py.File(raw.get("hadukgrid_monthly", f"ceda/haduk-5km/rainfall/rainfall_hadukgrid_uk_5km_mon_{year}01-{year}12.nc")) as f:
            v = f["rainfall"]
            if at is None:
                land = np.abs(np.nan_to_num(v[0], nan=1e20)) < 1e10
                far = np.where(land, np.hypot(*np.meshgrid(f["projection_x_coordinate"][:] - x, f["projection_y_coordinate"][:] - y)), np.inf)
                at = np.unravel_index(far.argmin(), far.shape)
                if far[at] > GRID_REACH_M:
                    raise ValueError(f"no land of the Met Office's grid within {GRID_REACH_M / 1000:.0f} km of {x:.0f}, {y:.0f}")
            out.append(v[(slice(None), *at)].astype(float))
    return {"years": np.arange(first, last + 1), "pr": np.stack(out)}


def haduk_years(raw: Raw, x: np.ndarray, y: np.ndarray, dtr: np.ndarray, first: int = 1981, last: int = 2010, reach: float = ISLAND_REACH_M) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """How each year differs from the average of all of them on the Met Office's 5 km grid. Each point's place on that grid, its nearest land; and 'tas', degC over
    the average, and 'pr' and 'pet' as shares of it, (years, places, 12). `pet` is `climate.penman_monteith` at sea level under `dtr`, the average
    daily range at the points, K."""
    from pyproj import Transformer

    from .climate import DAYS, penman_monteith

    v = {}
    for name in ("tas", "rainfall", "sun", "pv", "sfcWind"):
        for year in range(first, last + 1):
            with h5py.File(raw.get("hadukgrid_monthly", f"ceda/haduk-5km/{name}/{name}_hadukgrid_uk_5km_mon_{year}01-{year}12.nc")) as f:
                e, n, a = f["projection_x_coordinate"][:], f["projection_y_coordinate"][:], f[name][:].astype(float)
            v.setdefault(name, []).append(np.where(np.abs(a) < 1e10, a, np.nan))
    v = {k: np.stack(a) for k, a in v.items()}  # (years, 12, north, east)
    land = np.argwhere(np.all([np.isfinite(a).all((0, 1)) for a in v.values()], 0))
    far, at = cKDTree(np.c_[e[land[:, 1]], n[land[:, 0]]]).query(np.c_[x, y])
    if far.max() > reach:
        raise ValueError(f"no land of the Met Office's grid within {reach / 1000:.0f} km of {(far > reach).sum()} points, the farthest {far.max() / 1000:.0f} km")
    used, first_of, at = np.unique(at, return_index=True, return_inverse=True)
    row, col = land[used].T
    v = {k: np.moveaxis(a[:, :, row, col], 1, 2) for k, a in v.items()}
    lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(e[col], n[row])[1]
    pet = penman_monteith(v["tas"], dtr[first_of], v["sun"] / DAYS, v["pv"] / 10, v["sfcWind"], lat, np.zeros(len(used)))
    share = lambda a: a / np.maximum(a.mean(0), 1e-9)  # noqa: E731
    return at, {"tas": v["tas"] - v["tas"].mean(0), "pr": share(v["rainfall"]), "pet": share(pet)}
