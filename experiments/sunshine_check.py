"""The store's sunshine (CHELSA) against the Met Office's hours of sun turned to MJ by FAO-56's rule, 0.25 + 0.5 n/N of the sun over the air (sunshine_check.yaml).

uv run python experiments/sunshine_check.py STORE     WOLD_RAW_PATH set. Seconds"""

import sys

import numpy as np
import rasterio
from pyproj import Transformer

from wold.history.climate import MONTH_DAY
from wold.sources import Raw
from wold.sources.climate import extraterrestrial
from wold.store import fetch, load_manifest

SUN = "hadukgrid/sun_hadukgrid_uk_1km_mon-30y_198101-201012.nc"
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
GROWING = slice(3, 9)  # April to September
BOXES = {"Britain": (0, 0, 660, 1230), "Breckland": (568, 272, 618, 322), "south of 300 km": (0, 0, 660, 300), "Highlands": (0, 700, 300, 900)}  # km


def daylight(lat, day):
    down = 0.409 * np.sin(2 * np.pi * day / 365 - 1.39)
    return 24 / np.pi * np.arccos(np.clip(-np.tan(np.radians(lat)) * np.tan(down), -1, 1))


def mean(v, months=slice(None)):
    return (v[..., months] * DAYS[months]).sum(-1) / DAYS[months].sum()


def main(store: str) -> None:
    f = fetch(load_manifest(store, "open")["bounds"], "open", store).fields
    ours = f["rsds"]
    ny, nx = ours.shape[:2]
    y, x = np.mgrid[ny - 0.5 : 0 : -1, 0.5 : nx]  # km
    with rasterio.open(f"netcdf:{Raw.default(download=False).find(SUN)}:sun") as s:
        z, b = s.read(masked=True).filled(np.nan).astype(float), s.bounds
    hours = np.moveaxis(z[:, ((b.top - y * 1000) // 1000).astype(int), ((x * 1000 - b.left) // 1000).astype(int)], 0, -1)
    lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x * 1000, y * 1000)[1]
    share = np.stack([hours[..., k] / DAYS[k] / daylight(lat, MONTH_DAY[k]) for k in range(12)], -1)
    theirs = (0.25 + 0.5 * np.minimum(share, 1)) * extraterrestrial(lat, MONTH_DAY)
    land = (np.nan_to_num(f["land_fraction"]) >= 0.5) & np.isfinite(theirs).all(-1)
    for name, (w, s, e, n) in BOXES.items():
        q = land & (x > w) & (x < e) & (y > s) & (y < n)
        print(f"{name:16} {q.sum():6} squares, MJ/m2/day: year {mean(ours)[q].mean():.2f}, by hours {mean(theirs)[q].mean():.2f}; April to September {mean(ours, GROWING)[q].mean():.2f}, {mean(theirs, GROWING)[q].mean():.2f}; ours over theirs by month {(ours[q].mean(0) / theirs[q].mean(0)).round(2).tolist()}")
    v = mean(ours)[land]
    print("year over Britain, 0 5 50 95 100 %:", np.percentile(v, [0, 5, 50, 95, 100]).round(2), "| squares, r", np.corrcoef(v, mean(theirs)[land])[0, 1].round(2))


if __name__ == "__main__":
    main(*sys.argv[1:])
