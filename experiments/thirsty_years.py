"""Do the years' departures in evaporation that the bench draws from, TerraClimate's from 1950, agree with the Met Office's own sun, damp, wind and
warmth? By place, April to September (sun_wind_evaporation.yaml).

uv run python experiments/thirsty_years.py FOLDER_OF_5KM_YEARS     WOLD_RAW_PATH set"""

import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from pyproj import Transformer
from wet_ground import ROOT

from wold.engine.weather import _trend
from wold.sources import Raw
from wold.sources.climate import DAYS, _uk, penman_monteith
from wold.sources.records import terraclimate

SUMMER, FIRST = slice(3, 9), {"tas": 1950, "sun": 1950, "pv": 1961, "sfcWind": 1969}


def years(folder: Path, name: str, x, y) -> np.ndarray:
    """(places, 1950 to 2025, 12); a year not held is the mean of those that are."""
    out = np.full((len(x), 76, 12), np.nan)
    for i in range(FIRST[name] - 1950, 76):
        with h5py.File(folder / name / f"{name}_hadukgrid_uk_5km_mon_{1950 + i}01-{1950 + i}12.nc") as f:
            e, n, v = f["projection_x_coordinate"][:], f["projection_y_coordinate"][:], f[name][:].astype(float)
        good = np.argwhere(np.abs(v[0]) < 1e10)
        near = good[((n[good[:, 0]] - y[:, None]) ** 2 + (e[good[:, 1]] - x[:, None]) ** 2).argmin(1)]
        out[:, i] = v[:, near[:, 0], near[:, 1]].T
    return np.where(np.isfinite(out), out, np.nanmean(out, 1, keepdims=True))


def main(folder: str) -> None:
    rows, raw = list(csv.DictReader(open(ROOT / "experiments/places.csv"))), Raw.default(download=False)
    x, y = (np.array([float(r[k]) for r in rows]) for k in "xy")
    lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
    v = {k: years(Path(folder), k, x, y) for k in FIRST}
    high, low = (_uk(str(raw.get("hadukgrid", f"hadukgrid/{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc")), k) for k in ("tasmax", "tasmin"))
    at = [((x - high[1].c) // high[2]).astype(int), ((high[1].f - y) // high[2]).astype(int)]
    span = (high[0] - low[0])[:, at[1], at[0]].T[:, None].astype(float)
    ours = penman_monteith(v["tas"], span, v["sun"] / DAYS, v["pv"] / 10, v["sfcWind"], lat[:, None], np.zeros((len(x), 1)))[..., SUMMER].sum(-1)
    series = [terraclimate(raw, *q) for q in zip(lon, lat, strict=True)]
    first = series[0]["years"][0]
    theirs = np.stack([s["pet"][:, SUMMER].sum(-1) for s in series])
    n = min(theirs.shape[1], 76 - (first - 1950))
    ours, theirs = ours[:, first - 1950 :][:, :n], theirs[:, :n]
    a, b = (np.stack([q / _trend(q[:, None])[:, 0] for q in k]) if _trend(k[0][:, None]).shape == k[0][:, None].shape else k / k.mean(1, keepdims=True) for k in (ours, theirs))
    when = first + np.arange(n)
    for name, s in (("1969 on, all four held", when >= 1969), ("1950 to 1960, sun and warmth only", when <= 1960)):
        r = [np.corrcoef(p[s], q[s])[0, 1] for p, q in zip(a, b, strict=True)]
        print(f"{name}: {s.sum()} summers; likeness, middle place {np.median(r):.2f}, least {min(r):.2f}; spread between years {np.median(a[:, s].std(1)):.3f} new form, {np.median(b[:, s].std(1)):.3f} TerraClimate")
    for t in (1955, 1959, 1975, 1976, 1984, 1995, 2003, 2018, 2022):
        if t in when:
            print(f"  {t}: summer's asking over a common year's, middle place: {np.median(a[:, when == t]):.2f} new form, {np.median(b[:, when == t]):.2f} TerraClimate")


if __name__ == "__main__":
    main(*sys.argv[1:2])
