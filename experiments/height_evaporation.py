"""wold's potential evaporation and rain against COSMOS-UK stations, by height (height_evaporation.yaml).

uv run python experiments/height_evaporation.py CEDA_FOLDER CACHE     under a minute; the first run fetches"""

import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyproj import Transformer

from wold.sources.climate import hargreaves, penman_monteith, thornthwaite

BASE = "https://cosmos-api.ceh.ac.uk/collections/1D/locations"
OLD = Path.home() / "worldtree/personal/sim/data/raw/hadukgrid"
YEARS = np.arange(2015, 2026)
LENGTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def ask(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "wold"}), timeout=90) as r:
        return r.read()


def monthly(name: str, folder: Path, names: tuple = ("ta", "pe", "precip")) -> dict[str, np.ndarray] | None:
    """(years, 12) of warmth, degC, and of evaporation and rain, mm a day. None where the service fails twice."""
    p = folder / f"{name}.json"
    for _ in range(2):
        if not p.exists():
            try:
                p.write_bytes(ask(f"{BASE}/{name}?datetime=2015-01-01T00:00:00Z/2025-12-31T00:00:00Z&parameter-name=" + ",".join(names)))
            except urllib.error.HTTPError as no:
                print(f"{name}: {no}")
    if not p.exists():
        return None
    out = {k: np.full((len(YEARS), 12), np.nan) for k in names}
    for c in json.loads(p.read_text())["coverages"]:
        for k, v in c["ranges"].items():
            s = pd.Series(np.array(v["values"], float), pd.to_datetime(c["domain"]["axes"]["t"]["values"])).dropna()
            for (y, m), g in s.groupby([s.index.year, s.index.month]):
                if k in out and y in YEARS and len(g) >= (20 if k != "precip" else 27):
                    out[k][y - YEARS[0], m - 1] = g.mean()
    return out


def grid_rain(ceda: Path, x, y) -> np.ndarray:
    out = []
    for i, year in enumerate(YEARS):
        with h5py.File(ceda / f"haduk-5km/rainfall/rainfall_hadukgrid_uk_5km_mon_{year}01-{year}12.nc") as f:
            if i == 0:
                e, n = np.meshgrid(f["projection_x_coordinate"][:], f["projection_y_coordinate"][:])
                far = np.where(np.abs(np.nan_to_num(f["rainfall"][0], nan=1e20)) < 1e10, 0, 1e9) + np.hypot(e - x[:, None, None], n - y[:, None, None])
                r, c = np.unravel_index(far.reshape(len(x), -1).argmin(1), e.shape)
            out.append(f["rainfall"][:].astype(float)[:, r, c])
    return np.stack(out).transpose(2, 0, 1)


def physical(ceda: Path, x, y, z, lat, both) -> dict[str, np.ndarray]:
    """FAO's form at each station: on the 5 km grids of the months the station has, with the day's range from the averages; and on the 1 km averages alone."""
    def look(path, name):
        with h5py.File(path) as f:
            e, n = f["projection_x_coordinate"][:], f["projection_y_coordinate"][:]
            r, c = (np.abs(k[:, None] - v[None]).argmin(0) for k, v in ((n, y), (e, x)))
            v = f[name][:].astype(float)[:, r, c].T
        return np.where(np.abs(v) < 1e10, v, np.nan)

    base = {k: look(ceda.parent / f"hadukgrid/{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc", k) if (ceda.parent / f"hadukgrid/{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc").exists()
            else look(OLD / f"{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc", k) for k in ("tas", "tasmax", "tasmin", "sun", "pv", "sfcWind")}
    span = base["tasmax"] - base["tasmin"]
    out = {"FAO 56, averages, 1 km": penman_monteith(base["tas"], span, base["sun"] / LENGTH, base["pv"] / 10, base["sfcWind"], lat, z)}
    years = {k: np.stack([look(ceda / f"haduk-5km/{k}/{k}_hadukgrid_uk_5km_mon_{q}01-{q}12.nc", k) for q in YEARS], 1) for k in ("tas", "sun", "pv", "sfcWind")}
    m = {k: np.nanmean(np.where(both, v, np.nan), 1) for k, v in years.items()}
    return out | {"FAO 56, same months, 5 km": penman_monteith(m["tas"], span, m["sun"] / LENGTH, m["pv"] / 10, m["sfcWind"], lat, z)}


def main(ceda: str, cache: str) -> None:
    folder = Path(cache)
    for p in (folder, folder.with_name(folder.name + "-range")):
        p.mkdir(parents=True, exist_ok=True)
    sites = [q for q in json.loads(ask(BASE))["features"] if {"ta", "pe", "precip"} <= set(q["properties"]["parameter-name"])]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda q: monthly(q["id"], folder), sites))
    sites, got = zip(*[(q, g) for q, g in zip(sites, got, strict=True) if g], strict=True)
    lat, lon = np.array([q["geometry"]["coordinates"] for q in sites]).T
    x, y = (np.array(v) for v in Transformer.from_crs(4326, 27700, always_xy=True).transform(lon, lat))
    z = np.array([q["properties"]["siteInfo"]["altitude"]["value"] for q in sites], float)
    ta, pe, rain = (np.stack([g[k] for g in got]) for k in ("ta", "pe", "precip"))
    both = np.isfinite(ta) & np.isfinite(pe)
    ta, pe = (np.nanmean(np.where(both, v, np.nan), 1) for v in (ta, pe))
    wold, real = thornthwaite(ta, lat), pe * LENGTH
    there = grid_rain(Path(ceda), x, y)
    on = np.isfinite(rain) & np.isfinite(there)
    ratio = np.where(on, there, 0).sum((1, 2)) / np.where(on, rain * LENGTH, 0).sum((1, 2))
    wet = np.nanmean(there, 1).sum(1)
    ok = np.isfinite(real).all(1) & np.isfinite(wold).all(1)
    warm, cold = [3, 4, 5, 6, 7, 8], [9, 10, 11, 0, 1, 2]
    print(f"{ok.sum()} of {len(sites)} stations with every month")
    for t, s in (("under 100 m", z < 100), ("100 to 200", (z >= 100) & (z < 200)), ("200 to 300", (z >= 200) & (z < 300)), ("over 300", z >= 300), ("rain under 800", wet < 800), ("800 to 1500", (wet >= 800) & (wet < 1500)), ("over 1500", wet >= 1500)):
        s = s & ok
        if s.any():
            a, b = wold[s], real[s]
            print(f"  {t:15s} {s.sum():2d}: yearly, station {np.median(b.sum(1)):.0f} mm, wold {np.median(a.sum(1)):.0f}, wold over station {np.median(a.sum(1) / b.sum(1)):.2f} (quarters {np.percentile(a.sum(1) / b.sum(1), 25):.2f}, {np.percentile(a.sum(1) / b.sum(1), 75):.2f}); April to September {np.median(a[:, warm].sum(1) / b[:, warm].sum(1)):.2f}, October to March {np.median(a[:, cold].sum(1) / b[:, cold].sum(1)):.2f}; grid rain over station {np.median(ratio[s]):.2f} ({ratio[s].min():.2f} to {ratio[s].max():.2f})")
    with ThreadPoolExecutor(4) as ex:
        range_ = list(ex.map(lambda q: monthly(q["id"], folder.with_name(folder.name + "-range"), ("ta_max", "ta_min")), sites))
    top, low = (np.stack([np.full((len(YEARS), 12), np.nan) if g is None else g[k] for g in range_]) for k in ("ta_max", "ta_min"))
    har = hargreaves(ta, np.nanmean(np.where(both, top - low, np.nan), 1), lat)
    fine = ok & np.isfinite(har).all(1)
    print(f"Hargreaves, {fine.sum()} stations")
    for t, s in (("under 100 m", z < 100), ("100 to 200", (z >= 100) & (z < 200)), ("200 to 300", (z >= 200) & (z < 300)), ("over 300", z >= 300), ("over 1500 mm", wet >= 1500)):
        s = s & fine
        r = har[s].sum(1) / real[s].sum(1)
        print(f"  {t:15s} {s.sum():2d}: over station {np.median(r):.2f} (quarters {np.percentile(r, 25):.2f}, {np.percentile(r, 75):.2f}); April to September {np.median(har[s][:, warm].sum(1) / real[s][:, warm].sum(1)):.2f}, October to March {np.median(har[s][:, cold].sum(1) / real[s][:, cold].sum(1)):.2f}")
    print("  by month:", " ".join(f"{v:.2f}" for v in np.median(har[fine] / real[fine], 0)))
    print(f"  spread of yearly miss over all stations: Thornthwaite {np.std(np.log(wold[fine].sum(1) / real[fine].sum(1))):.3f}, Hargreaves {np.std(np.log(har[fine].sum(1) / real[fine].sum(1))):.3f}")
    how = {"Thornthwaite": wold, "Hargreaves": har} | physical(Path(ceda), x, y, z, lat, both)
    high = {"under 100 m": z < 100, "100 to 200": (z >= 100) & (z < 200), "200 to 300": (z >= 200) & (z < 300), "over 300": z >= 300, "over 1500 mm": wet >= 1500}
    all_ = ok & np.all([np.isfinite(v).all(1) for v in how.values()], 0)
    print(f"all forms, {all_.sum()} stations: over the station's year, middle of each band;  months, middle station;  spread")
    for t, v in how.items():
        r = v.sum(1) / real.sum(1)
        print(f"  {t:26s}", " ".join(f"{k} {np.median(r[all_ & s]):.2f}," for k, s in high.items()), "|", " ".join(f"{q:.2f}" for q in np.median(v[all_] / real[all_], 0)), f"| {np.std(np.log(r[all_])):.3f}")
    print("  by month, wold over station, middle station:", " ".join(f"{v:.2f}" for v in np.median(wold[ok] / real[ok], 0)))
    print("  highest and wettest stations: id, height, grid rain, station's evaporation, wold's, grid rain over station")
    for i in np.argsort(-z)[:12]:
        print(f"    {sites[i]['id']:6s} {z[i]:4.0f} m {wet[i]:5.0f} {real[i].sum():4.0f} {wold[i].sum():4.0f} {ratio[i]:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
