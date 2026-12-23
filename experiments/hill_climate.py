"""The store's warmth and rain at MIDAS stations by height (hill_climate.yaml).

uv run python experiments/hill_climate.py STORE CEDA_FOLDER build     about a minute"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from day_rain import rain
from day_spread import days
from wet_ground import ROOT

from wold.store import fetch

YEARS, NORMAL = np.arange(1960, 2026), slice(21, 51)
LENGTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def months(job):
    """Station months, (years, 12): the mean day's warmth, or the month's rain; NaN where days are missing."""
    folder, kind = job
    got = {}
    for d, v in (days(folder) if kind == "tas" else rain(folder)).items():
        got.setdefault((d.year, d.month), []).append(v)
    out = np.full((len(YEARS), 12), np.nan)
    for (y, m), v in got.items():
        if YEARS[0] <= y <= YEARS[-1] and len(v) >= (25 if kind == "tas" else int(LENGTH[m - 1])):
            out[y - YEARS[0], m - 1] = np.mean(v) if kind == "tas" else np.sum(v)
    return out


def grid(folder: Path, name: str, x, y) -> np.ndarray:
    """(stations, years, 12) of the 5 km grid, at the nearest cell with land within 5 km."""
    out = []
    for k, year in enumerate(YEARS):
        with h5py.File(folder / f"{name}/{name}_hadukgrid_uk_5km_mon_{year}01-{year}12.nc") as f:
            if k == 0:
                e, n = np.meshgrid(f["projection_x_coordinate"][:], f["projection_y_coordinate"][:])
                far = np.where(np.abs(np.nan_to_num(f[name][0], nan=1e20)) < 1e10, 0, 1e9) + np.hypot(e - x[:, None, None], n - y[:, None, None])
                r, c = np.unravel_index(far.reshape(len(x), -1).argmin(1), e.shape)
            out.append(f[name][:].astype(float)[:, r, c])
    return np.stack(out).transpose(2, 0, 1)


def main(store: str, ceda: str, part: str) -> None:
    ceda, f = Path(ceda), fetch([0, 0, 660_000, 1_230_000], "open", store).fields
    deal = {r["src_id"].zfill(5): r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv")) if r["part"] == part}
    for kind, folder, name in (("tas", "daily-temperature", "tas"), ("pr", "daily-rain", "rainfall")):
        at = [p for p in sorted((ceda / "midas" / folder).iterdir()) if p.name[:5] in deal]
        x, y, z = (np.array([float(deal[p.name[:5]][k]) for p in at]) for k in ("x", "y", "height_m"))
        with ProcessPoolExecutor(3) as ex:
            seen = np.stack(list(ex.map(months, [(p, kind) for p in at], chunksize=2)))
        g = grid(ceda / "haduk-5km", name, x, y)
        r, c = 1229 - (y // 1000).astype(int), (x // 1000).astype(int)
        mine, ground = f[kind][r, c].astype(float), f["elevation"][r, c].astype(float)
        both = np.isfinite(seen)
        g_own = np.where(both, g, np.nan)
        usual = np.nanmean(g[:, NORMAL], 1)
        enough = (both.sum(1) >= 5).all(1) & np.isfinite(mine).all(1)
        if kind == "tas":
            real = usual + np.nanmean(seen - g_own, 1)
            miss = (mine - real).mean(1)
            worst, unit, marks = np.abs(mine - real).max(1), "degC", (0.25, 0.5)
        else:
            real = usual * np.nansum(seen, 1) / np.nansum(g_own, 1)
            miss = np.log(mine.sum(1) / real.sum(1))
            worst, unit, marks = np.abs(np.log(mine / real)).max(1), "log ratio", (0.10, 0.15)
        print(f"{kind}: {enough.sum()} of {len(at)} stations with 5 of every month")
        for t, s in (("under 200 m", z < 200), ("200 to 400 m", (z >= 200) & (z < 400)), ("over 400 m", z >= 400)):
            s = s & enough
            if s.any():
                print(f"  {t:13s} {s.sum():3d}: mean miss {miss[s].mean():+.3f} {unit}, middle size {np.median(np.abs(miss[s])):.3f}; within {marks[0]} {np.mean(np.abs(miss[s]) <= marks[0]):.0%}, {marks[1]} {np.mean(np.abs(miss[s]) <= marks[1]):.0%}; worst month, middle station {np.median(worst[s]):.2f}")
        over = z - ground
        s = enough & (z >= 200)
        slope = np.polyfit(over[s], miss[s], 1)[0]
        print(f"  over 200 m the miss changes by {-slope:+.4f} {unit} as the station stands a metre higher over its square (stations stand {np.percentile(over[s], [10, 50, 90]).round(0)} m over)")
        for i in np.argsort(-np.abs(np.where(s, miss, 0)))[:4]:
            print(f"    {deal[at[i].name[:5]]['name'][:26]:26s} {z[i]:4.0f} m, {over[i]:+4.0f} over its square: {miss[i]:+.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
