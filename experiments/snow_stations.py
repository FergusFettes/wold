"""Days a month with snow lying, and how deep, by drawn days against the building stations of the Met Office (snow_days.yaml).

uv run python experiments/snow_stations.py CEDA      CEDA: the folder that holds midas/ and haduk-5km/"""

import csv
import gzip
import sys
from pathlib import Path

import h5py
import numba as nb
import numpy as np
from day_spread import days
from snow_days import LEAST_MM, OFF, RAW, SHARE, SPREAD, drawn

from wold.engine.params import VALUE
from wold.engine.water import T_RAIN, T_SNOW

ROOT, YEARS = Path(__file__).parents[1], range(1971, 2026)
DENSITY = 120.0  # kg/m3: Spencer 2016, p. 79, best of 100 to 180 at five Scottish stations, Braemar and Dalwhinnie among them; 100 to 150 measured in Teesdale (Archer 1981, there)
LEAST_DAYS, LEAST_MONTHS = 25, 30  # a month needs so many readings, a station so many winter months
WINTER = (10, 11, 12, 1, 2, 3, 4)


def depths(folder: Path) -> dict:
    """Snow depth by day, cm, the deepest where a day has several rows."""
    got = {}
    for p in sorted(folder.glob("*.csv.gz")):
        if int(p.name[-11:-7]) < YEARS[0]:
            continue
        rows = gzip.open(p, "rt", encoding="latin1").read().splitlines()
        for r in csv.DictReader(rows[rows.index("data") + 1 :]):
            if r["ob_end_time"] != "end data" and r.get("snow_depth") not in (None, "", "NA"):
                y, m, d = map(int, r["ob_end_time"][:10].split("-"))
                got[y, m, d] = max(got.get((y, m, d), 0.0), float(r["snow_depth"]))
    return got


@nb.njit(cache=True)
def by_day(tas, pr, noise, share, spread, melt, low, high, least):
    """Snow at the end of each drawn day, mm of water, (members, months, 31), through all the months in their order."""
    out = np.zeros(noise.shape)
    for m in range(noise.shape[0]):
        snow = 0.0
        for k in range(noise.shape[1]):
            for d in range(31):
                if share[m, k, d] <= 0:
                    continue
                t = tas[k] + spread * noise[m, k, d]
                snow += pr[k] * share[m, k, d] * min(max((high - t) / (high - low), 0.0), 1.0)
                snow = max(snow - melt * max(t, 0.0), 0.0)
                out[m, k, d] = snow
    return out


def group(r: dict) -> str:
    x, y, z = float(r["x"]), float(r["y"]), float(r["height_m"])
    if y < 400e3 and z < 200:
        return "lowland south"
    if y < 700e3 and z >= 300:
        return "uplands"
    if y >= 700e3 and z < 420 and x < 340e3:
        return "Highland glens"
    return ""


def main(ceda: str) -> None:
    ceda, months = Path(ceda), [(y, m) for y in YEARS for m in range(1, 13)]
    at = [r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv")) if r["part"] == "build" and group(r)]
    where = {p.name[:5]: p.name for p in (ceda / "midas/daily-weather").iterdir()}
    at = [r for r in at if r["src_id"].zfill(5) in where and (ceda / "midas/daily-temperature" / where[r["src_id"].zfill(5)]).exists()]
    rain = np.empty((len(months), len(at)))
    for y in YEARS:
        with h5py.File(ceda / f"haduk-5km/rainfall/rainfall_hadukgrid_uk_5km_mon_{y}01-{y}12.nc") as f:
            i = [int(np.abs(f["projection_y_coordinate"][:] - float(r["y"])).argmin()) for r in at]
            j = [int(np.abs(f["projection_x_coordinate"][:] - float(r["x"])).argmin()) for r in at]
            v = f["rainfall"][:].astype(float)[:, i, j]
        rain[(y - YEARS[0]) * 12 :][:12] = np.where(np.abs(v) < 1e10, v, np.nan)
    length = np.array([[31, 28 + (y % 4 == 0), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] for y in YEARS]).ravel()
    noise = drawn(len(months))
    share = np.interp(SPREAD * noise, OFF, SHARE)
    share[:, np.arange(31) >= length[:, None]] = 0
    share /= share.sum(-1, keepdims=True)
    rows, cold = [], []
    for s, r in enumerate(at):
        name = where[r["src_id"].zfill(5)]
        seen, warm = depths(ceda / "midas/daily-weather" / name), days(ceda / "midas/daily-temperature" / name)
        t, have = np.full(len(months), np.nan), [[] for _ in months]
        air = [[] for _ in months]
        for d, v in warm.items():
            if d.year in YEARS:
                air[(d.year - YEARS[0]) * 12 + d.month - 1].append(v)
        for (y, m, _), v in seen.items():
            if y in YEARS:
                have[(y - YEARS[0]) * 12 + m - 1].append(v)
        t = np.array([np.mean(v) if len(v) >= LEAST_DAYS else np.nan for v in air])
        usual = np.array([np.nanmean(t[k::12]) if np.isfinite(t[k::12]).any() else np.nan for k in range(12)])
        full = np.where(np.isfinite(t), t, np.tile(usual, len(YEARS)))  # carries the snow over months without readings; they are not scored
        ok = np.array([m in WINTER and np.isfinite(t[k]) and np.isfinite(rain[k, s]) and len(have[k]) >= LEAST_DAYS for k, (_, m) in enumerate(months)])
        if ok.sum() < LEAST_MONTHS or not np.isfinite(full).all():
            continue
        mm = by_day(full, np.nan_to_num(rain[:, s]), noise, share, SPREAD, VALUE["melt_open"], T_SNOW, T_RAIN, LEAST_MM)
        lies = mm >= LEAST_MM
        mine = lies.sum(-1).mean(0)
        real = np.array([np.mean(np.array(v) >= 1) * n if v else np.nan for v, n in zip(have, length, strict=True)])
        deep = np.concatenate([[q for q in v if q >= 1] for v, k in zip(have, ok, strict=True) if k])
        deep_mine = mm[:, ok][lies[:, ok]] / DENSITY * 100
        a_year = lambda v: 7 * v[ok].mean()  # noqa: E731, B023
        rows.append((group(r), r["file"], float(r["height_m"]), int(ok.sum()), a_year(real), a_year(mine), np.median(deep) if len(deep) else np.nan, np.median(deep_mine) if deep_mine.size else np.nan))
        cold += [(group(r), t[k], real[k], mine[k]) for k in np.flatnonzero(ok)]
    print(f"drawn days hold {RAW} of the last; density {DENSITY:.0f} kg/m3")
    for g in ("lowland south", "uplands", "Highland glens"):
        q = [v for v in rows if v[0] == g]
        for v in sorted(q, key=lambda v: v[2]):
            print(f"  {v[1][:34]:34s} {v[2]:4.0f} m, {v[3]:3d} months: days a winter {v[4]:5.1f} seen, {v[5]:5.1f} wold; middle depth {v[6]:4.0f} and {v[7]:4.1f} cm")
        s = np.array([v[4:] for v in q])
        print(f"{g}, {len(q)} stations: days {np.median(s[:, 1] / np.maximum(s[:, 0], 0.1)):.2f} of those seen, {np.median(s[:, 0]):.1f} seen; depth {np.nanmedian(s[:, 3] / s[:, 2]):.2f} of the middle depth seen")
        for lo, hi in ((-9, -1), (-1, 1), (1, 3), (3, 5)):
            c = np.array([v[1:] for v in cold if v[0] == g and lo <= v[1 - 0] < hi]).reshape(-1, 3)
            if len(c) >= 10:
                print(f"    months of {lo} to {hi} C, {len(c)}: {c[:, 1].mean():.1f} days seen, {c[:, 2].mean():.1f} wold")


if __name__ == "__main__":
    main(*sys.argv[1:])
