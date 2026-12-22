"""Monthly temperature and rain for the nine Swiss sites of Huber 2019 (thesis, ch. 3, table S5), for weald's test.

uv run python experiments/swiss.py out/swiss

Climate: MeteoSwiss normals on a 1 km grid, 1961-1990 and 1991-2020. The table gives a site to 0.1 degree, which spans kilometres of
relief, so a site is the mean of the 1 km cells within that rounding whose height (DHM25/200 m) is nearest its own: those within 75 m, or the
five nearest. The table's yearly means are a check and set nothing."""

import csv
import sys
import zipfile
from pathlib import Path

import numpy as np
import xarray as xr

RAW = Path("data/raw")
NORMALS = "meteoswiss/{}normm{}_ch01r.swiss.lv95_{}0101000000_{}1201000000.nc"
PERIODS = {"1961-1990": ("6190", 1961), "1991-2020": ("9120", 1991)}
# lat, lon, m, yearly mean degC, yearly mm, plant-available water mm: Huber 2019, table S5
SITES = {
    "Bever": (46.6, 9.9, 1712, 1.5, 841, 100), "Grande Dixence": (46.1, 7.4, 2166, 1.2, 1016, 100), "Davos": (46.8, 9.8, 1590, 3.0, 1007, 100),
    "Adelboden": (46.5, 7.6, 1325, 5.5, 1351, 150), "Huttwil": (47.1, 7.8, 638, 8.1, 1290, 200), "Bern": (46.9, 7.4, 570, 8.4, 1006, 200),
    "Schaffhausen": (47.7, 8.6, 400, 8.6, 882, 150), "Basel": (47.5, 7.6, 317, 9.2, 784, 150), "Sion": (46.2, 7.4, 542, 9.7, 597, 150),
}
NEAR_M, ROUNDING, AT_LEAST = 75.0, 0.06, 5  # half of 0.1 degree, and a little for the cell's own size


def heights(n, e):
    """Mean of the 200 m model over each 1 km cell (centres n, e in LV95)."""
    with zipfile.ZipFile(RAW / "dhm25/dhm200.zip") as z:
        lines = z.read("DHM200.asc").decode().split("\n")
    head = {k.lower(): float(v) for k, v in (line.split() for line in lines[:6])}
    nc, nr, res = int(head["ncols"]), int(head["nrows"]), head["cellsize"]
    a = np.array(" ".join(lines[6:]).split(), float).reshape(nr, nc)
    a[a == head["nodata_value"]] = np.nan
    x = head["xllcorner"] + 2e6 + (np.arange(nc) + 0.5) * res
    y = head["yllcorner"] + 1e6 + (nr - np.arange(nr) - 0.5) * res
    out = np.full((len(n), len(e)), np.nan)
    for i, v in enumerate(n):
        r = np.abs(y - v) <= 500
        for j, w in enumerate(e):
            c = np.abs(x - w) <= 500
            if r.any() and c.any() and np.isfinite(b := a[np.ix_(r, c)]).any():
                out[i, j] = np.nanmean(b)
    return out


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    got = {}
    for period, (tag, year) in PERIODS.items():
        for v in "tr":
            d = xr.open_dataset(RAW / NORMALS.format(v, tag, year, year), decode_times=False)
            got[period, v] = d[f"{v.upper()}normM{tag}"].values
    lat, lon = d["lat"].values, d["lon"].values
    z = heights(d["N"].values, d["E"].values)
    rows = []
    print("site, m: cells, their heights | year: this grid, 1961-1990 and 1991-2020 | Huber's table")
    for name, (la, lo, m, ta, ppa, store) in SITES.items():
        ok = (np.abs(lat - la) <= ROUNDING) & (np.abs(lon - lo) <= ROUNDING) & np.isfinite(z) & np.isfinite(got["1961-1990", "t"][0])
        off = np.where(ok, np.abs(z - m), np.inf)
        use = off <= max(NEAR_M, np.sort(off.ravel())[AT_LEAST - 1])
        year = {}
        for period in PERIODS:
            t, r = (got[period, v][:, use] for v in "tr")
            days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
            year[period] = (t.mean(1) @ days / days.sum(), r.mean(1).sum(), (t * days[:, None]).sum(0) / days.sum(), r.sum(0))
            for k in range(12):
                rows.append({"site": name, "period": period, "month": k + 1, "tas_degC": round(float(t[k].mean()), 2), "pr_mm": round(float(r[k].mean()), 1),
                             "lat": la, "elevation_m": m, "cells": int(use.sum()), "cell_height_m": round(float(z[use].mean())), "huber_store_mm": store})
        a, b = year.values()
        print(f"{name:15s}{m:5d}: {use.sum():3d}, {z[use].min():.0f} to {z[use].max():.0f} | {a[0]:4.1f} ({a[2].min():.1f} to {a[2].max():.1f}) and {b[0]:4.1f} degC, "
              f"{a[1]:.0f} ({a[3].min():.0f} to {a[3].max():.0f}) and {b[1]:.0f} mm | {ta} degC, {ppa} mm | off {a[0] - ta:+.1f}, {a[1] / ppa - 1:+.0%}; {b[0] - ta:+.1f}, {b[1] / ppa - 1:+.0%}")
    with (out / "climate.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
