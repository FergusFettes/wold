"""When each square of the Fens first stood in water, by the sea and the old ground (fen_floor.yaml).

uv run python experiments/fen_drown.py FEN_FLOOR.npz ICE6G_FOLDER TIDES.nc OUT.csv [DATES.csv]     DATES: basal dates to lay beside it, build only"""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer

KA, WASH = np.arange(0, 12.01, 0.5), (0.3, 53.0)
LOW_M = 5.0


def sea(folder: Path, lon, lat) -> np.ndarray:
    """Sea against today's at each age and place, m; the model's height today less its height then."""
    z = [xr.open_dataset(folder / f"I6_C.VM5a_10min.{k:g}.domain.nc")["Topo"].interp(lon=xr.DataArray(lon), lat=xr.DataArray(lat)).values for k in KA]
    return z[0] - np.array(z)


def reached(level, ground):
    """The latest age (years ago) at which water first came up to the ground and stayed, NaN if it never does."""
    out = np.full(len(ground), np.nan)
    for i, g in enumerate(ground):
        v = level[:, i]
        if v[0] < g:
            continue
        k = next((j for j in range(1, len(KA)) if v[j] < g), None)
        out[i] = KA[-1] * 1000 if k is None else 1000 * np.interp(g, [v[k], v[k - 1]], [KA[k], KA[k - 1]])
    return out


def main(floor: str, ice: str, tides: str, out: str, dates: str = "") -> None:
    d = np.load(floor)
    e, n = np.meshgrid(d["east"], d["north"])
    k = np.isfinite(d["ground"]) & (d["ground"] < LOW_M)
    e, n, g, wide = e[k], n[k], d["ground"][k].astype(float), d["known_to"][k].astype(float)
    back = Transformer.from_crs(27700, 4326, always_xy=True)
    t = xr.open_dataset(tides)
    far = np.hypot((t["nav_lon"].values - WASH[0]) * np.cos(np.radians(WASH[1])), t["nav_lat"].values - WASH[1])
    far[~np.isfinite(t["MHWS"].values) | (t["MHWS"].values == 0)] = np.inf
    high = float(t["MHWS"].values.flat[far.argmin()])
    lon, lat = back.transform(e, n)
    level = sea(Path(ice), lon, lat)
    print(f"springs {high:.2f} m over mean sea, {far.min() * 111:.0f} km from the Wash's middle; sea at 7,000 years {np.median(level[14]):.1f} m, 5,000 {np.median(level[10]):.1f}, 3,000 {np.median(level[6]):.1f}")
    early, late = reached(level + high, g), reached(level, g)
    mid = (early + np.where(np.isfinite(late), late, 0)) / 2
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("east north old_ground_m known_to_m wet_by_springs wet_by_mean_sea forecast".split())
        w.writerows([int(a), int(b), round(c, 2), round(x, 2), *("" if not np.isfinite(v) else round(v) for v in (p, q, r))] for a, b, c, x, p, q, r in zip(e, n, g, wide, early, late, mid, strict=True))
    print(f"{len(g)} squares under {LOW_M:g} m; ever wet by springs {np.isfinite(early).mean():.0%}, by mean sea {np.isfinite(late).mean():.0%}; file {hashlib.sha256(Path(out).read_bytes()).hexdigest()[:16]}")
    for a in range(9000, 0, -1000):
        print(f"  {a} years ago: wet {np.nanmean(np.where(np.isfinite(early), early, -1) >= a):.2f} of squares by springs, {np.mean(np.where(np.isfinite(late), late, -1) >= a):.2f} by mean sea, {np.mean(np.where(np.isfinite(mid), mid, -1) >= a):.2f} forecast")
    if dates:
        for r in csv.DictReader(open(dates)):
            if r["cal95_oldest_bp"] and r["elev_min_m_od"]:
                x, y, h = float(r["ngr_easting_m"]), float(r["ngr_northing_m"]), float(r["elev_min_m_od"])
                one = sea(Path(ice), *(np.array([v]) for v in back.transform(x, y)))
                i = np.hypot(e - x, n - y).argmin()
                print(f"  {r['site']}, {r['context_class']}, dated {r['cal95_youngest_bp']} to {r['cal95_oldest_bp']}: at the sample's own {h:.2f} m springs come {reached(one + high, [h])[0]:.0f}, mean sea {reached(one, [h])[0]:.0f}; the square's old ground {g[i]:.1f} m, forecast {mid[i]:.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:6])
