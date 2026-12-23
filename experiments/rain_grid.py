"""How far HadUK-Grid's rain swings from year to year against gauges, beside TerraClimate's (rain_grid.yaml).

uv run python experiments/rain_grid.py STATIONS HADUK_RAINFALL_FOLDER     under a minute"""

import sys
from pathlib import Path

import h5py
import numpy as np
from old_years import PARTS, against_round, station
from pyproj import Transformer
from rain_stretch import HALVES

from wold.sources import Raw
from wold.sources.records import terraclimate

YEARS = range(1950, 2026)


def monthly(folder: Path, x: float, y: float, name: str = "rainfall") -> dict[int, np.ndarray]:
    """Year: twelve months, at the land cell nearest to each National Grid point."""
    out, at = {}, None
    for year in YEARS:
        with h5py.File(folder / f"{name}_hadukgrid_uk_5km_mon_{year}01-{year}12.nc") as f:
            v = f[name]
            if at is None:
                e, n = f["projection_x_coordinate"][:], f["projection_y_coordinate"][:]
                land = np.isfinite(v[0]) & (np.abs(v[0]) < 1e10)
                far = np.where(land, np.hypot(*np.meshgrid(e - x, n - y)), np.inf)
                at = np.unravel_index(far.argmin(), far.shape)
            out[year] = v[(slice(None), *at)].astype(float)
    return out


def main(stations: str, folder: str) -> None:
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    better = 0
    for part, names in PARTS.items():
        rows = []
        for name in names:
            rain, _, lat, lon = station(Path(stations) / f"{name}.txt")
            t = terraclimate(Raw.default(), lon, lat)
            grids = {"terraclimate": dict(zip(t["years"].tolist(), t["pr"], strict=True)), "haduk": monthly(Path(folder), *to.transform(lon, lat))}
            with np.errstate(all="ignore"):
                seen, r = against_round(rain, True), []
                for g in grids.values():
                    now = against_round(g, True)
                    years = [y for y in sorted(now) if y in seen]
                    s, m = (np.stack([v[y] for y in years]) for v in (seen, now))
                    for months in HALVES.values():
                        ok = np.isfinite(s[:, months]).all(1) & np.isfinite(m[:, months]).all(1)
                        a, b = s[ok][:, months].mean(1), m[ok][:, months].mean(1)
                        r.append((b.std() / a.std(), np.corrcoef(a, b)[0, 1], np.sort(b)[:5].mean() - np.sort(a)[:5].mean()))
            rows.append(r)
            better += all(abs(r[2 + h][0] - 1) < abs(r[h][0] - 1) for h in (0, 1))
        v = np.array(rows)  # stations, source and half, figure
        for i, title in enumerate(f"{g}, {h}" for g in ("TerraClimate", "HadUK-Grid") for h in HALVES):
            q = v[:, i]
            print(f"{part:6s}{title:28s} spread {np.median(q[:, 0]):.2f} ({q[:, 0].min():.2f} to {q[:, 0].max():.2f}), follows {np.median(q[:, 1]):.3f}, five driest {np.median(q[:, 2]):+.3f}")
    print("nearer 1 than TerraClimate in both halves at", better, "stations")


if __name__ == "__main__":
    main(*sys.argv[1:3])
