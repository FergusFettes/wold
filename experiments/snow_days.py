"""Days with snow lying, wold's snow rule against HadUK-Grid (snow_days.yaml).

uv run python experiments/snow_days.py HADUK_5KM_FOLDER build|test"""

import csv
import sys
from pathlib import Path

import h5py
import numpy as np

from wold.engine.params import DAYS, VALUE
from wold.engine.water import T_RAIN, T_SNOW, thaw

ROOT, YEARS, STEPS = Path(__file__).parents[1], range(1971, 2026), 20


def cells(folder: Path, part: str):
    """Row and column of the land cells of a part's 100 km squares, and their coordinates."""
    with h5py.File(folder / "tas/tas_hadukgrid_uk_5km_mon_197101-197112.nc") as f:
        e, n = np.meshgrid(f["projection_x_coordinate"][:], f["projection_y_coordinate"][:])
        land = np.abs(np.nan_to_num(f["tas"][0], nan=1e20)) < 1e10
    mine = {r["square_100km"] for r in csv.DictReader(open(ROOT / "checks/data/haduk_split.csv")) if r["part"] == part}
    on = land & np.array([[f"{int(a // 1e5)}_{int(b // 1e5)}" in mine for a, b in zip(*q, strict=True)] for q in zip(e, n, strict=True)])
    return np.nonzero(on), e[on], n[on]


def read(folder: Path, name: str, at) -> np.ndarray:
    """(years, 12, cells); nothing outside the part is kept."""
    out = []
    for y in YEARS:
        with h5py.File(folder / f"{name}/{name}_hadukgrid_uk_5km_mon_{y}01-{y}12.nc") as f:
            v = f[name][:].astype(float)[:, at[0], at[1]]
        out.append(np.where(np.abs(v) < 1e10, v, np.nan))
    return np.stack(out)


def lying(tas, pr):
    """Days a month with snow, months in one row from January of the first year."""
    snow, out = np.zeros(tas.shape[1:]), []
    for t, p in zip(tas, pr, strict=True):
        fall = p * np.clip((T_RAIN - t) / (T_RAIN - T_SNOW), 0, 1) / STEPS
        most, time = thaw(t, 0.0) / STEPS, 0
        for _ in range(STEPS):
            have = snow + fall
            time = time + np.where(have > 0, np.minimum(have / np.maximum(most, 1e-9), 1), 0) / STEPS
            snow = np.maximum(have - most, 0)
        out.append(time * DAYS)
    return np.stack(out)


def winter(v):
    """Sums from July to June, (winters, cells)."""
    return np.concatenate([v[:-1, 6:], v[1:, :6]], 1).sum(1)


def main(folder: str, part: str) -> None:
    folder = Path(folder)
    at, e, n = cells(folder, part)
    tas, pr, seen = (read(folder, k, at) for k in ("tas", "rainfall", "snowLying"))
    mine = lying(tas.reshape(-1, len(e)), pr.reshape(-1, len(e))).reshape(tas.shape)
    ok = np.isfinite(seen) & np.isfinite(mine)
    print(f"{part}: {len(e)} cells, {ok.mean():.0%} of months in both; day spread {VALUE['day_spread']}")
    a, b = winter(np.where(ok, mine, np.nan)), winter(np.where(ok, seen, np.nan))
    high = height(e, n)
    for title, sel in (("under 200 m", high < 200), ("200 to 400 m", (high >= 200) & (high < 400)), ("over 400 m", high >= 400), ("all", high > -99)):
        x, y = np.nanmean(a[:, sel], 0), np.nanmean(b[:, sel], 0)
        good = np.isfinite(x) & np.isfinite(y)
        x, y = x[good], y[good]
        years = [np.corrcoef(p[k], q[k])[0, 1] for p, q in zip(a[:, sel].T, b[:, sel].T, strict=True) if (k := np.isfinite(p) & np.isfinite(q)).sum() > 20 and p[k].std() > 0 and q[k].std() > 0]
        print(f"  {title:13s} {len(x):5d} cells: grid {np.median(y):5.1f} days a year, wold {np.median(x):5.1f}; middle ratio {np.median(x / np.maximum(y, 0.1)):.2f}"
              f" (tenths {np.percentile(x / np.maximum(y, 0.1), [10, 90]).round(2)}); place to place {np.corrcoef(x, y)[0, 1]:.2f}, winter to winter {np.median(years):.2f}")
    print("  by month, all cells: grid", np.nanmean(seen, (0, 2)).round(1), "\n                       wold", np.nanmean(mine, (0, 2)).round(1))
    warm, days = tas.reshape(-1), seen.reshape(-1)
    print("  a month's mean and its days with snow: ", *(f"{t}: {np.nanmean(days[k]):.1f}/{np.nanmean(mine.reshape(-1)[k]):.1f}" for t in range(-3, 9) if (k := (np.round(warm) == t)).sum() > 50))


def height(e, n):
    """Mean ground of a 5 km cell, from the national store."""
    from bog_growth import BRITAIN

    from wold.store import fetch
    z = fetch(BRITAIN, "open", str(Path.home() / "worldtree/personal/wold/out/gb-01851de/natural")).fields["elevation"]
    out = np.full(len(e), np.nan)
    for i, (x, y) in enumerate(zip(e, n, strict=True)):
        r, c = 1229 - int(y // 1000), int(x // 1000)
        box = z[max(r - 2, 0):r + 3, max(c - 2, 0):c + 3]
        if box.size and np.isfinite(box).any():
            out[i] = np.nanmean(box)
    return out


if __name__ == "__main__":
    main(*sys.argv[1:3])
