"""Days with snow lying, wold's snow rule against HadUK-Grid (snow_days.yaml).

uv run python experiments/snow_days.py HADUK_5KM_FOLDER build|test [days|rain]

`days` draws each day's warmth round the month's mean; `rain` lays less of the month's rain on its cold days as well"""

import csv
import sys
from pathlib import Path

import h5py
import numba as nb
import numpy as np

from wold.engine.params import DAYS, VALUE
from wold.engine.water import T_RAIN, T_SNOW, thaw

ROOT, YEARS, STEPS = Path(__file__).parents[1], range(1971, 2026), 20
SPREAD, RAW, LEAST_MM = 2.70, 0.77, 1.0  # day_spread.py: 0.77 leaves 0.70 from day to day within a month; the least is a prior, about 1 cm

# day_rain.py: a day's rain over the month's mean day, by its warmth over the month's mean, degC
OFF = np.array([-5.5, -3.75, -2.25, -0.75, 0.75, 2.25, 3.75, 5.5])
SHARE = np.array([0.35, 0.48, 0.70, 0.88, 1.11, 1.32, 1.49, 1.63])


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


@nb.njit(parallel=True, cache=True)
def lying_by_day(tas, pr, noise, share, days, spread, melt, low, high, least):
    """As `lying`, on drawn days: noise is (members, months, 31), of unit spread, and share each day's part of the month's rain."""
    months, cells = tas.shape
    out = np.zeros((months, cells))
    for c in nb.prange(cells):
        for m in range(noise.shape[0]):
            snow = 0.0
            for k in range(months):
                n = days[k]
                for d in range(n):
                    t = tas[k, c] + spread * noise[m, k, d]
                    snow += pr[k, c] * share[m, k, d] * min(max((high - t) / (high - low), 0.0), 1.0)
                    snow = max(snow - melt * max(t, 0.0), 0.0)
                    out[k, c] += (snow >= least) / noise.shape[0]
    return out


def drawn(months: int, members: int = 12, seed: int = 0) -> np.ndarray:
    """Days that come in spells, each month's mean taken out and the spread set to 1."""
    # PERSIST is what is left once a month's mean is out; the series it comes from holds on a little longer
    e = np.random.default_rng(seed).normal(size=(members, months * 31))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    for i in range(1, e.shape[1]):
        x[:, i] = RAW * x[:, i - 1] + np.sqrt(1 - RAW**2) * e[:, i]
    x = x.reshape(members, months, 31)
    x = x - x.mean(-1, keepdims=True)
    return x / x.std()


def main(folder: str, part: str, how: str = "") -> None:
    folder = Path(folder)
    at, e, n = cells(folder, part)
    tas, pr, seen = (read(folder, k, at) for k in ("tas", "rainfall", "snowLying"))
    t, p = tas.reshape(-1, len(e)), pr.reshape(-1, len(e))
    if how in ("days", "rain"):
        noise = drawn(len(t))
        v = noise.reshape(-1, 31)
        print(f"drawn days keep {(v[:, 1:] * v[:, :-1]).sum() / (v[:, 1:] ** 2).sum():.2f} from one to the next")
        length = np.array([[31, 28 + (y % 4 == 0), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] for y in YEARS]).ravel()
        share = np.interp(SPREAD * noise, OFF, SHARE) if how == "rain" else np.ones_like(noise)
        share[:, np.arange(31) >= length[:, None]] = 0
        share /= share.sum(-1, keepdims=True)
        mine = lying_by_day(t, p, noise, share, length, SPREAD, VALUE["melt_open"], T_SNOW, T_RAIN, LEAST_MM).reshape(tas.shape)
    else:
        mine = lying(t, p).reshape(tas.shape)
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
    main(*sys.argv[1:4])
