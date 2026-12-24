"""The climate model's own months beside the usual air's snapshots at the dates whose correction is borrowed (raw_months.yaml).

uv run python experiments/raw_months.py FOLDER     seconds; FOLDER holds the files as BRIDGE names them, WOLD_RAW_PATH set"""

import sys
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from wold.history.climate import KYR, _snapshots
from wold.sources import Raw

DATES = (0, 1, 2, 6, 7, 8, 9, 10, 11, 12)
SETS = {"2010": [f"tcm{k}3" for k in ("fa", "oy", "ox", "ot", "os", "or", "oq", "op", "oo", "on")], "2017, plants fixed": [f"tdxo{k}" for k in "abcghijklm"], "2017, plants change": [f"tdwz{k}" for k in "abcghijklm"]}
MONTHS = {"may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "jan": 1}
CELLS = {"east England": (52.5, 0.0), "Wales and west": (52.5, -3.75), "north England": (55.0, -3.75)}
DAYS = 30  # of a month in this model


def month(path: Path, at):
    """Warmth, C, and rain, mm a day, of one month at places (latitude, longitude)."""
    with netcdf_file(path, mmap=False) as f:
        la, lo = f.variables["latitude"][:], f.variables["longitude"][:]
        i, j = [int(np.abs(la - a).argmin()) for a, _ in at], [int(np.abs(lo - b % 360).argmin()) for _, b in at]
        assert all(abs(la[k] - a) < 0.01 for k, (a, _) in zip(i, at, strict=True)) and all(abs(lo[k] - b % 360) < 0.01 for k, (_, b) in zip(j, at, strict=True))
        got = []
        for n in ("temp_mm_1_5m", "precip_mm_srf"):
            v = f.variables[n]
            a = np.squeeze(v[:] * getattr(v, "scale_factor", 1) + getattr(v, "add_offset", 0))
            got.append(a[i, j].astype(float))
    return got[0] - 273.15, got[1] * 86400


def raw_set(folder: Path, runs):
    v = np.array([[month(folder / f"{r}a.pdcl{m}.nc", list(CELLS.values())) for m in MONTHS] for r in runs])  # dates, months, (warmth, rain), cells
    return v[:, 2, 0], v[:, :5, 1].sum(1) * DAYS, v[:, 5, 0]


def usual():
    la, lo, v = _snapshots(Raw.default(download=False))
    k, warm, rain, cold = [list(KYR).index(d) for d in DATES], [], [], []
    for a, b in CELLS.values():
        i, j = np.flatnonzero(np.abs(la - a) <= 1.25), np.flatnonzero(np.abs(lo - b) <= 1.875)
        t, p = (np.where(np.abs(q := v[n][k][:, :, i][..., j]) < 1e10, q, np.nan) for n in ("temperature", "precipitation"))
        on = np.isfinite(t).all((0, 1)) & np.isfinite(p).all((0, 1))
        warm.append(t[:, 6][:, on].mean(1)), cold.append(t[:, 0][:, on].mean(1)), rain.append(p[:, 4:9][..., on].sum(1).mean(1))
    return np.array(warm).T, np.array(rain).T, np.array(cold).T


def main(folder: str) -> None:
    every = {"usual air": usual()} | {f"raw, {n}": raw_set(Path(folder), r) for n, r in SETS.items()}
    for c, cell in enumerate(CELLS):
        print(f"\n{cell}: thousands of years ago {DATES}")
        for n, (warm, rain, cold) in every.items():
            print(f"  {n:26s} July less today's {(warm[:, c] - warm[0, c]).round(1).tolist()}; May to Sept rain, % of today's {(100 * rain[:, c] / rain[0, c]).round().astype(int).tolist()}; January {(cold[:, c] - cold[0, c]).round(1).tolist()}")
    print("\noff the line between the neighbours, middle of the three cells and each: July C | May to September rain %, of today's | January C")
    for d in (1, 7, 9, 11):
        k, own = DATES.index(d), None
        for n, (warm, rain, cold) in every.items():
            off = lambda v, k=k: v[k] - (v[k - 1] + v[k + 1]) / 2  # noqa: E731
            t, p, j = off(warm), 100 * off(rain / rain[0]), off(cold)
            own = own if n != "usual air" else (np.median(t), np.median(p))
            print(f"  {d:2d} {n:26s} {np.median(t):+.1f} {t.round(1).tolist()} | {np.median(p):+.0f} {p.round().astype(int).tolist()} | {np.median(j):+.1f} | of the usual air's own swing: July {np.median(t) / own[0]:.2f}, rain {np.median(p) / own[1]:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
