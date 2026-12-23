"""Water leaving Wicken's sedge fen each month, by its flux tower, beside what wold's grass drinks there (fen_autumn.yaml).

uv run python experiments/fen_autumn.py STORE     (the tower's csv in data/raw/wicken_tower, WOLD_RAW_PATH set)

The published file holds the same values under LE, water, and H, warmth. They keep to the limits its notes give for LE and stay above zero at
night, so they are read as LE. Without H the energy balance cannot be closed; net radiation is shown as water instead, a rough ceiling."""

import csv
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from wicken import CELL

from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

CSV = Path(__file__).parents[1] / "data/raw/wicken_tower/EF-LN_Wicken_Sedge_Fen_2009_2010.csv"
MM = 1800 / 2.45e6  # W/m2 over half an hour, as mm of water at 20 C


def main(store: str) -> None:
    keys = ("LE", "H", "Rnet", "LE_filled")
    rows = list(csv.DictReader(CSV.open()))
    v = {k: np.array([float(r[k]) for r in rows]) for k in keys}
    v = {k: np.where(a <= -9998, np.nan, a) for k, a in v.items()}
    month = np.array([r["DateTime"][:7] for r in rows])
    _, g = read([store], [("fen", *CELL)])
    t = terraclimate(Raw.default(), *Transformer.from_crs(27700, 4326, always_xy=True).transform(*CELL))
    same = np.isfinite(v["LE"])
    print(f"LE and H the same in {np.mean(v['LE'][same] == v['H'][same]):.0%} of half hours")
    years, pet = np.asarray(t["years"]), np.asarray(t["pet"]).reshape(len(t["years"]), 12)
    base = pet[(years >= 1991) & (years <= 2020)].mean(0)
    print("month    measured half hours   tower, mm   net radiation, mm   wold's grass, mm   tower over wold")
    for m in np.unique(month):
        k = month == m
        got, full = np.isfinite(v["LE"][k]).mean(), np.isfinite(v["LE_filled"][k]).mean()
        if full < 0.95:
            continue
        y, j = int(m[:4]), int(m[5:]) - 1
        a, wold = np.nansum(v["LE_filled"][k]) * MM, g["pet"][0, j] * pet[years == y][0, j] / base[j]
        sun = np.nanmean(v["Rnet"][k]) * k.sum() * MM if np.isfinite(v["Rnet"][k]).mean() > 0.9 else np.nan
        print(f"{m}   {got:8.2f} {a:20.0f} {sun:16.0f} {wold:18.0f} {a / wold:16.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
