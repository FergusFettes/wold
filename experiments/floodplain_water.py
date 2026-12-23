"""Depth to water on floodplains, build wells against wold's floodplain habitat (floodplain_water.yaml).

uv run python experiments/floodplain_water.py"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from c2_4_water_table import SUMMER, WINTER, modelled, pumped  # noqa: E402

DATA = ROOT / "checks" / "data"


def main() -> None:
    at, place = ({r["id"]: r for r in csv.DictReader(open(DATA / f))} for f in ("wells.csv", "wells_place.csv"))
    d = np.load(DATA / "wells.npz")
    h = list(d["habitats"]).index("floodplain")
    build = np.array([at[i]["part"] == "build" for i in d["id"]])
    over, away = (np.array([float(place[i][k] or "nan") if i in place else np.nan for i in d["id"]]) for k in ("over_stream_m", "stream_away_m"))
    on = build & (d["area"][:, h] > 0) & (over < 3) & (away < 250)
    d = {k: d[k] if k in ("habitats", "years") or k.startswith("year_") else d[k][on] for k in d.files}
    full = np.where((~np.isnan(d["level"])).sum(-1, keepdims=True) >= 8, d["level"].astype(float), np.nan)
    free = ~pumped(full) & ~np.isnan(full).all((1, 2))
    seen = np.array([float(at[i]["datum"]) for i in d["id"]])[:, None, None] - full
    print(f"{on.sum()} wells on low ground, {free.sum()} free. Rocks:", dict(zip(*np.unique(d["rock"][free], return_counts=True), strict=True)))
    heads = {"wold": modelled(d), "wold, table by rock": modelled(d, rock_table=True)}
    rows = {"measured": seen} | {k: np.where(np.isnan(full), np.nan, d["height"][:, h][:, None, None] - v) for k, v in heads.items()}
    for title, w in (("under 3 m over the stream", free), ("under 1.5 m", free & (over[on] < 1.5))):
        print(f"\n{title}, {w.sum()} wells: depth, m, quarter, middle, three quarters; share within 0.5 m and within 1 m of the ground")
        for k, v in rows.items():
            for season, months in (("summer", SUMMER), ("winter", WINTER)):
                x = np.nanmean(v[w][..., months], (1, 2))
                print(f"  {k:20s}{season}  " + " ".join(f"{q:6.2f}" for q in np.nanpercentile(x, [25, 50, 75])) + f"  {np.nanmean(x < 0.5):.0%} {np.nanmean(x < 1):.0%}")
        a, b = (np.nanmean(rows[k][w][..., SUMMER], (1, 2)) for k in ("measured", "wold"))
        print(f"  summer, well by well: correlation of ranks {np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]:.2f}; middle miss {np.nanmedian(np.abs(a - b)):.2f} m")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
