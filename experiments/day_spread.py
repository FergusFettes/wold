"""How daily warmth spreads round a month's mean, and how far cold days come together, at MIDAS build stations (snow_days.yaml).

uv run python experiments/day_spread.py MIDAS_FOLDER"""

import csv
import gzip
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT, WINTER = Path(__file__).parents[1], (11, 12, 1, 2, 3)


def days(folder: Path) -> dict:
    """Mean of each day's highest and lowest, degC, where both cover 24 hours or come from two halves of a day."""
    got = {}
    for p in sorted(folder.glob("*.csv.gz")):
        rows = gzip.open(p, "rt", encoding="latin1").read().splitlines()
        for r in csv.DictReader(rows[rows.index("data") + 1:]):
            if r["ob_end_time"] == "end data" or not r.get("max_air_temp") or not r.get("min_air_temp") or "NA" in (r["max_air_temp"], r["min_air_temp"]):
                continue
            d = got.setdefault(r["ob_end_time"][:10], [-99.0, 99.0])
            d[0], d[1] = max(d[0], float(r["max_air_temp"])), min(d[1], float(r["min_air_temp"]))
    return {date.fromisoformat(k): sum(v) / 2 for k, v in got.items()}


def main(folder: str) -> None:
    part = {r["src_id"].zfill(5): r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv"))}
    out = []
    for p in sorted((Path(folder) / "daily-temperature").iterdir()):
        r = part.get(p.name[:5])
        if r is None or r["part"] != "build":
            continue
        months = {}
        for d, t in days(p).items():
            if d.month in WINTER:
                months.setdefault((d.year, d.month), {})[d.day] = t
        full = [np.array([m[k] for k in sorted(m)]) for m in months.values() if len(m) >= 28]
        if len(full) < 60:
            continue
        dev = [v - v.mean() for v in full]
        sd = np.sqrt(np.mean(np.concatenate(dev) ** 2))
        lag = [np.sum(np.concatenate([v[k:] * v[:-k] for v in dev])) / np.sum(np.concatenate([v[k:] ** 2 for v in dev])) for k in (1, 2, 3, 5)]
        out.append([float(r["height_m"]), len(full), sd, *lag])
    v = np.array(out)
    print(len(v), "build stations, winters' months", int(v[:, 1].sum()))
    for title, c in (("spread, degC", 2), ("likeness of next day", 3), ("two days on", 4), ("three", 5), ("five", 6)):
        print(f"  {title:22s} middle {np.median(v[:, c]):.2f}, tenths {np.percentile(v[:, c], [10, 90]).round(2)}")
    print("  spread against height", np.corrcoef(v[:, 0], v[:, 2])[0, 1].round(2))


if __name__ == "__main__":
    main(*sys.argv[1:2])
