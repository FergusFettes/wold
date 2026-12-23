"""How rain is laid on cold and mild days of a winter month, at MIDAS build stations (snow_days.yaml).

uv run python experiments/day_rain.py MIDAS_FOLDER"""

import csv
import gzip
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from day_spread import ROOT, WINTER

from wold.engine.water import T_RAIN, T_SNOW

EDGES, WET = [-99, -4.5, -3, -1.5, 0, 1.5, 3, 4.5, 99], 0.2


def rain(folder: Path) -> dict:
    """mm of each day that was read by itself, by the date it was read."""
    out = {}
    for p in sorted(folder.glob("*.csv.gz")):
        rows = gzip.open(p, "rt", encoding="latin1").read().splitlines()
        for r in csv.DictReader(rows[rows.index("data") + 1:]):
            if r["ob_date"] != "end data" and r["ob_day_cnt"] == "1" and r["prcp_amt"] not in ("NA", "", None):
                out[date.fromisoformat(r["ob_date"][:10])] = float(r["prcp_amt"])
    return out


def warmth(folder: Path) -> dict:
    """Mean of the highest and lowest of the 24 hours that end at 9 o'clock on each date, as a rain reading's do."""
    whole, half = {}, {}
    for p in sorted(folder.glob("*.csv.gz")):
        rows = gzip.open(p, "rt", encoding="latin1").read().splitlines()
        for r in csv.DictReader(rows[rows.index("data") + 1:]):
            if r["ob_end_time"] == "end data" or not r.get("max_air_temp") or not r.get("min_air_temp") or "NA" in (r["max_air_temp"], r["min_air_temp"]):
                continue
            d, hour, v = date.fromisoformat(r["ob_end_time"][:10]), r["ob_end_time"][11:13], (float(r["max_air_temp"]), float(r["min_air_temp"]))
            if (hour, r["ob_hour_count"]) == ("09", "24"):
                whole[d] = v
            elif r["ob_hour_count"] == "12" and hour in ("09", "21"):
                half.setdefault(d + timedelta(hour == "21"), {})[hour] = v
    joined = {d: (max(a[0], b[0]), min(a[1], b[1])) for d, h in half.items() if len(h) == 2 for a, b in [tuple(h.values())]}
    return {d: sum(v) / 2 for d, v in (joined | whole).items()}


def snow(t, p):
    return (p * np.clip((T_RAIN - t) / (T_RAIN - T_SNOW), 0, 1)).sum()


def months(warm: dict, wet: dict):
    """(warmth, rain) of each full winter month."""
    got = {}
    for d, t in warm.items():
        if d.month in WINTER and (p := wet.get(d)) is not None:
            got.setdefault((d.year, d.month), []).append((d, t, p))
    for m in got.values():
        if len(m) >= 28:
            _, t, p = map(np.array, zip(*sorted(m), strict=True))
            if p.sum() > 0:
                yield t, p


def main(folder: str) -> None:
    folder, part = Path(folder), {r["src_id"].zfill(5): r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv"))}
    both = [q for q in sorted((folder / "daily-rain").iterdir()) if part.get(q.name[:5], {}).get("part") == "build" and (folder / "daily-temperature" / q.name).exists()]
    data = [(part[q.name[:5]], warmth(folder / "daily-temperature" / q.name), rain(q)) for q in both]
    rows, used = [], []
    for r, warm, wet in data:
        m = list(months(warm, wet))
        if len(m) < 20:
            continue
        dt, share = (np.concatenate(v) for v in ([t - t.mean() for t, _ in m], [p / p.mean() for _, p in m]))
        hit = np.concatenate([p >= WET for _, p in m])
        at = np.digitize(dt, EDGES) - 1
        by = [[f(at == k) if (at == k).sum() > 20 else np.nan for f in (lambda k: share[k].mean(), lambda k: hit[k].mean(), lambda k: share[k & hit].mean())] for k in range(len(EDGES) - 1)]
        after = np.mean([np.mean(p[1:][p[:-1] >= WET] >= WET) for _, p in m if (p[:-1] >= WET).any()])
        true, even = (sum(v) for v in zip(*((snow(t, p), snow(t, np.full_like(p, p.mean()))) for t, p in m), strict=True))
        rows.append((by, after, true / even, hit.mean()))
        used.append(float(r["height_m"]))
    by = np.nanmean([r[0] for r in rows], 0)
    print(f"{len(rows)} stations, {min(used):.0f} to {max(used):.0f} m")
    for k in range(len(EDGES) - 1):
        print(f"  {EDGES[k]:5} to {EDGES[k + 1]:5} degC from the month's mean: rain {by[k, 0]:.2f} of the mean day, wet {by[k, 1]:.2f} of days, on a wet day {by[k, 2]:.2f}")
    ratio = [r[2] for r in rows]
    print(f"  wet days {np.mean([r[3] for r in rows]):.2f}, after a wet day {np.mean([r[1] for r in rows]):.2f}; snowfall over that of even rain: middle {np.median(ratio):.2f}, tenths {np.percentile(ratio, [10, 90]).round(2)}")
    high = np.array(used) > 200
    print("  over 200 m", np.round(np.median(np.array(ratio)[high]), 2) if high.any() else None, "under", np.round(np.median(np.array(ratio)[~high]), 2))


if __name__ == "__main__":
    main(sys.argv[1])
