"""Do dry spells last longer on wet Welsh hills than on Scottish ones at like yearly rain? Build stations of MIDAS alone. See wet_hills.yaml.

uv run python experiments/wet_spells.py MIDAS_FOLDER PREPARED"""

import csv
import sys
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from day_rain import rain

ROOT = Path(__file__).resolve().parents[1]
KEPT_OUT = {"01187"}  # at Plynlimon
SCOTS = {"inverness-shire", "aberdeenshire", "perthshire-in-tayside-region", "stirling-in-central-region", "lanarkshire", "kirkcudbrightshire", "argyll-in-strathclyde-region", "peebleshire"}
WELSH = {"powys-north", "powys-south", "dyfed", "west-glamorgan", "mid-glamorgan", "gwent", "gwynedd"}
DRY_MM, SY, LEAKS = 1.0, 0.17, (0.5, 1.5, 3.0)
NAMES = ["dry days a year", "longest dry run, days", "runs of 10 days or more a year", "runs of 20 or more in 10 years", "longest in Apr-Sep", *(f"water lower by days than by months, cm, leak {v}" for v in LEAKS)]


def runs(dry):
    edge = np.flatnonzero(np.diff(np.r_[0, dry.astype(int), 0]))
    return edge[1::2] - edge[::2]


def depth(feed, leak, years=3):
    """Mean m of water below the top of a flat bog that spills when full, fed `feed` mm a day."""
    d, out = 0.0, []
    for v in np.tile(feed, years):
        d = max(d - v + leak, 0.0)
        d = min(d, 1000.0)
        out.append(d)
    return np.mean(out[-len(feed) :]) / 1000 / SY


def station(folder, pet):
    got, rows = rain(folder), []
    for y in range(1961, 2026):
        days = [date(y, 1, 1) + timedelta(i) for i in range(366 if monthrange(y, 2)[1] == 29 else 365)]
        if sum(d not in got for d in days) > 0:
            continue
        p = np.array([got[d] for d in days])
        m = np.array([d.month - 1 for d in days])
        n = np.bincount(m, minlength=12)
        even = (np.bincount(m, p, 12) / n)[m]
        e = (pet / n)[m]
        r, dry = runs(p < DRY_MM), p < DRY_MM
        warm = (m >= 3) & (m <= 8)
        by = [100 * (depth(p - e, k) - depth(even - e, k)) for k in LEAKS]
        rows.append([p.sum(), (p - e).sum(), dry.sum(), r.max(), (r >= 10).sum(), 10 * (r >= 20).sum(), runs(dry[warm]).max(), *by])
    return np.array(rows)


def main(folder, prepared, least_years=8):
    g = np.load(prepared)
    at = np.stack([g["at"][:, 1] * 1000 + 500, (1230 - g["at"][:, 0]) * 1000 - 500], -1)  # row and column in km from the north west
    part = {r["src_id"].zfill(5): r for r in csv.DictReader(open(ROOT / "checks/data/midas_split.csv"))}
    got = []
    for q in sorted((Path(folder) / "daily-rain").iterdir()):
        r = part.get(q.name[:5])
        if r is None or r["part"] != "build" or q.name[:5] in KEPT_OUT:
            continue
        near = np.argmin(((at - [float(r["x"]), float(r["y"])]) ** 2).sum(-1))
        y = station(q, g["sun"][near].astype(float))
        if len(y) >= int(least_years):
            nation = "Scotland" if r["county"] in SCOTS else "Wales" if r["county"] in WELSH else "England"
            got.append((nation, r["name"], len(y), y.mean(0)))
    got.sort(key=lambda s: (s[0], s[3][0]))
    print("nation, station, full years | rain, spare |", "; ".join(NAMES))
    for a, b, n, v in got:
        print(f"{a:9s}{b[:24]:25s}{n:3d} | {v[0]:5.0f} {v[1]:5.0f} |", " ".join(f"{x:6.1f}" for x in v[2:]))
    nation, v = np.array([s[0] for s in got]), np.array([s[3] for s in got])
    for least in (0, 1500):
        on = v[:, 0] >= least
        x = np.stack([np.ones(on.sum()), np.log(v[on, 0]), nation[on] == "Wales", nation[on] == "England"], -1).astype(float)
        print(f"\nyearly rain {least} mm and over: {dict(zip(*np.unique(nation[on], return_counts=True), strict=True))}; over Scotland at like rain")
        inv = np.linalg.inv(x.T @ x)
        for j, name in enumerate(NAMES):
            b = inv @ x.T @ v[on, j + 2]
            e = np.sqrt(((v[on, j + 2] - x @ b) ** 2).sum() / (len(x) - 4) * np.diag(inv))
            print(f"  {name:55s} mean {v[on, j + 2].mean():6.1f}  Wales {b[2]:+6.2f} ± {e[2]:.2f}  England {b[3]:+6.2f} ± {e[3]:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
