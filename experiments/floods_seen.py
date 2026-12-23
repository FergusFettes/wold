"""Days a year over bankfull at the build gauges, their season and how years differ, and how flow spreads within a month (floods.yaml).

uv run python experiments/floods_seen.py [PART]"""

import csv
import datetime as dt
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]


def daily(i) -> tuple[np.ndarray, np.ndarray]:
    """Water year and month by day, and the flows, m3/s; years with 350 days or more."""
    rows = [r.split(",") for r in (ROOT / f"data/raw/flows_ea/{i}.csv").read_text().split()]
    when = [dt.date.fromisoformat(a) for a, _ in rows]
    year, month = np.array([d.year + (d.month >= 10) for d in when]), np.array([d.month for d in when])
    q = np.array([float(b) for _, b in rows])
    good = np.isin(year, [y for y in np.unique(year) if (year == y).sum() >= 350])
    return np.stack([year, month])[:, good], q[good]


def gauges(part: str) -> list[dict]:
    full = {r["id"]: r["bankfull-flow"] for r in csv.DictReader(open(ROOT / "data/raw/nrfa/bankfull.csv"))}
    out = []
    for r in csv.DictReader(open(ROOT / "checks/data/flood_gauges.csv")):
        if r["part"] != part or not (ROOT / f"data/raw/flows_ea/{r['id']}.csv").exists():
            continue
        (year, month), q = daily(r["id"])
        years = np.unique(year)
        if len(years) < 15 or not q.mean() > 0:
            continue
        over = q > float(full[r["id"]])
        days = np.array([over[year == y].sum() for y in years])
        log = np.log(np.maximum(q, 1e-3 * q.mean()))
        spread = np.sqrt(np.mean([log[(year == y) & (month == m)].var() for y in years for m in range(1, 13) if ((year == y) & (month == m)).sum() > 20]))
        out.append(r | {"q": q, "year": year, "month": month, "years": len(years), "mean": q.mean(), "full": float(full[r["id"]]), "days": days.mean(), "by_year": days,
                        "winter": over[np.isin(month, [10, 11, 12, 1, 2, 3])].sum() / max(over.sum(), 1), "none": (days == 0).mean(), "wet_year": np.quantile(days, 0.9), "spread": spread,
                        "biggest": np.median([q[year == y].max() for y in years])})
    return out


def main(part="build"):
    g = gauges(part)
    v = lambda k: np.array([r[k] for r in g])  # noqa: E731
    tell = lambda name, x: print(f"{name:44s}", np.round(np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9]), 2))  # noqa: E731
    print(len(g), part, "gauges; 10, 25, 50, 75, 90 % of them")
    tell("days a year over bankfull", v("days"))
    tell("share of those days in October to March", v("winter")[v("days") > 0])
    tell("share of years with none", v("none"))
    tell("days in the wettest year of ten", v("wet_year"))
    tell("bankfull over mean flow", v("full") / v("mean"))
    tell("bankfull over the middle yearly highest day", v("full") / v("biggest"))
    tell("spread of log flow within a month", v("spread"))
    d, m = v("days"), np.median(v("days"))
    print(f"one number everywhere ({m:.1f} days): within 2 at {np.mean(np.abs(np.log(np.maximum(d, 0.05) / m)) < np.log(2)):.0%}; never over: {np.mean(d == 0):.0%}")
    rank = lambda a, b: np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]  # noqa: E731
    for name, x in (("bankfull over mean", v("full") / v("mean")), ("spread within a month", v("spread")), ("bankfull over yearly highest", v("full") / v("biggest"))):
        print(f"rank of days with {name}: {rank(x, d):.2f}")
    print(f"rank of spread with bankfull over mean: {rank(v('spread'), v('full') / v('mean')):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
