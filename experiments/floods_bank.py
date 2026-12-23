"""Days a year over a natural bank, the flood passed in two years of three, and the longest single flood (floods.yaml). Prints one part's gauges.

uv run python experiments/floods_bank.py [PART]"""

import sys

import numpy as np
from floods_seen import gauges

YEARS = 1.5
WINTER = [10, 11, 12, 1, 2, 3]


def measure(q, year, month, bank_years=YEARS) -> dict:
    ys = np.unique(year)
    bank = np.quantile([q[year == y].max() for y in ys], 1 - 1 / bank_years)
    over = q > bank
    days = np.array([over[year == y].sum() for y in ys])
    longest = []
    for y in ys:
        edge = np.flatnonzero(np.diff(np.r_[0, over[year == y].astype(int), 0]))
        longest.append(max(edge[1::2] - edge[::2], default=0))
    return {"bank": bank / q.mean(), "days": days.mean(), "winter": over[np.isin(month, WINTER)].sum() / over.sum(), "wet_year": np.quantile(days, 0.9),
            "longest": np.mean(longest), "longest_wet_year": np.quantile(longest, 0.9), "none": (days == 0).mean()}


if __name__ == "__main__":
    g = gauges(*(sys.argv[1:] or ["build"]))
    for T in (1.0 + 1e-9, 1.5, 2.0, 3.0) if len(sys.argv) < 2 else (YEARS,):
        m = [measure(r["q"], r["year"], r["month"], T) for r in g]
        print(f"\nbank at the {T:.1f}-year flood, {len(m)} gauges: 10, 25, 50, 75, 90 %")
        for k in m[0]:
            print(f"  {k:18s}", np.round(np.quantile([v[k] for v in m], [0.1, 0.25, 0.5, 0.75, 0.9]), 2))
