"""Flood days of the build and test gauges over their natural bank, for the check. Prints no value.

uv run python experiments/floods_pack.py"""

import csv
from pathlib import Path

from floods_bank import measure
from floods_seen import gauges

OUT = Path(__file__).parents[1] / "checks" / "data" / "flood_days.csv"
KEEP = ("days", "longest", "wet_year", "winter")
rows = [{"id": r["id"], "part": p, "years": r["years"], **{k: f"{v:.3f}" for k, v in measure(r["q"], r["year"], r["month"]).items() if k in KEEP}} for p in ("build", "test") for r in gauges(p)]
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "gauges")
