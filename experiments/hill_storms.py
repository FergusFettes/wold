"""50-year gust and years between damaging gusts at the twelve places: the old altitude rule against the hill's shape.

uv run python experiments/hill_storms.py --rise 1.1 --stores out/e1-river      rise: base_wind.py's share the map must rise"""

import argparse
import csv
from pathlib import Path

import numpy as np
from gusts import years_between
from hill_pairs import shape
from hill_terrain import SPEC, STEP, lift

from wold.engine import storm
from wold.engine.site import read
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

HALF = 25_000


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores", type=Path, required=True)
    ap.add_argument("--rise", type=float, required=True)
    a = ap.parse_args()
    raw = Raw.default(download=False)
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(open(Path(__file__).parent / "places.csv"))]
    places, fields = read([a.stores / q[0] for q in points], points)
    high = storm.heights(fields["elevation"], places.height, places.area)
    print("                     old rule: 50-year   years between          new rule: 50-year, lowest tenth, middle, highest tenth of the cell   years between")
    print("place          m     least to most   30 m/s       40 m/s                                                                      30 m/s            40 m/s")
    for j, (name, x, y) in enumerate(points):
        h = high[j][places.area[j] >= 0.01]
        old = storm.fifty_year_gust_by_altitude(x, y, np.array([h.min(), h.max()]))
        x0, y0 = (int(v // 1000) * 1000 for v in (x, y))
        z = np.nan_to_num(os_terrain50(raw, Grid("EPSG:27700", STEP, x0 - HALF, y0 - HALF, x0 + 1000 + HALF, y0 + 1000 + HALF)))
        k = round(HALF / STEP)
        s = lift(z, STEP, SPEC["winds_from"])[k : k + 10, k : k + 10]
        new = np.quantile(1.52 * a.rise * float(storm.region(x, y)) * shape(s, top=1.2), [0.1, 0.5, 0.9])
        often = lambda fifty, g: " to ".join(f"{float(years_between(f, g)):.1f}" for f in fifty)  # noqa: E731
        print(f"{name:14s} {h.mean():4.0f}   {old[0]:.0f} to {old[1]:.0f}   {often(old, 30):>12s} {often(old, 40):>14s}      " + ", ".join(f"{v:.0f}" for v in new)
              + f"   {often(new[[0, 2]], 30):>14s} {often(new[[0, 2]], 40):>18s}")


if __name__ == "__main__":
    main()
