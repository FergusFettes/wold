"""Yearly gusts at three weather stations against their published curves, and at the twelve places.

uv run python experiments/gusts.py --stores out/e1-river"""

import argparse
import csv
from pathlib import Path

import numpy as np

from wold.engine import storm
from wold.engine.site import read

# Forestry Commission Bulletin 114 fig. 2.12, read by eye: years between passings of a gust, m/s. Heights: Eskdalemuir from
# its fig. 2.2, the others from OS Terrain 50 at the village.
STATIONS = {
    "Larkhill": ((413500, 144800, 122), [(35, 8.6), (40.2, 49), (42.1, 90)]),
    "Eskdalemuir": ((323500, 602600, 259), [(35, 4), (40, 14.5), (45, 58)]),
    "Tiree": ((99900, 744600, 13), [(40, 3), (45, 11), (49, 31)]),
}
GUSTS = (30, 40)


def years_between(fifty, speed):
    """Years between passings of a gust, by the model's curve."""
    p = np.linspace(0.0005, 0.99999, 200_000)
    return 1 / np.maximum(1 - np.interp(speed, storm.gust(fifty, p), p, left=0.0), 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores", type=Path, required=True)
    a = ap.parse_args()
    print("station       years   published   model, m/s")
    for name, (place, points) in STATIONS.items():
        for speed, years in points:
            g = float(storm.gust(storm.fifty_year_gust_by_altitude(*place), 1 - 1 / years))
            print(f"{name:12s} {years:6.1f} {speed:10.1f} {g:9.1f}  {g / speed - 1:+.0%}")
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(open(Path(__file__).parent / "places.csv"))]
    places, fields = read([a.stores / q[0] for q in points], points)
    high = storm.heights(fields["elevation"], places.height, places.area)
    print("\nplace           height, m    50-year gust   years between gusts of " + " and ".join(f"{g} m/s" for g in GUSTS) + ", over its habitats")
    for j, (name, x, y) in enumerate(points):
        h = high[j][places.area[j] >= 0.01]
        fifty = storm.fifty_year_gust_by_altitude(x, y, np.array([h.min(), h.max()]))
        often = "   ".join("{:6.1f} to {:4.1f}".format(*(float(years_between(f, g)) for f in fifty)) for g in GUSTS)
        print(f"{name:14s} {h.min():4.0f} to {h.max():4.0f}   {fifty[0]:.0f} to {fifty[1]:.0f}      {often}")


if __name__ == "__main__":
    main()
