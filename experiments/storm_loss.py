"""The share of tall trees storms fell in an average year at each place, by weald's falling rule, before any tree is grown.

uv run python experiments/storm_loss.py --stores out/e1-river

weald (feat/storm-fall, d28f9c6): chance = 0.05 ((g - 30) / 10)^2 above 30 m/s, g = gust x 30 / start,
start = max(30, 30 (gust_50 / 37.8)^a). The 300-year reset clears 0.33 % a year."""

import argparse
import csv
from pathlib import Path

import numpy as np

from wold.engine import storm
from wold.engine.site import read

SCALE, FROM, REF = 0.05, 30.0, 37.8


def chance(gust, fifty, a):
    start = np.maximum(FROM, FROM * (fifty / REF) ** a)
    return np.minimum(SCALE * (np.maximum(gust * FROM / start - FROM, 0) / 10) ** 2, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores", type=Path, required=True)
    a = ap.parse_args()
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(open(Path(__file__).parent / "places.csv"))]
    places, fields = read([a.stores / q[0] for q in points], points)
    high = storm.heights(fields["elevation"], places.height, places.area)
    p = (np.arange(200_000) + 0.5) / 200_000
    how = (0, 0.5, 1)
    print("place          50-year gust   % of tall trees felled a year at a = " + ", ".join(map(str, how)))
    for j, (name, x, y) in enumerate(points):
        fifty = storm.fifty_year_gust_by_altitude(x, y, high[j])
        rate = [sum(w * chance(storm.gust(f, p), f, k).mean() for w, f in zip(places.area[j], fifty, strict=True) if w > 0) for k in how]
        print(f"{name:14s} {places.area[j] @ fifty:8.1f}      " + "   ".join(f"{100 * r:6.2f}" for r in rate))


if __name__ == "__main__":
    main()
