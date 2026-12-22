"""The water engine's yearly budget at the twelve places, and how much the stream lends the ground. No trees.

uv run python experiments/water_budget.py out/e1-river river     (WOLD_RAW_PATH set; stores, then the level of the water table)"""

import csv
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.core import FLUXES
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(Path("experiments/places.csv").open())]
places, f = read([f"{sys.argv[1]}/{n}" for n, *_ in points], points)
to = Transformer.from_crs(27700, 4326, always_xy=True)
record = Record.of([terraclimate(Raw.default(download=False), *to.transform(x, y)) for _, x, y in points])
n = len(record.years)
w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
e = Engine(places, ["detailed"], [sys.argv[2]], ["off"])
yearly, risen, lent, caught_over_pet = [], [], [], []
for y in range(n):
    climate, before = w.year(y), e.books.copy()
    risen_now, lent_now, over = 0.0, 0.0, 0.0
    for m in range(12):
        was = e.books.copy()
        now = e.month(*(climate[k][..., m] for k in ("tas", "pr", "pet")))
        risen_now = risen_now + (now["risen"][0] * places.area).sum(-1)
        lent_now = lent_now - np.minimum((e.books - was)[0, :, FLUXES.index("stream")], 0)
        over = over + np.maximum((e.books - was)[0, :, FLUXES.index("intercepted")] - climate["pet"][0, :, m], 0)
    yearly.append((e.books - before)[0])
    risen.append(risen_now)
    lent.append(lent_now)
    caught_over_pet.append(over)
b = np.mean(yearly, 0)
print("mm a year over the place's land, mean of", n, "recorded years; closed forest, two layers, water table", sys.argv[2])
print(f"{'place':14s} {'rain':>6s} {'caught':>7s} {'drawn':>6s} {'stream':>7s} {'risen':>6s} {'lent by stream':>15s} {'years net lender':>17s} {'PET':>5s} {'caught beyond PET':>18s}")
for j, name in enumerate(places.names):
    s = np.array(yearly)[:, j, FLUXES.index("stream")]
    print(f"{name:14s} {b[j, 0]:6.0f} {b[j, 1]:7.0f} {b[j, 2]:6.0f} {b[j, 3]:7.0f} {np.mean(risen, 0)[j]:6.0f} {np.mean(lent, 0)[j]:15.0f} {(s < 0).mean():17.0%} {f['pet'][j].sum():5.0f} {np.mean(caught_over_pet, 0)[j]:18.0f}")
