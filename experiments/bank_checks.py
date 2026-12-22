"""Heights over the stream, old against new, and what they do to the water engine at the twelve places. No trees.

uv run python experiments/bank_checks.py out/e1 out/e1-water     (WOLD_RAW_PATH set)

`old` is the first store with the shared level (`simple`); `new` the second with the river under its bank (`river`)."""

import csv
import sys
from pathlib import Path

import numpy as np
from holds import sourced
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

def main():
    with (Path(__file__).parent / "places.csv").open() as fh:
        points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(fh)]
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    record = Record.of([terraclimate(Raw.default(download=False), *to.transform(x, y)) for _, x, y in points])
    n, out = len(record.years), {}
    for name, root, table in (("old", sys.argv[1], "simple"), ("new", sys.argv[2], "river")):
        p, f = read([Path(root) / q[0] for q in points], points)
        w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
        e = Engine(p, ["detailed"], [table], ["off"])
        for j in range(len(points)):  # storage from British measurements, as in E1's final runs
            top, sub = sourced(p, f, j)
            e.cap_top[j], e.cap[j] = top, top + sub
        e.state["soil"][0], e.state["subsoil"][0] = e.cap_top, e.cap - e.cap_top
        years = [e.year(w.year(y)) for y in range(n)]
        out[name] = p, np.stack([y["index"][0] for y in years]), np.stack([y["wetness"][0] for y in years])
    old, new = out["old"], out["new"]
    print("height m over the water | years with an index of 0.75 or less, where oak and ash stop | of 0.92 or less, where alder stops | share of roots under water")
    for j, place in enumerate(old[0].names):

        for h, kind in enumerate(old[0].habitats):
            if max(old[0].area[j, h], new[0].area[j, h]) > 0 and kind in ("riverbank", "floodplain", "valley_floor", "lower_slope"):
                a, b = ([v[0].height[j, h], (v[1][:, j, h] <= 0.75).mean(), (v[1][:, j, h] <= 0.92).mean(), v[2][:, j, h].mean()] for v in (old, new))
                print(f"{place:14s} {kind:13s} area {old[0].area[j, h]:.3f} -> {new[0].area[j, h]:.3f} | {a[0]:5.2f} -> {b[0]:5.2f} | {a[1]:4.0%} -> {b[1]:4.0%} | {a[2]:4.0%} -> {b[2]:4.0%} | {a[3]:.2f} -> {b[3]:.2f}")

if __name__ == "__main__":
    main()
