"""A river that rises and falls with the month's flow, against one that stands still, under its bank. The engine alone.

uv run python experiments/river_stage.py out/e1-water     (WOLD_RAW_PATH set; Newark and Glen Affric with their context)

Level over mean flow = d ((Q / Qmean)^0.4 - 1), 0.4 as in Leopold and Maddock 1953, p. 9. d is the depth at mean flow for which the river reaches the bank
top at five times its mean flow, wold's ratio of bankfull to mean: d = H / (5^0.4 - 1). Q is stream_limit.py's monthly runoff of the box round the river."""

import csv
import sys
from pathlib import Path

import numpy as np
from cut_off import CONTEXT
from holds import sourced
from pyproj import Transformer
from stream_limit import runoff

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.habitat import P
from wold.sources import Raw
from wold.sources.records import terraclimate

F = 0.4


def main():
    raw = Raw.default(download=False)
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open())]
    root = lambda n: Path("out/e1-river") if n in CONTEXT else Path(sys.argv[1])  # noqa: E731
    p, f = read([root(q[0]) / q[0] for q in points], points)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    n, bank = len(record.years), p.habitats.index("riverbank")
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(2, int), ["simple"] * 2)
    e = Engine(p, ["detailed"] * 2, ["river"] * 2, ["off"] * 2)
    stage = np.zeros((n, 2, len(points), 12))
    for j, q in enumerate(points):
        top, sub = sourced(p, f, j)
        e.cap_top[j], e.cap[j] = top, top + sub
        if p.area[j, bank] > 0:
            month = 12 * runoff(root(q[0]), q[0], record, j)
            stage[:, 1, j] = p.height[j, bank] / (P["bankfull_x_mean"] ** F - 1) * (month**F - 1)
    e.state["soil"][:], e.state["subsoil"][:] = e.cap_top, e.cap - e.cap_top
    e.start = e.stored()
    out = [e.year(w.year(y) | {"stage": stage[y]}, keep=True) for y in range(n)]
    assert np.abs(e.residual()).max() < 1e-6
    ix, wet = (np.stack([o[k][..., bank] for o in out]) for k in ("index", "wetness"))
    print("the bank, river still -> moving: drought index, years too dry for alder, roots in water while trees grow; level over its mean, m: January and August medians, highest month in ten years")
    for j, q in enumerate(points):
        if p.area[j, bank] > 0:
            s = stage[:, 1, j]
            print(f"  {q[0]:14s} bank {p.height[j, bank]:.2f} m  {ix[:, 0, j].mean():.3f} -> {ix[:, 1, j].mean():.3f}  {(ix[:, 0, j] <= .92).mean():3.0%} -> {(ix[:, 1, j] <= .92).mean():3.0%}  "
                  f"{wet[:, 0, j].mean():.2f} -> {wet[:, 1, j].mean():.2f}  | {np.median(s[:, 0]):+.2f}, {np.median(s[:, 7]):+.2f}, {np.quantile(s.max(1), .9):+.2f}")


if __name__ == "__main__":
    main()
