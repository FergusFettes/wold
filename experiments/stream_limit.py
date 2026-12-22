"""A stream that lends without limit against one that lends what it carries, to the land it reaches: the drought index at the twelve places. No trees.

uv run python experiments/stream_limit.py out/e1-river     (WOLD_RAW_PATH set)

Carried: the yearly runoff drained by the largest channel that is nearest to any of the cell's pixels, as the cutter routes it, dealt to months and
years as runoff from grass over the box the river is routed in: a hundred cells of it, each with its own average climate and the place's recorded weather. Reach: the share of the land the stream feeds is the mean of exp(-distance to a channel / L) over the cell's 50 m
pixels, and L = sqrt(K D t / yield), how far a change of level spreads in t through D m of the place's ground (half a year and 5 m, both prior).

Fixed before the first run:
- changed places: the fen, the coast, Newark and Thursley; the mean drought index of their low ground falls by 0.05 or more. Knepp and Bradfield
  change by less than 0.02, the other six not at all;
- the fade does nearly all of it. What the stream carries binds only at the fen and the coast, in dry summers;
- the riverbank changes nowhere, as its water comes first."""

import csv
import sys
from pathlib import Path

import numpy as np
from holds import sourced
from pyproj import Transformer
from stream import beside, near

from wold.engine import Engine, Places, Record, Weather
from wold.engine.core import FLUXES
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

CASES = {"no limit": (np.inf, None), "carried": (1.0, None), "fades": (np.inf, "L"), "both": (1.0, "L"), "both, L/2": (1.0, "L/2"), "both, 2L": (1.0, "2L"), "nothing lent": (0.0, "0")}


def main():
    stores = Path(sys.argv[1])
    raw = Raw.default(download=False)
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open())]
    p, f = read([stores / q[0] for q in points], points)
    J = len(points)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    years = len(record.years)
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(years)[None], np.zeros(1, int), ["simple"])

    def engine(place, level, cover="forest"):
        e = Engine(place, ["detailed"], [level], ["off"], cover=cover, bog=False)
        for j in range(J):
            top, sub = sourced(p, f, j)
            e.cap_top[j], e.cap[j] = top, top + sub
        e.state["soil"][0], e.state["subsoil"][0] = e.cap_top, e.cap - e.cap_top
        e.start = e.stored()
        return e

    dist, land, flows = zip(*(beside(raw, stores / q[0], q, record, j) for j, q in enumerate(points)), strict=True)
    flows = np.stack(flows, 1)[:years]  # years, places, months
    carried = flows.sum(-1).mean(0)
    share, L = {"0": np.zeros(J)}, near(engine(p, "off"), dist, land)[1]
    for n, times in (("L", 1.0), ("L/2", 0.5), ("2L", 2.0)):
        share[n] = near(engine(p, "off"), dist, land, times)[0]
    print("the stream: largest flow in the cell over the cell's own land, mm a year; L; land it feeds; low flow (driest month in 20 years, mm)")
    for j, n in enumerate(p.names):
        far = (np.minimum(dist[j], 1e5) * land[j]).sum() / land[j].sum()
        print(f"  {n:14s} {carried[j]:12.0f} {L[j]:6.0f} m {share['L'][j]:5.0%} ({share['L/2'][j]:.0%} to {share['2L'][j]:.0%}), mean distance {far:5.0f} m; {np.quantile(flows[:, j].min(1), .05):10.1f}")
    got = {}
    for case, (limit, reach) in CASES.items():
        q = Places(p.names, p.habitats, p.area, p.soil_depth, p.height, p.wetness, p.texture, near=None if reach is None else share[reach])
        e = engine(q, "river" if case == "no limit" else "limited")
        ix, wet, lent, level = [], [], 0.0, []
        for y in range(years):
            flow = np.full((1, J, 12), np.inf) if limit == np.inf else limit * flows[y][None]
            before = e.books.copy()
            o = e.year(w.year(y) | {"flow": flow}, keep=True)
            ix.append(o["index"][0])
            wet.append(o["wetness"][0])
            level.append(o["months"]["table"][0].min(-1) / (1000 * e._yield))
            lent = lent + np.maximum(-(e.books - before)[0, :, FLUXES.index("stream")], 0)
        assert np.abs(e.residual()).max() < 1e-6
        got[case] = np.stack(ix), np.stack(wet), lent / years, np.mean(level, 0)
    base = got["no limit"][0]
    print("\nmean drought index over the habitats (riverbank apart), its change, and the share of area-years too dry for alder (index 0.92 or less) and for oak and ash (0.75)")
    bank = p.habitats.index("riverbank")
    a = np.where(np.arange(len(p.habitats)) == bank, 0, p.area)
    a = a / a.sum(1, keepdims=True)
    print(f"{'place':14s}" + "".join(f"{c:>21s}" for c in CASES))
    mean = lambda x: (x.mean(0) * a).sum(1)  # noqa: E731
    for j, n in enumerate(p.names):
        print(f"{n:14s}" + "".join(f"{mean(got[c][0])[j]:8.3f} {mean(got[c][0] <= .92)[j]:5.0%} {mean(got[c][0] <= .75)[j]:5.0%} " for c in CASES))
    print("\nby habitat, no limit -> both: height, index, too dry for alder, for oak and ash, roots in water (those that move by 0.01 or 1 point)")
    for j, n in enumerate(p.names):
        for h, name in enumerate(p.habitats):
            if p.area[j, h] <= 0:
                continue
            x, y = base[:, j, h], got["both"][0][:, j, h]
            v = [x.mean(), y.mean(), (x <= .92).mean(), (y <= .92).mean(), (x <= .75).mean(), (y <= .75).mean()]
            if max(abs(v[1] - v[0]), abs(v[3] - v[2]), abs(v[5] - v[4])) >= 0.01:
                print(f"  {n:14s}{name:13s}{p.area[j, h]:4.0%} {p.height[j, h]:5.1f} m  {v[0]:.3f} -> {v[1]:.3f}  {v[2]:4.0%} -> {v[3]:4.0%}  {v[4]:4.0%} -> {v[5]:4.0%}  "
                      f"{got['no limit'][1][:, j, h].mean():.2f} -> {got['both'][1][:, j, h].mean():.2f}")
    print("\nnet years' lending, mm a year; the water table's yearly low over the stream, m: no limit, carried, fades, both, nothing")
    for j, n in enumerate(p.names):
        print(f"  {n:14s}" + " ".join(f"{got[c][2][j]:5.0f}" for c in ("no limit", "carried", "fades", "both", "nothing lent")) + "   |" + " ".join(f"{got[c][3][j]:6.2f}" for c in ("no limit", "carried", "fades", "both", "nothing lent")))


if __name__ == "__main__":
    main()
