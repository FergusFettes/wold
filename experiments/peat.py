"""Peat with its own storage, yield, conductivity and a floor that holds water up, one at a time, at Wicken Fen and Moor House. No trees.

uv run python experiments/peat.py out/e1-river out/gaps/streams     (WOLD_RAW_PATH set; the second folder is stream_limit.py's)

Measured values: storage 33 % by volume, humified peat (JP069 table 14). Yield 0.12 at Wicken from the water table's response to rain (Gilman et al. 1992,
CEH report; Peacock et al. 2019 use the same); 0.075 at Moor House, the middle of 0.05 to 0.10 for strongly humified peat (Price et al. 2003, as given in the
Defra review of lowland peat). Conductivity 4.18e-6 m/s at Wicken, the median of a marginally drained East Anglian fen (Morris et al. 2022, in the same
review); 4.4e-10 m/s at Moor House, model 1 of Morris et al. 2022 for blanket peat at 0.5 m, 0.15 g/cm3 (prior) and von Post 7 (prior). How water rises
through peat keeps silt loam's curve, scaled by conductivity. Floor: the bottom of the peat, 3.8 m at Wicken (Peacock et al. 2019), at the soil's own depth at
Moor House. Water over it drains sideways in 4 S X^2 / (pi^2 K D) days, X the mean distance to a channel (Brutsaert 2005's linear solution).

Published levels, compared and never fitted. Wicken, Sedge Fen: lowest 0.83, 0.30 and 0.50 m below ground in 2013, 2014 and 2015, flooded in winter (Peacock
et al. 2019); a yearly range of 0.6 m in 2010 (Boreham 2017). Moor House: within 0.05 m of the surface 83 % of the time, rarely under 0.20 m (Smart et al. 2013).
Kept unread for a later test: the ECN's own hourly levels at Moor House, and the dipwell records behind the Wicken papers.

Fixed before the first run:
- today both peats are far too dry: Wicken's lowest level is over 1 m down and never at the surface in winter;
- storage, yield and conductivity alone do not bring the water up. The floor does, at both places;
- with all of them Wicken's lowest is within 0.3 m of the published in each year, and Moor House is within 0.05 m in most months."""

import csv
import math
import sys
from pathlib import Path

import numpy as np
from holds import sourced
from pyproj import Transformer

from wold.engine import Engine, Places, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

HELD, DAY = 0.33, 86_400_000  # mm a day in a m/s
PEAT = {"fen": {"yield": 0.12, "k": 4.18e-6 * DAY, "deep": 3.8}, "pennine_moor": {"yield": 0.075, "k": 4.4e-10 * DAY, "deep": None}}
CASES = {"as it is": "", "storage": "s", "yield": "y", "conductivity": "k", "floor": "f", "all but floor": "syk", "all": "sykf", "all, stream lends nothing": "sykf0"}
LEVELS = {"fen": {2013: 0.83, 2014: 0.30, 2015: 0.50}}


def main():
    raw = Raw.default(download=False)
    points = [q for q in ((r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open())) if q[0] in PEAT]
    p, f = read([Path(sys.argv[1]) / q[0] for q in points], points)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    n = len(record.years)
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
    bank = np.array([h == "riverbank" for h in p.habitats])
    J, H = p.area.shape
    far = []
    for q in points:
        z = np.load(Path(sys.argv[2]) / f"{q[0]}.npz")
        far.append(float((np.minimum(z["d"], 5000) * z["a"]).sum() / z["a"].sum()))
    print(f"mean distance to a channel, m: {', '.join(f'{q[0]} {x:.0f}' for q, x in zip(points, far, strict=True))}; {n} recorded years, {record.years[0]} to {record.years[-1]}")
    for cover in ("grass", "forest"):
        print(f"\n{'sedge, moor: no leaves to catch rain' if cover == 'grass' else 'closed forest'}")
        for case, on in CASES.items():
            base, sy, seep = np.zeros((J, H)), np.zeros((J, H)), np.ones((J, H))
            for j, q in enumerate(points):
                m = PEAT[q[0]]
                y = m["yield"] if "y" in on else 0.08
                k = m["k"] if "k" in on else 156.0
                deep = m["deep"] or p.soil_depth[j]
                sy[j] = y
                if "f" in on:
                    base[j] = np.where((p.area[j] > 0) & ~bank, deep, 0)
                    seep[j] = 4 * y * far[j] ** 2 / (math.pi**2 * k / 1000 * deep)
            place = Places(p.names, p.habitats, p.area, p.soil_depth, p.height, p.wetness, p.texture, base=base, held_yield=sy, seep_days=seep, near=np.zeros(J))
            e = Engine(place, ["detailed"], ["limited" if "0" in on else "river"], ["off"], cover=cover)
            for j, q in enumerate(points):
                top, sub = sourced(p, f, j)
                if "s" in on:
                    top, sub = 1000 * HELD * np.minimum(p.soil_depth[j], 0.3), 1000 * HELD * np.maximum(p.soil_depth[j] - 0.3, 0)
                e.cap_top[j], e.cap[j] = top, top + sub
                if "k" in on:
                    e._hyd[j, :, 0] = PEAT[q[0]]["k"]
                if "y" in on:
                    e._yield[j] = PEAT[q[0]]["yield"]
                    e._top[j] = 1000 * e._yield[j] * (p.area[j] * p.height[j]).sum()
            e.state["soil"][0], e.state["subsoil"][0] = e.cap_top, e.cap - e.cap_top
            e.start = e.stored()
            depth, index = [], []
            for y in range(-10, n):  # ten years to settle
                o = e.year(w.year(y % n), keep=True)
                if y >= 0:
                    level = o["months"]["table"][0, :, None] / (1000 * e._yield[:, None, None])
                    d = np.maximum(p.height[..., None] - level, 0)
                    held = o["months"]["held"][0]
                    d = np.where((base[..., None] > 0) & (held > 0), np.minimum(d, base[..., None] - held / (1000 * sy[..., None])), d)
                    depth.append(d)
                    index.append(o["index"][0])
            assert np.abs(e.residual()).max() < 1e-6
            depth, index = np.stack(depth), np.stack(index)  # (years, places, habitats, months), (years, places, habitats)
            for j, name in enumerate(p.names):
                h = int(np.argmax(p.area[j]))  # the habitat that fills most of the cell
                d, low = depth[:, j, h], depth[:, j, h].max(-1)
                said = " ".join(f"{y}: {low[list(record.years).index(y)]:.2f} ({v:.2f})" for y, v in LEVELS.get(name, {}).items() if y in record.years)
                say = f"range in 2010 {np.ptp(d[list(record.years).index(2010)]):.2f}; {said}" if said else f"months within 0.05 m {(d <= 0.05).mean():.0%} (83 % of the time), under 0.20 m {(d > 0.2).mean():.0%} (rarely)"
                print(f"  {case:26s}{name:13s} lowest in a year {np.median(low):5.2f} ({np.quantile(low, .1):.2f} to {np.quantile(low, .9):.2f}), January {np.median(d[:, 0]):5.2f} m; {say}; "
                      f"index {index[:, j, h].mean():.3f}, too dry for alder {(index[:, j, h] <= .92).mean():.0%}")


if __name__ == "__main__":
    main()
