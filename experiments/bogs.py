"""A floor that holds water up, at bogs picked by bogs.yaml's rule: what the model says of the water table, before the published levels are read. No trees.
Reruns take X as twice the mean channel distance (#77). The recorded results used the mean.

uv run python experiments/bogs.py out/bogs [sites]     (WOLD_RAW_PATH set; stores cut by cut_places.sh; `sites` or `second`, a block of bogs.yaml)

As at Moor House in peat.py: the floor is at the foot of the soil, water over it drains sideways in 4 S X^2 / (pi^2 K D) days, and nothing is fitted. Soils:
silt loam as in the engine; peat's measured storage, yield and conductivity; and on top of those, loose surface peat and bog moss that evaporates less over a
deep table, singly and together. With loose peat the yield below it is 0.17 (van der Schaaf 1999: 0.15 to 0.20). Vegetation is open. The model steps by the month, so a share of
time is a share of month ends. Depth is that of the habitat the plot lies in if the site gives one, else of the habitat that fills most of the cell."""

import csv
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from holds import sourced
from peat import HELD, PEAT
from pyproj import Transformer
from stream import streams

from wold.engine import Engine, Places, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

AS = PEAT["pennine_moor"]
SOILS = {"no floor": "", "floor": "f", "floor and peat": "fp", "moss": "fpm", "loose": "fpl", "loose and moss": "fplm"}


def main():
    root = Path(sys.argv[1])
    raw = Raw.default(download=False)
    sites = yaml.safe_load((Path(__file__).parent / "bogs.yaml").read_text())[sys.argv[2] if len(sys.argv) > 2 else "sites"]
    points = [(k, float(s["x"]), float(s["y"])) for k, s in sites.items()]
    p, f = read([root / q[0] for q in points], points)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    n, (J, H) = len(record.years), p.area.shape
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
    bank = np.array([h == "riverbank" for h in p.habitats])
    far = np.zeros(J)
    for j, q in enumerate(points):
        saved = root / f"{q[0]}.npz"
        if not saved.exists():
            d, a, k, flow = streams(raw, root / q[0], q)
            np.savez(saved, d=d, a=a, k=k, flow=flow)
        z = np.load(saved)
        far[j] = (np.minimum(z["d"], 5000) * z["a"]).sum() / z["a"].sum()
    rows = []
    for soil, has in SOILS.items():
        peat, base = "p" in has, np.where((p.area > 0) & ~bank & ("f" in has), p.soil_depth, 0)
        sy, k = (0.17 if "l" in has else AS["yield"], AS["k"]) if peat else (0.08, 312.0)
        seep = 4 * sy * (2 * far[:, None]) ** 2 / (math.pi**2 * k / 1000 * np.maximum(p.soil_depth, 0.1))
        e = Engine(Places(p.names, p.habitats, p.area, p.soil_depth, p.height, p.wetness, p.texture, base=base, held_yield=np.full((J, H), sy), seep_days=seep,
                          loose=np.where(base > 0, far[:, None], 0) if "l" in has else None, moss=(base > 0) if "m" in has else None),
                   ["detailed"], ["river"], ["off"], cover="grass")
        for j in range(J):
            top, sub = sourced(p, f, j)
            if peat:
                top, sub = 1000 * HELD * np.minimum(p.soil_depth[j], 0.3), 1000 * HELD * np.maximum(p.soil_depth[j] - 0.3, 0)
                e._hyd[j, :, 0] = k
            e.cap_top[j], e.cap[j] = top, top + sub
        e.state["soil"][0], e.state["subsoil"][0] = e.cap_top, e.cap - e.cap_top
        e.start = e.stored()
        depth = []
        for y in range(-10, n):  # ten years to settle
            o = e.year(w.year(y % n), keep=True)["months"]
            if y >= 0:
                d = np.maximum(p.height[..., None] - o["table"][0, :, None] / (1000 * e._yield[:, None, None]), 0)
                depth.append(np.where((base[..., None] > 0) & (o["held"][0] > 0), np.minimum(d, np.stack([e.water_depth(o["held"][0, ..., m]) if has else d[..., m] for m in range(12)], -1)), d))
        assert np.abs(e.residual()).max() < 1e-6
        depth = np.stack(depth)  # years, places, habitats, months
        print(f"\n{soil}: water table, m below ground, month ends")
        for j, (name, s) in enumerate(sites.items()):
            h = p.habitats.index(s["habitat"]) if s.get("habitat") else int(np.argmax(np.where(bank, 0, p.area[j])))
            on = [i for i, y in enumerate(record.years) if s["years"][0] <= y <= s["years"][1]]
            d = depth[on, j, h]
            print(f"  {name:16s} {f['cover'][j]}, {p.habitats[h]} {p.area[j, h]:.0%} of the cell, soil {p.soil_depth[j, h]:.2f} m, {far[j]:.0f} m to a channel; {s['years'][0]} to {s['years'][1]}: "
                  f"mean {d.mean():.2f}, median {np.median(d):.2f}, lowest in a year {np.median(d.max(1)):.2f} ({d.max(1).min():.2f} to {d.max(1).max():.2f}); "
                  f"within 0.05 m {(d <= .05).mean():.0%}, 0.10 m {(d <= .1).mean():.0%}, 0.20 m {(d <= .2).mean():.0%}")
            rows += [(name, soil, int(record.years[i]), m + 1, round(float(depth[i, j, h, m]), 3)) for i in range(n) for m in range(12)]
    with (root / ("levels.csv" if len(sys.argv) < 3 else f"levels-{sys.argv[2]}.csv")).open("w", newline="") as fh:
        csv.writer(fh).writerows([("site", "soil", "year", "month", "depth_m"), *rows])


if __name__ == "__main__":
    main()
