"""Engine alone: share of demand met against height over the stream, sourced storage, 73 recorded years, table on. No trees.

uv run python experiments/height_need.py     (WOLD_RAW_PATH set, stores in out/e1)"""

import csv
from dataclasses import replace

import numpy as np
from holds import sourced
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.params import TEXTURES
from wold.engine.site import read
from wold.engine.water import rise_max
from wold.sources import Raw
from wold.sources.records import terraclimate

pts = [
    (r["name"], float(r["x"]), float(r["y"]))
    for r in csv.DictReader(open("experiments/places.csv"))
    if r["name"] in ("coast", "fen", "sandy_heath", "dry_riverbank", "clay")
]
p, f = read([f"out/e1/{n}" for n, *_ in pts], pts)
to = Transformer.from_crs(27700, 4326, always_xy=True)
s = [terraclimate(Raw.default(download=False), *to.transform(x, y)) for _, x, y in pts]
rec = Record.of(s)
n = len(rec.years)
print("years", n, "| steady rise mm/day by gap below roots (m):")
for t in ("silt_loam", "sandy_loam", "clay"):
    hb, lam, ks, _ = TEXTURES[t]
    print("  ", t, {g: round(rise_max(g, ks, hb, lam), 2) for g in (0.5, 1, 1.5, 2, 3, 4)})
w = Weather(f["tas"], f["pr"], f["pet"], rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
shifts = (-3, -2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4)
res = {}
for d in shifts:
    q = replace(p, height=np.where(p.area > 0, np.maximum(p.height + d, 0), 0.0))
    e = Engine(q, ["detailed"], ["simple"], ["off"])
    for j in range(len(pts)):
        top, sub = sourced(p, f, j)
        e.cap_top[j], e.cap[j] = top, top + sub
    e.state["soil"][0], e.state["subsoil"][0] = e.cap_top, e.cap - e.cap_top
    ix, wt, lv = [], [], []
    for y in range(n):
        o = e.year(w.year(y))
        ix.append(o["index"][0])
        wt.append(o["wetness"][0])
        lv.append(e.state["table"][0] / (1000 * e._yield))
    res[d] = (np.array(ix), np.array(wt), np.array(lv))
for j, (name, *_) in enumerate(pts):
    print(f"\n{name}: table stands {res[0][2][:, j].mean():.2f} m over the stream in December")
    for k, h in enumerate(p.habitats):
        if p.area[j, k] < 0.02:
            continue
        print(f"  {h:12} area {p.area[j, k]:.2f} height {p.height[j, k]:.2f} | shift: years below 0.75 (oak, ash stop) / wetness")
        print("     " + "  ".join(f"{d:+g}: {(res[d][0][:, j, k] <= 0.75).mean():.0%}/{res[d][1][:, j, k].mean():.2f}" for d in shifts))
