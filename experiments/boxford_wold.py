"""wold's depth to water in Boxford's square, 2012 to 2014 (river_soil_water.yaml).

uv run python experiments/boxford_wold.py STORE"""

import sys

import numpy as np

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

s = sys.argv[1]
r = Record.of([terraclimate(Raw.default(), -1.384, 51.445)])
on = (r.years >= 2011) & (r.years <= 2014)
r = Record(r.years[on], r.tas[on], r.pr[on], r.pet[on])
print(r.years)
pts = [("b", 442879, 172000)]
p, f = read([s], pts)
print("cover", f["cover"], "rock", f["rock"], "bog", p.bog, "fen", p.fen)
print([(h, round(a, 2), round(z, 2), t) for h, a, z, t in zip(p.habitats, p.area[0], p.height[0], p.texture[0])])
for name, kw in (("table, as default", {}), ("table by rock", dict(rock_table=True))):
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **kw)
    w = Weather(f["tas"], f["pr"], f["pet"], r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    t = np.stack([e.year(w.year(y), keep=True)["months"]["table"][0] for y in range(len(r.years))])[1:] / 1000 / e._yield[None, :, None]
    for h in ("riverbank", "floodplain", "valley_floor"):
        j = p.habitats.index(h)
        if p.area[0, j] > 0:
            d = p.height[0, j] - t[:, 0]
            print(name, h, "summer", np.round(d[:, 4:9].mean(), 2), "winter", np.round(d[:, [0, 1, 11]].mean(), 2), "range", np.round([d.min(), d.max()], 2))
