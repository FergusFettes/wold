"""What texture does to the water a soil holds in the engine, and what it would do if the store followed it (texture_store.yaml).

uv run python experiments/texture_store.py STORE"""

import sys

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.params import VALUE
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

PLACES = [("Glen Affric", 219500, 823500), ("Knepp", 515500, 120500), ("Thursley", 490500, 141500)]
# Water held between -33 and -1500 kPa, mm a metre: Rawls, Brakensiek and Saxton 1982, from memory: for size only
HOLDS = {"sand": 58, "loamy_sand": 70, "sandy_loam": 112, "loam": 153, "silt_loam": 197, "clay_loam": 121, "silty_clay": 137, "clay": 124}


def main(store: str) -> None:
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    rec = Record.of([terraclimate(Raw.default(), *to.transform(x, y)) for _, x, y in PLACES])
    n = len(rec.years)
    for rule in ("lookup", "named"):
        p, g = read([store] * 3, PLACES, texture_rule=rule)
        w = Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
        got = {}
        for follow in (False, True):
            e = Engine(p, ["simple"], ["limited"], ["on"])
            if follow:
                share = np.array([[HOLDS[t] for t in row] for row in p.texture]) / VALUE["awc_mm_m"]
                e.cap, e.cap_top = e.cap * share, e.cap_top * share
                e.state["soil"] = np.minimum(e.state["soil"], e.cap)
            index = []
            for y in range(n):
                e.accept(np.full(e.seen.shape, 0.8))
                index.append(e.year(w.year(y))["index"][0])
            got[follow] = np.array(index), e.cap.copy()
        for j, name in enumerate(p.names):
            for h in (p.habitats.index("upper_slope"), p.habitats.index("lower_slope")):
                if p.area[j, h] > 0:
                    (i0, c0), (i1, c1) = got[False], got[True]
                    worst = lambda i: np.sort(i[:, j, h])[:5].mean()  # noqa: B023, E731
                    print(f"{rule:7s}{name:12s}{p.habitats[h]:12s}{p.texture[j, h]:11s} soil {p.soil_depth[j, h]:.2f} m | store now {c0[j, h]:4.0f} mm ({c0[j, h] / p.soil_depth[j, h]:.0f} a metre), index {i0[:, j, h].mean():.3f}, five worst {worst(i0):.3f}"
                          f" | by texture {c1[j, h]:4.0f} mm, {i1[:, j, h].mean():.3f}, {worst(i1):.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
