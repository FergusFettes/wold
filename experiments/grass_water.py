"""What grass between crowns drinks on floodplains, and what less thirsty grass would change (grass_water.yaml).

uv run python experiments/grass_water.py STORE     about a minute"""

import sys

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

PLACES = {"Humber": (487_500, 421_500), "Trent": (479_500, 353_500), "Great Ouse": (518_500, 270_500), "Thames": (445_500, 206_500), "Severn": (385_500, 228_500)}
SEASON = slice(3, 9)
DEMAND = (1.0, 0.8, 0.7, 0.4)  # of grass between crowns over a closed forest's; 0.4 is bare ground


def main(store: str) -> None:
    points = [(k, *v) for k, v in PLACES.items()]
    p, f = read([store] * len(points), points)
    to, raw = Transformer.from_crs(27700, 4326, always_xy=True), Raw.default()
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    n = len(record.years)
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(n)[None], np.zeros(1, int), ["simple"])
    j = p.habitats.index("floodplain")
    print("floodplain share of the land", dict(zip(p.names, p.area[:, j].round(2), strict=True)))
    for cover in (0.0, 0.5, 0.7):
        for demand in DEMAND:
            e = Engine(p, ["detailed"], ["simple"], ["on"], bog=False)
            e._open[:] = demand
            e.accept(np.full(e.seen.shape, cover))
            drank, want, rain, deep = (np.zeros((n, len(points))) for _ in range(4))
            for y in range(-3, n):
                c = w.year(max(y, 0))
                out = e.year(c, keep=True)
                if y >= 0:
                    drank[y] = out["months"]["evap"][0, :, j][..., SEASON].sum(-1)
                    want[y], rain[y] = c["pet"][0][:, SEASON].sum(-1), c["pr"][0][:, SEASON].sum(-1)
                    deep[y] = out["water_depth"][0, :, j][..., SEASON].mean(-1)
            dry = np.argsort((want - rain).mean(1))[-n // 10:]
            print(f"cover {cover}, open ground {demand}: Apr-Sep drank over potential, mean {np.round((drank / want).mean(0), 2)}, driest tenth {np.round((drank / want)[dry].mean(0), 2)}"
                  f" | mm {np.round(drank.mean(0))} | water at {np.round(deep.mean(0), 2)} m, driest tenth {np.round(deep[dry].mean(0), 2)} | years within 0.3 m {np.round((deep < 0.3).mean(0), 2)}")
    print("April to September, mm: potential", want.mean(0).round(), "rain", rain.mean(0).round())


if __name__ == "__main__":
    main(sys.argv[1])
