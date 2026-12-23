"""What the wider swing of rain does to the drought index, 1950 to 2025 in order (rain_swing.yaml).

uv run python experiments/rain_drought.py STORE       the squares are those whose climate years are already on disk"""

import re
import sys

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather, swing
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

GROUPS = ((0, 700), (700, 1000), (1000, 9999))


def main(store: str) -> None:
    raw, points, series = Raw.default(), [], []
    to = Transformer.from_crs(4326, 27700, always_xy=True)
    for root in raw.roots if hasattr(raw, "roots") else [raw.root]:
        for f in sorted((root / "terraclimate").glob("*.csv")):
            lat, lon = map(float, re.fullmatch(r"(-?[\d.]+)_(-?[\d.]+)", f.stem).groups())
            x, y = to.transform(lon, lat)
            try:
                read([store], [(f.stem, x, y)])
            except (ValueError, IndexError):
                continue
            points.append((f.stem, x, y))
            series.append(terraclimate(raw, lon, lat))
    p, g = read([store] * len(points), points)
    record, year_rain = Record.of(series), g["pr"].sum(-1)
    for cover in ("grass", "forest"):
        got = {}
        for title, rec in (("as it is", record), ("wider", swing(record))):
            e = Engine(p, ["detailed"], ["simple"], ["off"], cover=cover, bog=False)
            w = Weather(g["tas"], g["pr"], g["pet"], rec, np.arange(len(rec.years))[None], np.zeros(1, int), ["simple"])
            got[title] = np.stack([(e.year(w.year(k))["index"][0] * p.area).sum(1) for k in range(len(rec.years))])
        for low, high in GROUPS:
            on = (year_rain >= low) & (year_rain < high)
            m = {k: (np.median(v[:, on].mean(0)), np.median(np.sort(v[:, on], 0)[:5].mean(0))) for k, v in got.items()}
            print(f"{cover:7s}rain {low:4d}-{high:<5d}{on.sum():3d} squares: mean {m['as it is'][0]:.3f} to {m['wider'][0]:.3f}; five worst years {m['as it is'][1]:.3f} to {m['wider'][1]:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
