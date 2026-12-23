"""Hunworth Meadow by the River Glaven, embanked to March 2009 and open to the river after: the floodplain's water by month (hunworth.yaml).

uv run python experiments/hunworth.py STORE     WOLD_RAW_PATH set"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import stream
from pyproj import Transformer
from wicken import SETTLE

from wold.engine import Engine, Record, Weather
from wold.engine.flood import flood_months
from wold.engine.params import TEXTURES
from wold.engine.site import read
from wold.grid import Grid
from wold.habitat import GAUGED_FLOOD_DAYS
from wold.sources import Raw
from wold.sources.climate import sunny
from wold.sources.records import haduk_rain, terraclimate

LON, LAT = 1 + 3 / 60 + 55.45 / 3600, 52 + 52 / 60 + 55.53 / 3600  # Clilverd et al. 2013
WIDE = 60.0  # m, the meadow is 40 to 80 m wide, a hillside on one side and the river on the other
OPEN = (2009, 3)  # April 2009 is the first whole month without banks


def main(store: str) -> None:
    stream.NATION = Path(store)
    raw = Raw.default()
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(LON, LAT)
    p, g = read([store], [("hunworth", x, y)])
    s, rain = terraclimate(raw, LON, LAT), haduk_rain(raw, x, y)
    both = np.intersect1d(s["years"], rain["years"])
    rec = Record.of([{k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]}])
    e0, n0 = x // 1000 * 1000, y // 1000 * 1000
    new = sunny(raw, Grid("EPSG:27700", 1000.0, e0, n0, e0 + 1000, n0 + 1000), np.array([[float(g["elevation"][0])]]))[0]
    h, n, years = p.habitats.index("floodplain"), len(rec.years), np.asarray(rec.years)
    print(f"{x:.0f}, {y:.0f}: floodplain {p.area[0, h]:.1%} of the square, soil {p.soil_depth[0, h]:.1f} m of {p.texture[0, h]}, bedrock {g['rock'][0]}, cover {g['cover'][0]}, rain {g['pr'].sum():.0f} mm, asked {new.sum():.0f} mm")
    days = GAUGED_FLOOD_DAYS * flood_months(stream.runoff(Path(store), "hunworth", rec, 0)[:-1])
    print("flood days", {int(v): days[k].sum().round(1) for k, v in enumerate(years) if 2006 <= v <= 2010})
    _, _, k, sy = TEXTURES[str(p.texture[0, h])]
    slow = 4 * sy * WIDE**2 / (np.pi**2 * k / 1000 * p.soil_depth[0, h])
    was = np.full(p.area.shape, 0.0)
    own = dict(base=was.copy(), held_yield=was + 1.0, seep_days=was + 1.0)
    own["base"][0, h], own["held_yield"][0, h], own["seep_days"][0, h] = p.soil_depth[0, h], sy, slow

    for title, q in (("as wold draws it", p), (f"the meadow's own width, {WIDE:.0f} m", replace(p, **own))):
        for air, pet in (("sun", new), ("warmth", g["pet"])):
            got = {}
            for flood in ("never", "always", "once the banks are gone"):
                w = Weather(g["tas"], g["pr"], pet, rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
                e, out = Engine(q, ["simple"], ["limited"], ["grass"], held_floodplain=True), []
                for i in range(-SETTLE, n):
                    e.accept(np.zeros(e.seen.shape))
                    j = max(i, i % SETTLE)
                    wet = days[j] * (flood == "always" or (flood == "once the banks are gone" and np.array([(years[j], m) >= OPEN for m in range(12)])))
                    out.append(e.year(w.year(j) | {"flooded": wet[None, None]})["water_depth"][0, 0, h])
                assert np.abs(e.residual()).max() < 1e-6
                got[flood] = np.array(out[SETTLE:])
            at = lambda d, y0, m0, k: d.ravel()[(np.flatnonzero(years == y0)[0] * 12 + m0) + np.arange(k)]  # noqa: E731
            print(f"{title}, {air}, seeps in {e._seep.reshape(-1, len(p.habitats))[0, h]:.0f} days")
            for flood, d in got.items():
                print(f"  {flood:24s} Jun-Sep 2007 {at(d, 2007, 5, 4).mean():.2f}, 2008 {at(d, 2008, 5, 4).mean():.2f}, 2009 {at(d, 2009, 5, 4).mean():.2f}; Dec-Feb 07/08 {at(d, 2007, 11, 3).mean():.2f}, 08/09 {at(d, 2008, 11, 3).mean():.2f}, 09/10 {at(d, 2009, 11, 3).mean():.2f}; usual summer {np.median(d[:, 5:9].mean(1)):.2f}, winter {np.median(d[:, [0, 1, 11]].mean(1)):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
