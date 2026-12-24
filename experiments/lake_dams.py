"""Reservoirs that a store's natural water still holds: HydroLAKES polygons (10 ha and more) of Great Britain, the share of each under the store's
inland water, and the names OS gives within 100 m. WOLD_RAW_PATH must reach hydrolakes and os_open_names.
uv run python experiments/lake_dams.py STORE"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely

from wold.sources import Raw
from wold.sources.ground import HYDROLAKES, _water_names
from wold.store import fetch

HELD = 0.3  # a polygon counts as kept over this share

raw = Raw.default(download=False)
g = gpd.read_file(f"zip://{raw.get('hydrolakes', HYDROLAKES).resolve()}!HydroLAKES_polys_v10_shp/HydroLAKES_polys_v10.shp",
                  bbox=(-8.7, 49.8, 1.9, 60.9), columns=["Lake_type", "Country", "Lake_area"])
g = g[g.Country == "United Kingdom"].to_crs(27700)
at = g.representative_point()
g = g[~((at.x < 190e3) & at.y.between(480e3, 620e3))].reset_index(drop=True)  # Northern Ireland
water = np.nan_to_num(fetch((0, 0, 660000, 1230000), "open", Path(sys.argv[1])).fields["open_water_fraction"])


def kept(p) -> float:
    """Most of `p` that the water of the squares it touches can cover."""
    x0, y0, x1, y1 = (int(v // 1000) for v in p.bounds)
    parts = [(p.intersection(shapely.box(x * 1e3, y * 1e3, x * 1e3 + 1e3, y * 1e3 + 1e3)).area / 1e6, water[1229 - y, x])
             for x in range(max(x0, 0), min(x1, 659) + 1) for y in range(max(y0, 0), min(y1, 1229) + 1)]
    return sum(min(a, w) for a, w in parts) / max(sum(a for a, _ in parts), 1e-9)


g["kept"] = [kept(p) for p in g.geometry]
names = _water_names(raw, (0, 0, 660000, 1230000))
i, j = shapely.STRtree(g.geometry.values).query(names.geometry.values, predicate="dwithin", distance=100)
said = [", ".join(sorted(set(names["name"].iloc[i[j == k]].astype(str)))) for k in range(len(g))]
g["names"], g["km2"] = said, g.kept * g.Lake_area
held = g[g.kept > HELD]
print(f"{len(g):,} polygons, {len(held):,} kept, {held.km2.sum():,.0f} km2")
for what, m in (("listed as reservoirs by HydroLAKES", held.Lake_type == 2),
                ("listed as lakes, a reservoir by an OS name", (held.Lake_type != 2) & held.names.str.contains("reserv", case=False))):
    print(f"{what}: {m.sum()}, {held.km2[m].sum():.1f} km2;", "; ".join(held[m].sort_values("km2", ascending=False).names.head(8)))
print(f"listed as natural lakes with a dam: {(g.Lake_type == 3).sum()}")
