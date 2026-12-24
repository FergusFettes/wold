"""The volume under each removed reservoir against the volume reported for it (drowned_valleys.yaml).

uv run python experiments/drowned_valleys.py     two processes, some minutes; WOLD_RAW_PATH set"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
from scipy import ndimage

from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import HYDROLAKES, SIDES, os_vmd_natural, river_courses, valley
from wold.sources.terrain import os_terrain50

RES = 50.0


def one(job) -> tuple | None:
    name, poly, vol = job
    raw, (x0, y0, x1, y1) = Raw.default(download=False), poly.bounds
    g = Grid("EPSG:27700", RES, *(np.floor((v - 1500) / 1000) * 1000 for v in (x0, y0)), *(np.ceil((v + 1500) / 1000) * 1000 for v in (x1, y1)))
    z, p = os_terrain50(raw, g), poly.representative_point()
    lab, _ = ndimage.label(os_vmd_natural(raw, g)["removed_reservoir"], SIDES)
    i = lab[int((g.ymax - p.y) // RES), int((p.x - g.xmin) // RES)]
    if not i:
        return name, "not removed"
    here = lab == i
    deep = np.maximum(np.median(z[here]) - valley(z, here, river_courses(raw, g), RES), 0)[here]
    return name or "unnamed", here.sum() * RES**2 / 1e6, vol, deep.sum() * RES**2 / 1e6, deep.max()


def main() -> None:
    raw = Raw.default(download=False)
    lakes = gpd.read_file(f"zip://{raw.get('hydrolakes', HYDROLAKES).resolve()}!HydroLAKES_polys_v10_shp/HydroLAKES_polys_v10.shp", bbox=(-8.2, 49.8, 1.9, 60.9))
    lakes = lakes[(lakes["Lake_type"] == 2) & lakes["Vol_src"].isin([1, 2]) & (lakes["Country"] == "United Kingdom")].to_crs("EPSG:27700")
    jobs = list(zip(lakes["Lake_name"], lakes.geometry, lakes["Vol_total"], strict=True))
    print(f"{len(jobs)} reservoirs with a reported volume", flush=True)
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    left = [x for x in rows if len(x) == 2]
    print(f"{len(left)} left out, not among the removed:", ", ".join(str(x[0]) for x in left)[:300])
    rows = [x for x in rows if len(x) > 2]
    r = np.array([x[1:] for x in rows])
    ratio = r[:, 2] / r[:, 1]
    for i in np.argsort(-r[:, 1])[:14]:
        print(f"{rows[i][0][:28]:29}{r[i, 0]:6.1f} km2  reported {r[i, 1]:7.1f}  made {r[i, 2]:7.1f} million m3  {ratio[i]:5.2f}  deepest {r[i, 3]:5.1f} m")
    off = np.abs(np.log(np.maximum(ratio, 1e-6)))
    print(f"{len(r)} reservoirs: middle {np.median(ratio):.2f}, quarters {np.quantile(ratio, 0.25):.2f} to {np.quantile(ratio, 0.75):.2f}; within 1.5 {np.mean(off < np.log(1.5)):.0%}, within 2 {np.mean(off < np.log(2)):.0%}; all together {r[:, 2].sum() / r[:, 1].sum():.2f}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
