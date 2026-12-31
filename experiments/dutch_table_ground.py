"""The ground under the chosen Dutch wells, from maps alone (experiments/dutch_table.yaml). Writes out/dutch/ground.npz.

uv run python experiments/dutch_table_ground.py squares  # wold's habitats of each well's 1 km cell, and distances to mapped water
uv run python experiments/dutch_table_ground.py banks    # height of the nearest water, from the 0.5 m height map
"""

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np
import rasterio
import shapely
from rasterio.features import rasterize
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from dutch_table_get import KEPT, OUT, PAD, SIDE, Soil, chosen, corner, get, used

from wold import habitat
from wold.grid import Grid

RES, F = 25.0, 40
WIDE = ("3 - 6 meter", "6 - 12 meter", "12 - 50 meter", "50 - 125 meter", "> 125 meter")


def terrain(q: str) -> tuple[Grid, np.ndarray]:
    x, y = corner(q)
    g = Grid("EPSG:28992", RES, x - PAD, y - PAD, x + SIDE + PAD, y + SIDE + PAD)
    z = np.full(g.shape, np.nan)
    for j in range(4):
        path = OUT / "heights" / f"{q}_{j}.tif"
        if path.exists():
            with rasterio.open(path) as src:
                a = src.read(1).astype(float)
                a[(a == src.nodata) | (np.abs(a) > 1000)] = np.nan
            z[g.shape[0] - (j + 1) * 290 : g.shape[0] - j * 290] = a
    return g, z


def filled(z: np.ndarray) -> np.ndarray:
    """Gaps, which are water and buildings, take the nearest height; the edge of the country, more than 1 km from any, stays out."""
    gap = ~np.isfinite(z)
    far, at = ndimage.distance_transform_edt(gap, return_indices=True)
    return np.where(far * RES > 1000, np.nan, z[tuple(at)])


def mapped(q: str) -> dict[str, np.ndarray]:
    """Shapes of mapped water: `any` with water in it, `main` of 3 m or wider or main drainage, `dry` ditches, `area` open water."""
    out, seen = {"any": [], "main": [], "dry": [], "area": []}, set()
    for path in sorted((OUT / "water").glob(f"{q}_*.json")):
        for layer, (width, kind, head, lies, _, i), shape in json.loads(path.read_text()):
            if i in seen or lies == "in duiker" or "droogvallend" in kind:
                continue
            seen.add(i)
            if kind == "greppel, droge sloot":
                out["dry"].append(shape)
                continue
            out["any"].append(shape)
            if kind == "waterloop" and (head == "ja" or width in WIDE):
                out["main"].append(shape)
            if layer == "vlak":
                out["area"].append(shape)
    return {k: shapely.from_geojson([json.dumps(s) for s in v]) if v else np.zeros(0, object) for k, v in out.items()}


def square(q: str) -> list[dict]:
    warnings.simplefilter("ignore")
    wells = [r for r in chosen() if r["square"] == q]
    grid, raw = terrain(q)
    z, water = filled(raw), mapped(q)
    burn = lambda shapes, touch: rasterize(shapes, grid.shape, transform=grid.transform, all_touched=touch).astype(bool) if len(shapes) else np.zeros(grid.shape, bool)  # noqa: E731
    lake, course = burn(water["area"], False), burn(water["main"], True)
    px = habitat.classify(z, grid, lake & np.isfinite(z), 300.0, cell=F, courses=course)
    wet = lake | burn(water["any"], True)
    drains = (px.area_km2 >= habitat.P["channel_min_km2"]) | lake
    way = ndimage.distance_transform_edt(~drains) * RES
    trees = {k: shapely.STRtree(water[k]) for k in ("any", "main", "dry")}
    soil, out = Soil(), []
    for r in wells:
        x, y = float(r["x_rd"]), float(r["y_rd"])
        row, col = int((grid.ymax - y) // RES), int((x - grid.xmin) // RES)
        r0, c0 = row // F * F, col // F * F
        cell = slice(r0, r0 + F), slice(c0, c0 + F)
        h = habitat.summarise(habitat.Pixels(**{k: v[cell] for k, v in vars(px).items() if v is not None}), F, None)
        cx, cy = np.meshgrid(grid.xmin + (c0 + np.arange(2, F, 4)) * RES, grid.ymax - (r0 + np.arange(2, F, 4)) * RES)
        grounds = soil.at(cx.ravel(), cy.ravel())
        textures = [t for _, t, _ in grounds if t] or [r["texture"]]
        well = shapely.Point(x, y)
        ring = well.buffer(500)
        one = {"id": r["bro_id"], "z": raw[row, col], "cell_z": np.nanmean(z[cell]), "kind": int(px.kind[row, col]), "hand": px.height[row, col], "slope": np.nanmean(px.slope[cell]),
               "to_channel": way[cell].mean(), "texture": max(sorted(set(textures)), key=textures.count), "peat": np.mean([u == "Veengronden" for *_, u in grounds]),
               "wet_share": wet[cell].mean(), "low": np.nanpercentile(z[cell], 5)} | {k: v[0, 0] for k, v in h.items()}
        for k, tree in trees.items():
            near = tree.nearest(well)
            if near is None:
                one |= {f"{k}_m": np.nan, f"{k}_at": np.full(2, np.nan)}
            else:
                line = tree.geometries[near]
                p = shapely.shortest_line(well, line)
                one |= {f"{k}_m": p.length, f"{k}_at": shapely.get_coordinates(p)[-1]}
            edge = tree.geometries[tree.query(ring, predicate="intersects")]
            long = np.where(np.isin(shapely.get_type_id(edge), (3, 6)), 0.5, 1.0)  # an area has two sides
            one[f"{k}_km"] = float((shapely.length(shapely.intersection(edge, ring)) * long).sum() / 1000 / (ring.area / 1e6)) if len(edge) else 0.0
        out.append(one)
    return out


def squares():
    with ProcessPoolExecutor(4) as ex:
        rows = {o["id"]: o for part in ex.map(square, used()) for o in part}
    order = [r["bro_id"] for r in chosen()]
    np.savez(KEPT / "ground.npz", **{k: np.array([rows[i][k] for i in order]) for k in rows[order[0]]})


def banks():
    """Water stands about as high as the lowest ground at its edge: the 5th percentile of the 0.5 m heights within 10 m of the nearest point of mapped water. `well` is the ground at the well, the middle within 5 m."""
    d = np.load(KEPT / "ground.npz")
    rows = chosen()

    def one(job):
        i, k, x, y, reach, share = job
        to = OUT / "banks" / f"{i}_{k}.tif"
        if not np.isfinite(x):
            return np.nan
        if not to.exists():
            a, b = round(x * 2) / 2, round(y * 2) / 2
            to.write_bytes(get("https://service.pdok.nl/rws/ahn/wcs/v1_0?service=WCS&version=2.0.1&request=GetCoverage&coverageId=dtm_05m&format=image/tiff"
                               f"&subset=x({a - reach},{a + reach})&subset=y({b - reach},{b + reach})"))
        with rasterio.open(to) as src:
            v = src.read(1).astype(float)
            v = v[(v != src.nodata) & (np.abs(v) < 1000)]
        return float(np.percentile(v, share)) if v.size > 20 else np.nan

    (OUT / "banks").mkdir(exist_ok=True)
    jobs = [(i, k, *d[f"{k}_at"][n], 10, 5) for k in ("any", "main", "dry") for n, i in enumerate(d["id"])]
    jobs += [(r["bro_id"], "well", float(r["x_rd"]), float(r["y_rd"]), 5, 50) for r in rows]
    with ThreadPoolExecutor(4) as ex:
        got = np.array(list(ex.map(one, jobs))).reshape(4, -1)
    np.savez(KEPT / "banks.npz", id=d["id"], **dict(zip(("any", "main", "dry", "well"), got, strict=True)))
    print("found", np.isfinite(got).mean(1).round(2))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
