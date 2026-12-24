"""The volume under each removed reservoir against the volume reported for it (drowned_valleys.yaml).

uv run python experiments/drowned_valleys.py     two processes, some minutes; WOLD_RAW_PATH set"""

import math
import warnings
from concurrent.futures import ProcessPoolExecutor

import geopandas as gpd
import numpy as np
from scipy import ndimage

from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import HYDROLAKES, STEPS, os_vmd_natural, river_courses
from wold.sources.terrain import os_terrain50

RES = 50.0
VALLEY_WINDOW_M = 20_000.0  # a reservoir is looked for whole this far past a box: longer than any in Britain
DAM_FOOT_M = 250.0  # the river below a dam is at its lowest this far down, as habitat's bed_reach_m
SIDES = np.ones((3, 3), bool)


def _sheet(open_: np.ndarray, value: np.ndarray, corners: bool) -> np.ndarray:
    """`value` where not `open_`; there the mean of the neighbours, four or eight, that are finite: the smoothest sheet held by its edge."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    rows, cols = np.nonzero(open_)
    n, at = len(rows), np.full(open_.shape, -1)
    at[rows, cols] = np.arange(n)
    rhs, count, ij = np.zeros(n), np.zeros(n), []
    for dr, dc in STEPS[: 8 if corners else 4]:
        r, c = rows + dr, cols + dc
        ok = (r >= 0) & (r < open_.shape[0]) & (c >= 0) & (c < open_.shape[1])
        k = np.flatnonzero(ok)
        r, c = r[k], c[k]
        inner, edge = open_[r, c], ~open_[r, c] & np.isfinite(value[r, c])
        ij.append(np.stack([k[inner], at[r[inner], c[inner]]]))
        np.add.at(rhs, k[edge], value[r[edge], c[edge]])
        np.add.at(count, k[inner | edge], 1)
    i, j = np.concatenate(ij, 1)
    a = coo_matrix((np.r_[count, -np.ones(len(i))], (np.r_[np.arange(n), i], np.r_[np.arange(n), j])), shape=(n, n)).tocsr()
    out = value.copy()
    out[rows, cols] = spsolve(a, rhs)
    return out


def bed(run: np.ndarray, ends: list[tuple[np.ndarray, float]], top: float) -> np.ndarray:
    """Levels along the river pixels `run`, nan where no way leads. `ends` are the pixels just outside where it goes on, with their levels. The lowest is the dam. The farthest
    inlet falls evenly to it, and each nearer one evenly to the river it meets. No inlet starts above `top`, the old water."""
    from heapq import heappop, heappush

    out = np.full(run.shape, np.nan)
    foot = min(range(len(ends)), key=lambda i: ends[i][1])
    way, back, queue = {}, {}, []
    for p in map(tuple, np.argwhere(ndimage.binary_dilation(ends[foot][0], SIDES) & run)):
        heappush(queue, (1.0, p, None))
    while queue:
        d, p, q = heappop(queue)
        if p in way:
            continue
        way[p], back[p] = d, q
        for s in STEPS:
            n = p[0] + s[0], p[1] + s[1]
            if 0 <= n[0] < run.shape[0] and 0 <= n[1] < run.shape[1] and run[n] and n not in way:
                heappush(queue, (d + float(np.hypot(*s)), n, p))
    heads = []
    for i, (px, level) in enumerate(ends):
        near = [p for p in map(tuple, np.argwhere(ndimage.binary_dilation(px, SIDES) & run)) if p in way]
        if i != foot and near:
            heads.append((way[min(near, key=way.get)], min(near, key=way.get), min(level, top)))
    for d, p, level in sorted(heads, reverse=True):
        path = []
        while p is not None and np.isnan(out[p]):
            path.append(p)
            p = back[p]
        low, at = (ends[foot][1], 0.0) if p is None else (out[p], way[p])
        for q in path:
            out[q] = low + max(level - low, 0.0) * (way[q] - at) / max(d - at, 1e-9)
    return out


def valley(z: np.ndarray, water: np.ndarray, course: np.ndarray, res: float) -> np.ndarray:
    """The ground `z` with a valley under the reservoir `water`: its river falls evenly from its farthest inlet to its lowest below the dam (`bed`), and the sides are
    the smoothest sheet between river and shore. `course` marks the pixels of mapped rivers."""
    gone = ndimage.binary_dilation(water, SIDES) & np.isfinite(z)
    line, outside = course & gone, course & ~gone & np.isfinite(z)
    top, river = float(np.median(z[water & np.isfinite(z)])), np.full(z.shape, np.nan)
    lab, n = ndimage.label(line, SIDES)
    for i in range(1, n + 1):
        run = lab == i
        ends, m = ndimage.label(ndimage.binary_dilation(run, SIDES) & outside, SIDES)
        reach = [(ends == e, ndimage.binary_dilation(ends == e, SIDES, iterations=max(round(DAM_FOOT_M / res), 1), mask=outside)) for e in range(1, m + 1)]
        if m > 1:
            river = np.fmin(river, bed(run, [(px, float(z[r].min())) for px, r in reach], top))
    held = np.where(np.isfinite(river), river, np.where(gone, np.nan, z))
    return np.where(gone, np.minimum(_sheet(gone & ~np.isfinite(river), held, False), z), z)


def without_reservoirs(raw: Raw, grid: Grid, z: np.ndarray, terrain) -> np.ndarray:
    """Heights `z` of a British grid with a valley under each reservoir that `os_vmd_natural` removes. `terrain` reads heights on a grid."""
    pad = math.ceil(VALLEY_WINDOW_M / grid.res)
    wide = grid.refine(1, pad_cells=pad)
    lab, n = ndimage.label(os_vmd_natural(raw, wide)["removed_reservoir"], SIDES)
    if not n:
        return z
    whole, course, out = terrain(raw, wide), river_courses(raw, wide), z.copy()
    ny, nx = lab.shape
    room = math.ceil(DAM_FOOT_M / grid.res) + 3
    for i, (r, c) in enumerate(ndimage.find_objects(lab), 1):
        if r.start == 0 or c.start == 0 or r.stop == ny or c.stop == nx or r.stop < pad or c.stop < pad or r.start > ny - pad or c.start > nx - pad:
            continue
        w = slice(max(r.start - room, 0), r.stop + room), slice(max(c.start - room, 0), c.stop + room)
        here = lab[w] == i
        new = valley(whole[w], here, course[w], grid.res)
        hit = ndimage.binary_dilation(here, SIDES)
        rr, cc = np.nonzero(hit)
        gr, gc = rr + w[0].start - pad, cc + w[1].start - pad
        k = (gr >= 0) & (gr < z.shape[0]) & (gc >= 0) & (gc < z.shape[1])
        out[gr[k], gc[k]] = new[rr[k], cc[k]]
    return out


def one(job) -> tuple | None:
    name, poly, vol = job
    raw, (x0, y0, x1, y1) = Raw.default(download=False), poly.bounds
    g = Grid("EPSG:27700", RES, *(np.floor((v - 1500) / 1000) * 1000 for v in (x0, y0)), *(np.ceil((v + 1500) / 1000) * 1000 for v in (x1, y1)))
    z, p = os_terrain50(raw, g), poly.representative_point()
    lab, _ = ndimage.label(os_vmd_natural(raw, g)["removed_reservoir"], SIDES)
    i = lab[int((g.ymax - p.y) // RES), int((p.x - g.xmin) // RES)]
    if not i:
        return str(name), "not removed"
    here = lab == i
    deep = np.maximum(np.median(z[here]) - valley(z, here, river_courses(raw, g), RES), 0)[here]
    return str(name), here.sum() * RES**2 / 1e6, vol, deep.sum() * RES**2 / 1e6, deep.max()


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
    rows = [x for x in rows if len(x) > 2 and x[0] != "Loch Quoich"]
    r = np.array([x[1:] for x in rows])
    ratio = r[:, 2] / r[:, 1]
    for i in np.argsort(-r[:, 1])[:14]:
        print(f"{rows[i][0][:28]:29}{r[i, 0]:6.1f} km2  reported {r[i, 1]:7.1f}  made {r[i, 2]:7.1f} million m3  {ratio[i]:5.2f}  deepest {r[i, 3]:5.1f} m")
    off = np.abs(np.log(np.maximum(ratio, 1e-6)))
    print(f"{len(r)} reservoirs: middle {np.median(ratio):.2f}, quarters {np.quantile(ratio, 0.25):.2f} to {np.quantile(ratio, 0.75):.2f}; within 1.5 {np.mean(off < np.log(1.5)):.0%}, within 2 {np.mean(off < np.log(2)):.0%}; all together {r[:, 2].sum() / r[:, 1].sum():.2f}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
