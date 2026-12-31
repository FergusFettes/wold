"""Water, geology and depth-to-bedrock adapters."""

from __future__ import annotations

import math
import re
import warnings
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import geopandas as gpd
import numba
import numpy as np
import pandas as pd
import shapely
import yaml
from affine import Affine
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import box

from ..grid import Grid
from . import Raw, rasters

TILE_M = 100_000


def _rasterize(shapes: list, grid: Grid, **kw) -> np.ndarray:
    """Burn (shape, value) pairs. Pixel coordinates are counted from fixed 100 km corners, so an edge
    that grazes a pixel centre rounds the same way whatever box is cut."""
    out = np.zeros(grid.shape, "uint8")
    if not shapes:
        return out
    n = TILE_M / grid.res
    if abs(n - round(n)) > 1e-6:
        return rasterize(shapes, grid.shape, transform=grid.transform, dtype="uint8", **kw)
    n, ny, nx = round(n), *grid.shape
    left, top = round(grid.xmin / grid.res), round(-grid.ymax / grid.res)  # pixel index of the corner
    tree = shapely.STRtree([s for s, _ in shapes])
    for tr in range(top // n, (top + ny - 1) // n + 1):
        for tc in range(left // n, (left + nx - 1) // n + 1):
            r0, r1 = max(tr * n, top), min((tr + 1) * n, top + ny)
            c0, c1 = max(tc * n, left), min((tc + 1) * n, left + nx)
            x0, y0 = tc * n * grid.res, -tr * n * grid.res
            hit = np.sort(tree.query(box(c0 * grid.res, -r1 * grid.res, c1 * grid.res, -r0 * grid.res)))
            if not len(hit):
                continue
            a = rasterize(_rings([shapes[i] for i in hit]), (r1 - tr * n, c1 - tc * n),
                          transform=Affine(grid.res, 0, x0, 0, -grid.res, y0), dtype="uint8", **kw)
            out[r0 - top:r1 - top, c0 - left:c1 - left] = a[r0 - tr * n:, c0 - tc * n:]
    return out


def _rings(shapes: list) -> list:
    """The same shapes as GeoJSON-like dicts, made in bulk: rasterio converts shapely shapes point by point."""
    geoms = shapely.force_2d(np.array([s for s, _ in shapes], object))
    part, of = shapely.get_parts(geoms, return_index=True)
    kind = set(shapely.get_type_id(part).tolist())
    if kind not in ({1}, {3}) or shapely.is_empty(part).any():
        return shapes
    _, xy, at = shapely.to_ragged_array(part)
    xy, at = xy.tolist(), [a.tolist() for a in at]
    vals = [shapes[i][1] for i in of]
    if kind == {1}:
        return [({"type": "LineString", "coordinates": xy[a:b]}, v) for a, b, v in zip(at[0], at[0][1:], vals, strict=False)]
    ring, poly = at
    return [({"type": "Polygon", "coordinates": [xy[ring[k]:ring[k + 1]] for k in range(a, b)]}, v)
            for a, b, v in zip(poly, poly[1:], vals, strict=False)]


def _burn(gdf: gpd.GeoDataFrame, grid: Grid, values=None) -> np.ndarray:
    if gdf.empty:
        return np.zeros(grid.shape, "uint8")
    g = gdf.geometry if gdf.crs == grid.crs else gdf.geometry.to_crs(grid.crs)
    vals = np.ones(len(g), int) if values is None else values
    shapes = [(s, int(v)) for s, v in zip(g, vals, strict=True) if s is not None and not s.is_empty]
    return _rasterize(shapes, grid)


VMD = "os_vmd/vmdvec_gb_esri_shape.zip"
RIVERS = "os_open_rivers/oprvrs_gpkg_gb.zip"
RIVERS_URL = "https://api.os.uk/downloads/v1/products/OpenRivers/downloads?area=GB&format=GeoPackage&redirect"
# Names of dug channels. An unnamed link this straight counts as dug too.
DUG = (r"\b(?:Drain|Dyke|Dike|Lode|Leam|Cut|Canal|Sewer|Navigation|Rhyne|Goit|Catchwater|Leat|Aqueduct|Bedford|"
       r"Hundred Foot|Relief Channel|Feeder)\b|^New ")
STRAIGHT = 1.02
LINK_SHARE = 0.2
CUT_SHARE = 0.1  # prior: a river that loses more than this of its channels upstream is reported


def _vmd(raw: Raw, grid: Grid, layer: str) -> gpd.GeoDataFrame:
    return _vmd_of(raw.get("os_vmd", VMD), grid, layer)


def _vmd_of(p: Path, grid: Grid, layer: str) -> gpd.GeoDataFrame:
    from .terrain import _os_letters

    with zipfile.ZipFile(p) as z:
        names = z.namelist()
    squares = {_os_letters(e, n) for e in np.arange(grid.xmin // 1e5 * 1e5, grid.xmax, 1e5)
               for n in np.arange(grid.ymin // 1e5 * 1e5, grid.ymax, 1e5)}
    parts = [gpd.read_file(f"zip://{p.resolve()}!{n}", bbox=grid.bounds, columns=[])
             for n in names if n.endswith(f"_{layer}.shp") and n.rsplit("/", 1)[-1][:2] in squares]
    parts = [g for g in parts if len(g)]
    if not parts:
        return gpd.GeoDataFrame(geometry=[], crs=grid.crs)
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True))


def _sinuosity(lines: np.ndarray) -> np.ndarray:
    a, b = shapely.get_point(lines, 0), shapely.get_point(lines, -1)
    return shapely.length(lines) / np.maximum(shapely.distance(a, b), 1.0)


def os_vmd(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """{'inland': mask, 'tidal': mask} on the grid (pixel centres inside mapped polygons)."""
    return {"inland": _burn(_vmd(raw, grid, "SurfaceWater_Area"), grid) > 0,
            "tidal": _burn(_vmd(raw, grid, "TidalWater"), grid) > 0}


NAMES = "os_open_names/opname_csv_gb.zip"
NAMES_URL = "https://api.os.uk/downloads/v1/products/OpenNames/downloads?area=GB&format=CSV&redirect"
DUG_POOL = r"\b(?:Reservoirs?|Resr|Pits?|Dam|Dock|Quarry|Lagoons?|Marina|Basin|Fishponds?|Mill ?pond)\b"
NATURAL_POOL = r"(?:\b(?:Tarns?|Loch|Lochan|Llyn|Lough|Water|Meres?)\b|mere\b)"
NAME_REACH_M = 100.0  # prior: a name point this close to a pool names it


def _water_names(raw: Raw, bounds) -> gpd.GeoDataFrame:
    """Named inland water in a box, from the 20 km files it touches."""
    p = raw.fetch_url("os_open_names", NAMES, NAMES_URL)
    x0, y0, x1, y1 = bounds
    want = {os_tile(x, y) for x in np.arange(x0 // 20000 * 20000, x1, 20000)
            for y in np.arange(y0 // 20000 * 20000, y1, 20000)}
    parts = []
    with zipfile.ZipFile(p) as z:
        for n in z.namelist():
            if n.endswith(".csv") and n.rsplit("/", 1)[-1][:-4].upper() in want:
                with z.open(n) as f:
                    t = pd.read_csv(f, header=None, usecols=[2, 7, 8, 9], names=["name", "type", "x", "y"], dtype={2: str})
                parts.append(t[t["type"] == "Inland Water"])
    t = pd.concat(parts) if parts else pd.DataFrame(columns=["name", "type", "x", "y"])
    return gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t["x"], t["y"]), crs="EPSG:27700")


def os_tile(x: float, y: float) -> str:
    """The 20 km square of the National Grid a point lies in, as Ordnance Survey names its files: TQ28."""
    from .terrain import _os_letters

    return f"{_os_letters(x, y)}{int(x % 1e5 // 20000 * 2)}{int(y % 1e5 // 20000 * 2)}"


def dug(name: pd.Series, form: pd.Series, line: np.ndarray) -> np.ndarray:
    """Which links of OS Open Rivers people dug: by `name`, empty where it has none, by `form`, or, if unnamed, by how straight the `line` runs."""
    # The River Leam is a tributary of the Avon. Other leams include Fen drains.
    named = name.str.contains(DUG, case=False) & ~name.str.fullmatch("River Leam", case=False)
    straight = (name == "") & (form == "inlandRiver") & (_sinuosity(line) < STRAIGHT)
    return (named | (form == "canal") | straight).to_numpy(bool)


@lru_cache(maxsize=1)
def _all_links(path: str) -> tuple[shapely.STRtree, np.ndarray]:
    links = gpd.read_file(f"/vsizip/{path}/Data/oprvrs_gb.gpkg", layer="watercourse_link", columns=["watercourse_name", "form"])
    line = shapely.line_merge(shapely.force_2d(links.geometry.values))
    name = links["watercourse_name"].fillna("").astype(str)
    return shapely.STRtree(line), dug(name, links["form"], line)


def _links(raw: Raw, bounds) -> tuple[np.ndarray, np.ndarray]:
    """OS Open Rivers links in a box, and which were dug (by name, form or straightness). The country is
    read once: that costs no more than one box, since the zip has to be unpacked to the end."""
    tree, dug = _all_links(str(raw.fetch_url("os_open_rivers", RIVERS, RIVERS_URL).resolve()))
    hit = np.sort(tree.query(box(*bounds)))
    return tree.geometries[hit], dug[hit]


# How mapped rivers are levelled for routing (`river_levels`). None changes a height in the output.
RISE_M_KM = 0.002  # a tenth of a millimetre a pixel of 50 m: a river that runs 100 km by ship canal still lies far under LIFT_M
LIFT_M = 30.0  # what other land is raised by, as deep as mapped rivers were cut before
AGAINST_M = 2.0  # to run against an arrow counts as a thousand kilometres
CANAL_WEIGHT = 10.0  # a river leaves by a canal only if its own way is ten times longer
SEA_WIDE_M = 500.0  # low ground is sea in blocks this wide,
SEA_KM2 = 25.0  # joined over this much
GAP_M = 500.0  # a river that ends inland goes on over a gap this wide to one that reaches the sea
SEA_REACH_M = 3000.0  # a river that ends this near the sea reaches it,
FIRTH_REACH_M = 15000.0  # or this near if the map calls it tidal and 50 m pixels show no low water all the way


@lru_cache(maxsize=1)
def _network(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Of every link, in the order of `_all_links`: the node it leaves, the node it reaches, its length (km) and its name."""
    t = gpd.read_file(f"/vsizip/{path}/Data/oprvrs_gb.gpkg", layer="watercourse_link", ignore_geometry=True,
                      columns=["start_node", "end_node", "flow_direction", "length", "watercourse_name"])
    back = (t["flow_direction"] == "in opposite direction").to_numpy()
    ends = pd.factorize(pd.concat([t["start_node"], t["end_node"]]))[0].reshape(2, -1)
    a, b = np.where(back, ends[::-1], ends)
    return a, b, t["length"].to_numpy(float) / 1000, t["watercourse_name"].fillna("").to_numpy(str)


def _drained_length(a: np.ndarray, b: np.ndarray, own: np.ndarray) -> np.ndarray:
    """`own` summed over each link and all that flows into it. Where a river parts, its branches share."""
    n = int(max(a.max(), b.max())) + 1
    parts, due, at = np.bincount(a, minlength=n), np.bincount(b, minlength=n), np.zeros((n, own.shape[1]))
    order, out = np.argsort(a, kind="stable"), own.copy()
    first = np.r_[0, np.cumsum(parts)]
    ready = list(np.flatnonzero(due == 0))
    while ready:
        k = ready.pop()
        for i in order[first[k]:first[k + 1]]:
            out[i] += at[k] / parts[k]
            at[b[i]] += out[i]
            due[b[i]] -= 1
            if due[b[i]] == 0:
                ready.append(b[i])
    return out


def cut_off(raw: Raw, grid: Grid, seen) -> tuple[np.ndarray, str]:
    """For the largest river in each cell, the share of its channels upstream that lies outside the box `seen`
    (nan where no river runs), and the name of the largest river that loses more than CUT_SHARE."""
    path = str(raw.fetch_url("os_open_rivers", RIVERS, RIVERS_URL).resolve())
    tree, _ = _all_links(path)
    a, b, km, name = _network(path)
    inside = np.zeros(len(km), bool)
    inside[tree.query(box(*seen), predicate="contains")] = True
    total, lost = _drained_length(a, b, np.stack([km, np.where(inside, 0.0, km)], -1)).T
    share, here = lost / np.maximum(total, 1e-9), tree.query(box(*grid.bounds), predicate="intersects")
    ny, nx = grid.shape
    x, y = grid.xmin + np.arange(nx) * grid.res, grid.ymax - np.arange(1, ny + 1) * grid.res
    xx, yy = (v.ravel() for v in np.meshgrid(x, y))
    i, cell = shapely.STRtree(shapely.box(xx, yy, xx + grid.res, yy + grid.res)).query(tree.geometries[here], predicate="intersects")
    order = np.argsort(total[here[i]], kind="stable")  # the largest is written last
    out = np.full(ny * nx, np.nan)
    out[cell[order]] = share[here[i]][order]
    bad = here[share[here] > CUT_SHARE]
    return out.reshape(ny, nx), str(name[bad[total[bad].argmax()]] or "unnamed") if len(bad) else ""


# The order settles ties, and differs from gates.STEPS for that.
STEPS = np.array([(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)])


@numba.njit
def _tide(low, sea):
    """For each low pixel that joins the sea through others, which of STEPS leads nearer to it; -1 elsewhere."""
    ny, nx = low.shape
    to, n = np.full((ny, nx), -1, np.int8), 0
    for r in range(ny):
        for c in range(nx):
            n += low[r, c] and not sea[r, c]
    queue, n = np.empty(n, np.int64), 0
    for r in range(ny):
        for c in range(nx):
            if low[r, c] and not sea[r, c]:
                for k in range(4):
                    y, x = r + STEPS[k, 0], c + STEPS[k, 1]
                    if 0 <= y < ny and 0 <= x < nx and sea[y, x]:
                        to[r, c] = k
                        queue[n] = r * nx + c
                        n += 1
                        break
    i = 0
    while i < n:
        r, c = queue[i] // nx, queue[i] % nx
        i += 1
        for k in range(8):
            y, x = r - STEPS[k, 0], c - STEPS[k, 1]
            if 0 <= y < ny and 0 <= x < nx and low[y, x] and not sea[y, x] and to[y, x] < 0:
                to[y, x] = k
                queue[n] = y * nx + x
                n += 1
    return to


def tideways(low: np.ndarray, sea: np.ndarray, tips: np.ndarray) -> list[np.ndarray]:
    """The way through low water from each tip, a pixel's flat index, to the open sea; empty where there is none."""
    to, nx, ways = _tide(low, sea), low.shape[1], []
    for k in tips.tolist():
        way, (r, c) = [k], divmod(k, nx)
        while to[r, c] >= 0:
            r, c = (int(v) for v in STEPS[to[r, c]] + (r, c))
            way.append(r * nx + c)
        ways.append(np.array(way if len(way) > 1 else [], np.int64))
    return ways


def climb(a: np.ndarray, b: np.ndarray, rise: np.ndarray, start: dict[int, float]) -> np.ndarray:
    """The level of each node: that of the end it leads to by the least rise, plus the rise. Links run from `a` to `b`, and against that
    for AGAINST_M more; `start` gives the level of each end. inf where a node is joined to no end."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n = int(max(a.max(), b.max())) + 1
    low = min(start.values(), default=0.0) - 1.0  # a weight of nought would be no link
    to = np.concatenate([b, a, np.full(len(start), n)])
    frm = np.concatenate([a, b, np.fromiter(start, int, len(start))])
    w = np.concatenate([rise, rise + AGAINST_M, np.fromiter(start.values(), float, len(start)) - low])
    least = np.lexsort((w, frm, to))  # of links that join the same two nodes, the least
    least = least[np.r_[True, (np.diff(to[least]) != 0) | (np.diff(frm[least]) != 0)]]
    return dijkstra(coo_matrix((w[least], (to[least], frm[least])), shape=(n + 1, n + 1)).tocsr(), indices=n)[:n] + low


D8 = np.array([[32, 64, 128], [16, 255, 1], [8, 4, 2]], "uint8")  # the code of a step (down, right), each -1 to 1


class Ways(NamedTuple):
    """How mapped rivers run over a grid."""

    level: np.ndarray  # to route by, m: 0 on the open sea, nan off the rivers
    to: np.ndarray  # D8 code of the next pixel of the same river, 255 where there is none


def _steps(line, forward, spacing: float):
    """Points along each line, in the way it flows, `spacing` m apart or less: which line each is of, and x and y."""
    n = np.maximum(np.ceil(shapely.length(line) / spacing).astype(int), 1)
    i = np.repeat(np.arange(len(line)), n + 1)
    k = (np.arange(len(i)) - np.repeat(np.cumsum(n + 1) - n - 1, n + 1)) / n[i]
    return i, k, shapely.get_coordinates(shapely.line_interpolate_point(line[i], np.where(forward[i], k, 1 - k), normalized=True))


def straight(i: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Which pixels of lines `i` to keep so that a slanting line steps from corner to corner: a pixel entered along a row and left along a column, or the
    other way, is left out, and of such pixels in a row every second one."""
    dr, dc = np.diff(r), np.diff(c)
    turn = np.zeros(len(r), bool)
    straight_on = (np.diff(i) == 0) & (np.abs(dr) + np.abs(dc) == 1)  # a step to a pixel that shares a side, on the same line
    square = dr[:-1] * dr[1:] + dc[:-1] * dc[1:] == 0
    turn[1:-1] = straight_on[1:] & straight_on[:-1] & square
    k = np.arange(len(r))
    before = np.maximum.accumulate(np.where(turn, -1, k))  # the last pixel that is no turn
    return ~turn | ((k - before) % 2 == 0)


def larger(a: np.ndarray, b: np.ndarray, km: np.ndarray, cost: np.ndarray, back_cost: np.ndarray, level: np.ndarray, onward: dict[int, int]):
    """Whether each link flows from `a` to `b`, and the length of river it carries, its own with it. All that meets at a node leaves by the least way down;
    `onward` leads from an end to the link it goes on to, over a gap. A river grows all the way down, so no two can lead into each other."""
    ahead = level[b] < level[a]
    u, v, w = np.where(ahead, a, b), np.where(ahead, b, a), np.where(ahead, cost, back_cost)
    order = np.lexsort((level[v] + w, u))
    first = np.r_[True, np.diff(u[order]) != 0]
    leaves = np.zeros(len(a), bool)
    leaves[order[first]] = True
    carried, size, more = np.zeros(level.size), np.zeros(len(a)), np.zeros(len(a))
    top = np.where(np.isfinite(level), level, -1.0)
    out = np.split(order, np.flatnonzero(first)[1:])
    of = {int(u[k[0]]): k for k in out}
    for node in np.argsort(-top, kind="stable").tolist():
        for k in of.get(node, ()):
            size[k] = km[k] + more[k] + (carried[node] if leaves[k] else 0.0)
            carried[v[k]] += size[k]
        if node in onward:
            more[onward[node]] += carried[node]
    return ahead, size, carried


def river_ways(raw: Raw, grid: Grid, z: np.ndarray) -> Ways:
    """Mapped rivers to route by. Levels rise from the sea along the map's arrows, by RISE_M_KM; `z` is the terrain. An arrow is crossed only where water has no
    other way out: some point wrong. A tidal river that the map ends in a firth or estuary starts as high as its way through low water to the open sea is long.
    Another river that ends inland starts at the ground there, lifted as the rest of the land is (`habitat.carve`). Each river pixel leads to the next of its
    own river; where two share a pixel it is the larger one's, so a ditch beside a river or an aqueduct over it takes nothing from it."""
    from scipy.ndimage import binary_dilation, label
    from scipy.spatial import cKDTree

    path = str(raw.fetch_url("os_open_rivers", RIVERS, RIVERS_URL).resolve())
    tree, _ = _all_links(path)
    a, b, km, _ = _network(path)
    form = gpd.read_file(f"/vsizip/{path}/Data/oprvrs_gb.gpkg", layer="watercourse_link", ignore_geometry=True, columns=["form", "flow_direction"])
    back = (form["flow_direction"] == "in opposite direction").to_numpy()
    line = tree.geometries
    first, last = (shapely.get_coordinates(shapely.get_point(line, k)) for k in (0, -1))
    last = np.where(back[:, None], first, last)
    rise = RISE_M_KM * np.maximum(km, 1e-3) * np.where(form["form"] == "canal", CANAL_WEIGHT, 1.0)

    ny, nx = grid.shape
    at = lambda p: (np.floor((grid.ymax - p[:, 1]) / grid.res).astype(int), np.floor((p[:, 0] - grid.xmin) / grid.res).astype(int))  # noqa: E731
    f = round(SEA_WIDE_M / grid.res)  # sea is wide low water: a tidal river is not
    pad = np.pad(~np.isfinite(z) | (z <= 0), ((0, -ny % f), (0, -nx % f)), constant_values=True)
    low = pad.reshape(pad.shape[0] // f, f, -1, f).all((1, 3))
    part, count = label(low)
    size = np.bincount(part.ravel(), minlength=count + 1) * SEA_WIDE_M**2 / 1e6
    size[0] = 0
    sea = (size >= SEA_KM2)[part]
    shore = np.argwhere(sea & binary_dilation(~sea)) * f + f // 2
    ends = np.flatnonzero(~np.isin(b, a))
    r, c = at(last[ends])
    inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
    down = RISE_M_KM * grid.res / 1000
    tidal = ends[inside & (form["form"].to_numpy()[ends] == "tidalRiver")]
    tr, tc = at(last[tidal])
    tide = tideways(pad[:ny, :nx], sea.repeat(f, 0).repeat(f, 1)[:ny, :nx], tr * nx + tc)
    tide = {int(e): w for e, w in zip(tidal, tide, strict=True) if len(w)}
    start, joins, salt = {}, {}, set(tidal.tolist())
    near = np.full(len(ends), np.inf)
    if len(shore):
        near, k = cKDTree(shore).query(np.stack([r, c], 1))
    for j, e in enumerate(ends.tolist()):
        if not inside[j]:
            start[int(b[e])] = 0.0
        elif e in tide:
            start[int(b[e])] = down * len(tide[e])
        elif near[j] * grid.res <= (FIRTH_REACH_M if e in salt else SEA_REACH_M):
            start[int(b[e])] = down * near[j]
            y, x = shore[k[j]]
            joins[e] = shapely.linestrings([last[e], (grid.xmin + (x + 0.5) * grid.res, grid.ymax - (y + 0.5) * grid.res)])
        else:
            ground = z[r[j], c[j]]
            start[int(b[e])] = LIFT_M + (float(ground) if np.isfinite(ground) else 0.0)
    level, onward = climb(a, b, rise, start), {}
    # A drain that stops at a pump, or a gap in the map: on to the nearest river that does reach the sea. One river may be cut several times.
    while True:
        wet, dry = np.flatnonzero(level[b] < LIFT_M / 2), ends[inside & (level[b[ends]] >= LIFT_M / 2)]
        if not len(wet) or not len(dry):
            break
        tip = shapely.points(last[dry])
        (j, k), far = shapely.STRtree(line[wet]).query_nearest(tip, max_distance=GAP_M, return_distance=True, all_matches=False)
        if not len(j):
            break
        e, to = dry[j], wet[k]
        reached = np.maximum(level[a[to]], level[b[to]]) + RISE_M_KM * np.maximum(far, 1) / 1000
        start |= dict(zip(b[e].tolist(), reached.tolist(), strict=True))
        joins |= dict(zip(e.tolist(), shapely.shortest_line(tip[j], line[to]), strict=True))
        onward |= dict(zip(b[e].tolist(), to.tolist(), strict=True))
        level = climb(a, b, rise, start)
    natural = np.where(form["form"] == "canal", 1e-3, np.maximum(km, 1e-3))  # so a canal keeps a pixel from no river but by the rivers it carries
    ahead, size, carried = larger(a, b, natural, rise, rise + AGAINST_M, level, onward)

    out, most, to = np.full(ny * nx, np.inf, "float32"), np.zeros(ny * nx, "float32"), np.full(ny * nx, 255, "uint8")

    def paint(i, r, c, v, s):
        """Pixels r, c in the order they flow, each of line i, at level v, the line carrying s."""
        ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx) & np.isfinite(v)
        if not ok.any():
            return
        np.minimum.at(out, r[ok] * nx + c[ok], v[ok].astype("float32"))
        new = np.r_[True, (np.diff(i) != 0) | (np.diff(r) != 0) | (np.diff(c) != 0)] & ok
        i, r, c, s = i[new], r[new], c[new], s[new].astype("float32")
        i, r, c, s = (q[straight(i, r, c)] for q in (i, r, c, s))
        on = np.r_[(np.diff(i) == 0) & (np.abs(np.diff(r)) <= 1) & (np.abs(np.diff(c)) <= 1), False]
        code = D8[(np.r_[np.diff(r), 0][on] + 1), (np.r_[np.diff(c), 0][on] + 1)]
        cell, s = (r * nx + c)[on], s[on]
        np.maximum.at(most, cell, s)
        won = s >= most[cell]
        to[cell[won]] = code[won]

    here = np.sort(tree.query(box(*grid.bounds)))
    for part in np.array_split(here, max(len(here) // 20_000, 1)):
        i, k, p = _steps(line[part], ahead[part] ^ back[part], grid.res / 10)
        n = part[i]
        u, v = np.where(ahead[n], a[n], b[n]), np.where(ahead[n], b[n], a[n])
        over = np.where(ahead[n], 0.0, AGAINST_M)
        from_below, from_above = level[v] + (rise[n] + over) * (1 - k), level[u] + (rise[n] + AGAINST_M - over) * k
        paint(n, *at(p), np.minimum(from_below, from_above), size[n])
    for e, way in tide.items():
        paint(np.zeros(len(way), int), *np.divmod(way, nx), down * np.arange(len(way), 0, -1), np.full(len(way), carried[b[e]] + 1))
    for e, g in joins.items():
        i, k, p = _steps(np.array([g]), np.array([True]), grid.res / 10)
        paint(i, *at(p), np.full(len(k), max(level[b[e]], down)), np.full(len(k), carried[b[e]] + 1))
    out, to = out.reshape(ny, nx), to.reshape(ny, nx)
    wide = binary_dilation(sea).repeat(f, 0).repeat(f, 1)[:ny, :nx] & ~(z > 0)  # and the low ground next to it
    out[wide], to[wide] = 0, 255
    return Ways(np.where(np.isfinite(out), out, np.nan).astype("float32"), to)


def river_courses(raw: Raw, grid: Grid) -> np.ndarray:
    """Pixels on any OS Open Rivers link, dug or not: where rivers run today."""
    line, _ = _links(raw, grid.bounds)
    if not len(line):
        return np.zeros(grid.shape, bool)
    return _rasterize([(g, 1) for g in line], grid, all_touched=True) > 0


def os_vmd_natural(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """Mapped water without what people dug. A water area stays if a natural OS Open Rivers link runs
    along at least LINK_SHARE of its length, or it is a compact pool with a natural name or among hills (a
    tarn, not a gravel pit). Reservoirs go, by HydroLAKES or by name: HydroLAKES types only listed large
    dams as reservoirs, so its "lake" is no evidence. 'dug' marks channels the terrain still shows but this map leaves out. 'removed_*'
    masks say which rule took what."""
    water = _vmd(raw, grid, "SurfaceWater_Area")
    x0, y0, x1, y1 = water.total_bounds if len(water) else grid.bounds
    reach = (min(x0, grid.xmin), min(y0, grid.ymin), max(x1, grid.xmax), max(y1, grid.ymax))
    line, dug = _links(raw, reach)
    poly = water.geometry.values
    share = np.zeros(len(poly))
    if len(poly) and (~dug).any():
        i, j = shapely.STRtree(line[~dug]).query(poly, predicate="intersects")
        run = shapely.length(shapely.intersection(poly[i], line[~dug][j]))
        share = np.bincount(i, run, len(poly)) / np.maximum(shapely.length(poly) / 2, 1)
    natural = share >= LINK_SHARE
    lakes = _hydrolakes(raw, grid)
    kind = np.zeros(len(poly), int)  # 1 lake, 2 reservoir, 3 natural lake with a dam
    if len(lakes) and len(poly):
        g = lakes.geometry.values
        i, j = shapely.STRtree(g).query(shapely.point_on_surface(poly), predicate="intersects")
        kind[i] = lakes["Lake_type"].to_numpy(int)[j]
    run = np.maximum(shapely.length(poly) / 2, 1)
    width = shapely.area(poly) / run
    thin = (width < POOL_WIDTH_M) | (run > CHANNEL_ASPECT * width)
    said_dug, said_natural = np.zeros(len(poly), bool), np.zeros(len(poly), bool)
    names = _water_names(raw, (reach[0] - NAME_REACH_M, reach[1] - NAME_REACH_M, reach[2] + NAME_REACH_M, reach[3] + NAME_REACH_M))
    if len(names) and len(poly):
        i, j = shapely.STRtree(poly).query_nearest(names.geometry.values, max_distance=NAME_REACH_M, all_matches=False)
        said = names["name"].iloc[i].astype(str)
        said_dug[j[said.str.contains(DUG_POOL, case=False).to_numpy(bool)]] = True
        said_natural[j[said.str.contains(NATURAL_POOL).to_numpy(bool)]] = True
    reservoir = (kind == 2) | (said_dug & ~thin)
    tarn = ~thin & (said_natural | (_relief(raw, reach, grid.crs, poly) >= TARN_RELIEF_M))
    keep = (natural | (kind == 3) | tarn) & ~reservoir
    small = _vmd(raw, grid, "SurfaceWater_Line").geometry
    straight = small[_sinuosity(small.values) < STRAIGHT] if len(small) else small
    ditches = gpd.GeoSeries([*poly[~keep & thin], *straight], crs=grid.crs).buffer(DITCH_REACH_M)
    # Context rivers follow 50 m pixels, so a dug link is matched within that; a natural one nearby wins.
    course = [_burn(gpd.GeoDataFrame(geometry=gpd.GeoSeries(line[m], crs=grid.crs).buffer(LINK_REACH_M)), grid) > 0
              for m in (dug, ~dug)]
    out = {"inland": _burn(water[keep], grid) > 0, "tidal": _burn(_vmd(raw, grid, "TidalWater"), grid) > 0,
           "dug": (_burn(gpd.GeoDataFrame(geometry=ditches), grid) > 0) | (course[0] & ~course[1])}
    for rule, gone in (("reservoir", reservoir), ("drain", ~keep & ~reservoir & thin), ("pool", ~keep & ~reservoir & ~thin)):
        out[f"removed_{rule}"] = _burn(water[gone], grid) > 0
    return out


DITCH_REACH_M = 20.0
LINK_REACH_M = 75.0
POOL_WIDTH_M = 15.0  # prior: mean width that tells a pool from a channel
CHANNEL_ASPECT = 20.0  # prior: length over width above which water is a channel at any width
TARN_RELIEF_M = 100.0  # prior: height range within 500 m


def _relief(raw: Raw, bounds, crs: str, poly: np.ndarray) -> np.ndarray:
    """Height range within 500 m of each polygon's middle, from OS Terrain 50."""
    from .terrain import os_terrain50

    if not len(poly):
        return np.zeros(0)
    x0, y0 = (np.floor(v / 100) * 100 - 600 for v in bounds[:2])
    x1, y1 = (np.ceil(v / 100) * 100 + 600 for v in bounds[2:])
    g = Grid(crs, 100, x0, y0, x1, y1)
    z = np.nan_to_num(os_terrain50(raw, g))
    rng = ndimage.maximum_filter(z, 11) - ndimage.minimum_filter(z, 11)
    mid = shapely.point_on_surface(poly)
    return rng[((y1 - shapely.get_y(mid)) // 100).astype(int), ((shapely.get_x(mid) - x0) // 100).astype(int)]


HYDROLAKES = "hydrolakes/HydroLAKES_polys_v10_shp.zip"


@lru_cache(maxsize=2)
def _lakes(path: str, lonlat: tuple, crs: str) -> gpd.GeoDataFrame:
    return gpd.read_file(f"zip://{path}!HydroLAKES_polys_v10_shp/HydroLAKES_polys_v10.shp",
                         bbox=lonlat, columns=["Lake_type"]).to_crs(crs)


def _hydrolakes(raw: Raw, grid: Grid) -> gpd.GeoDataFrame:
    """Lakes of the whole cut if the grid is a block of it: each read scans the world."""
    p, r = raw.get("hydrolakes", HYDROLAKES), raw.reach
    pad = 2000 if grid.crs == "EPSG:27700" else 0
    whole = r is not None and r.crs == grid.crs and (
        r.xmin - pad <= grid.xmin and r.ymin - pad <= grid.ymin and r.xmax + pad >= grid.xmax and r.ymax + pad >= grid.ymax)
    return _lakes(str(p.resolve()), tuple((r if whole else grid).lonlat_bounds(0.05)), grid.crs)


def hydrolakes(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    return {"inland": _burn(_hydrolakes(raw, grid), grid) > 0}


def hydrolakes_natural(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """HydroLAKES without its reservoirs (Lake_type 2)."""
    g = _hydrolakes(raw, grid)
    dam = g["Lake_type"] == 2
    return {"inland": _burn(g[~dam], grid) > 0, "removed_reservoir": _burn(g[dam], grid) > 0}


DAMMED = ("none", "surveyed_about_1904", "surveyed_about_1904_shore_guessed", "size_not_surveyed")
SAME_LAKE = 0.9  # a lake that held this share of today's reservoir keeps today's outline
LAKE_BOX_M = 22_000.0  # a reservoir is looked for whole this far round its lake
LAKE_NEAR_M = 2500.0


@lru_cache(maxsize=1)
def _dammed() -> dict[str, dict]:
    return yaml.safe_load(Path(__file__).with_name("lakes.yaml").read_text())["lakes"]


def heart(poly, km2: float):
    """The one piece of `poly` furthest from its shore that is `km2` large: what is left when the shore moves in as far as that takes."""
    def left(d):
        return max(shapely.get_parts(poly.buffer(-d)), key=lambda p: p.area, default=shapely.Polygon())

    lo, hi = 0.0, math.sqrt(poly.area)
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if left(mid).area > km2 * 1e6 else (lo, mid)
    return min((left(lo), left(hi)), key=lambda p: abs(p.area / 1e6 - km2))


@lru_cache(maxsize=64)
def _lake_before(vmd: Path, name: str):
    """A lake of lakes.yaml as large as it was before its dam, and its code in DAMMED. None if the map has no water there."""
    v = _dammed()[name]
    x, y = v["at"]
    r = LAKE_BOX_M
    water = np.asarray(_vmd_of(vmd, Grid("EPSG:27700", 1000.0, *(1000 * round(c / 1000) for c in (x - r, y - r, x + r, y + r))), "SurfaceWater_Area").geometry.values)
    if not len(water):
        return None
    tree = shapely.STRtree(water)
    near = tree.query(shapely.Point(x, y), predicate="dwithin", distance=LAKE_NEAR_M)
    if not len(near):
        return None
    mine, new = set(), {int(near[np.argmax(shapely.area(water[near]))])}
    while new:  # the map cuts a lake at the edge of its squares
        mine |= new
        new = set(tree.query(water[list(new)], predicate="intersects")[1].tolist()) - mine
    whole = shapely.union_all(water[sorted(mine)])
    for other, w in _dammed().items():  # two lakes under one reservoir: each has the half nearer to it
        px, py = w["at"]
        if other != name and whole.dwithin(shapely.Point(px, py), LAKE_NEAR_M) and math.hypot(px - x, py - y) < r:
            dx, dy = px - x, py - y
            mx, my, n = (x + px) / 2, (y + py) / 2, math.hypot(dx, dy)
            ux, uy, far = dx / n, dy / n, 4 * r
            a, b = (mx - uy * far, my + ux * far), (mx + uy * far, my - ux * far)
            whole = whole.intersection(shapely.Polygon([a, b, (b[0] - ux * far, b[1] - uy * far), (a[0] - ux * far, a[1] - uy * far)]))
    if v["km2"] is None:
        return whole, DAMMED.index("size_not_surveyed")
    if v["km2"] >= SAME_LAKE * whole.area / 1e6:
        return whole, DAMMED.index("surveyed_about_1904")
    return heart(whole, v["km2"]), DAMMED.index("surveyed_about_1904_shore_guessed")


def os_vmd_wild(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """`os_vmd_natural` with the natural lakes that a dam changed given back, as large as they were before it (lakes.yaml). 'dammed_lake' holds their code in DAMMED."""
    out = os_vmd_natural(raw, grid)
    code, vmd = np.zeros(grid.shape, "uint8"), raw.get("os_vmd", VMD)
    x0, y0, x1, y1 = grid.bounds
    for name, v in _dammed().items():
        x, y = v["at"]
        if x0 - LAKE_BOX_M <= x <= x1 + LAKE_BOX_M and y0 - LAKE_BOX_M <= y <= y1 + LAKE_BOX_M and (lake := _lake_before(vmd, name)):
            code = np.where(_rasterize([(lake[0], 1)], grid) > 0, lake[1], code)
    code = np.where(out["removed_reservoir"], code, 0)
    return out | {"inland": out["inland"] | (code > 0), "removed_reservoir": out["removed_reservoir"] & (code == 0), "dammed_lake": code}


WATER = {"os_vmd": {"present": os_vmd, "natural": os_vmd_natural, "wild": os_vmd_wild},
         "hydrolakes": {"present": hydrolakes, "natural": hydrolakes_natural, "wild": hydrolakes_natural}}
# Further sources a water mode reads.
WATER_NEEDS = {("os_vmd", "present"): ["os_open_rivers"], ("os_vmd", "natural"): ["os_open_rivers", "os_open_names", "hydrolakes", "os_terrain50"]}
WATER_NEEDS["os_vmd", "wild"] = [*WATER_NEEDS["os_vmd", "natural"], "lochs_1910"]

# ---- geology ------------------------------------------------------------------------------------

BEDROCK = ("unknown chalk limestone sandstone mudstone_shale siltstone_heterolithic conglomerate_breccia "
           "coal_bearing evaporite_bearing felsic_igneous mafic_igneous volcaniclastic "
           "metamorphic_psammite_quartzite metamorphic_pelite_schist gneiss_migmatite "
           "unconsolidated_tertiary").split()
SUPERFICIAL = ("none_mapped till glaciofluvial_sand_gravel glaciolacustrine alluvium river_terrace peat "
               "marine_estuarine blown_sand head_colluvium raised_beach_marine_terrace lacustrine other_diamicton").split()

# Ordered keyword rules from landsim: first match wins.
BEDROCK_RULES = [(k, c) for c, ks in (
    (7, "COAL"), (8, "HALITE|EVAPORITE|GYPSUM"), (1, "CHALK"), (2, "LIMESTONE|DOLOMITE|DOLOSTONE|MARL"),
    (11, "TUFF|VOLCANICLASTIC"), (10, "LAVA|ULTRAMAFIC|MAFIC|BASALT|GABBRO|DOLERITE"),
    (9, "FELSIC|GRANIT|RHYOLIT|INTERMEDIATE|IGNEOUS"), (14, "GNEISS|MIGMATIT"),
    (13, "SEMIPELITE|PELITE|SCHIST|SLATE|PHYLLITE"), (12, "PSAMMITE|QUARTZITE|METASEDIMENT"),
    (13, "METAMORPHIC"), (6, "CONGLOMERATE|BRECCIA|DIAMICTITE"), (5, "SEDIMENTARY ROCK CYCLES|INTERBEDDED"),
    (3, "SANDSTONE|ARENITE|WACKE"), (5, "SILTSTONE"), (4, "MUDSTONE|CLAYSTONE|SHALE|ARGILLACEOUS"),
    (15, "CLAY|SAND|GRAVEL|SILT"), (5, "PALAEOZOIC SEDIMENTARY|SEDIMENTARY"),
) for k in ks.split("|")]
SUPERFICIAL_RULES = [(k, c) for c, ks in (
    (6, "PEAT"), (8, "BLOWN SAND|AEOLIAN|WIND"), (10, "RAISED|MARINE BEACH"),
    (7, "TIDAL|ESTUARINE|MARINE|BEACH|STORM"), (3, "GLACIOLACUSTRINE"),
    (2, "GLACIOFLUVIAL|FLUVIOGLACIAL|SAND AND GRAVEL"), (1, "TILL|BOULDER CLAY|MORAINE"),
    (12, "DIAMICTON|GLACIAL"), (11, "LACUSTRINE|LAKE"), (5, "TERRACE"), (4, "ALLUVIUM|ALLUVIAL|FAN"),
    (9, "HEAD|COLLUVIUM|SOLIFLUCTION|LANDSLIP|TALUS|CLAY-WITH-FLINTS|CLAY WITH FLINTS"),
) for k in ks.split("|")]

# landsim's base-status lookups, 0 acid to 1 calcareous. Priors.
BEDROCK_BASE = np.array([.5, 1, .95, .3, .55, .45, .35, .4, .85, .15, .75, .5, .15, .3, .25, .4])
SUPERFICIAL_BASE = np.array([np.nan, .55, .4, .55, .6, .45, .1, .7, .6, .45, .6, .55, .5])


def classify(text: str, rules) -> int:
    t = (text or "").upper()
    return next((c for k, c in rules if k in t), 0)


def classify_bedrock(rcs: str, lex: str) -> int:
    """Dominant lithology: BGS descriptions list it first."""
    lex, rcs = (lex or "").upper(), (rcs or "").upper()
    if "CHALK" in lex:
        return 1
    if "COAL MEASURES" in lex:
        return 7
    first = re.split(r",| AND | WITH ", rcs)[0]
    return classify(first, BEDROCK_RULES) or classify(rcs, BEDROCK_RULES)


def base_status(bedrock: np.ndarray, superficial: np.ndarray) -> np.ndarray:
    b, s = BEDROCK_BASE[bedrock], SUPERFICIAL_BASE[superficial]
    return np.where(np.isfinite(s), 0.5 * b + 0.5 * s, b)


@lru_cache(maxsize=2)
def _bgs(path: str, crs: str, kind: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(path).to_crs(crs)
    text = {c: g[c].fillna("").astype(str) if c in g else pd.Series("", g.index) for c in ("rcs_d", "lex_d", "rock_d")}
    if kind == "bedrock":
        g["cls"] = [classify_bedrock(r, x) for r, x in zip(text["rcs_d"], text["lex_d"], strict=True)]
    else:
        g["cls"] = [classify(f"{x} {r}", SUPERFICIAL_RULES) for x, r in zip(text["lex_d"], text["rock_d"], strict=True)]
    return g[["cls", "geometry"]]


def bgs625k(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """Bedrock and superficial class, and base status, per pixel. NaN off the bedrock map."""
    layers, mapped = {}, None
    for kind in ("bedrock", "superficial"):
        g = _bgs(str(raw.get("bgs625k", f"bgs/{kind}625k.geojson")), grid.crs, kind)
        g = g[g.intersects(box(*grid.bounds))]
        if kind == "bedrock":
            mapped = _burn(g, grid) > 0
        layers[kind] = _burn(g[g["cls"] > 0], grid, g["cls"][g["cls"] > 0]).astype(int)
    base = base_status(layers["bedrock"], layers["superficial"])
    return {k: np.where(mapped, v, np.nan) for k, v in (
        ("bedrock_class", layers["bedrock"]), ("superficial_class", layers["superficial"]), ("base_status", base))}


SUBSTRATE = {"bgs625k": bgs625k}

TIGHT_COVER = (1, 3, 6, 7, 11, 12)  # till, clays, peat, silts


def bare_chalk(s: dict[str, np.ndarray]) -> np.ndarray:
    return (s["bedrock_class"] == 1) & ~np.isin(s["superficial_class"], TIGHT_COVER)


def transmissivity(s: dict[str, np.ndarray]) -> np.ndarray:
    """m2/day of the ground that drains a slope, from the cover where there is one, else the bedrock. Priors."""
    bed, sup = s["bedrock_class"], s["superficial_class"]
    t = np.select([np.isin(bed, (1, 2)), np.isin(bed, (3, 6, 15))], [100.0, 20.0], 5.0)
    t = np.where(np.isin(sup, (2, 5, 8, 10)), 20.0, t)
    return np.where(np.isin(sup, TIGHT_COVER), 5.0, np.where(sup == 4, 10.0, t))

# ---- depth to bedrock ---------------------------------------------------------------------------

# Rock and drift told apart by how they carry water, for `flows`. The codes of BEDROCK and SUPERFICIAL come first and mean what they mean there.
ROCK_UNITS = (*BEDROCK, "permo_triassic_sandstone", "mercia_mudstone", "millstone_grit", "old_red_scotland", "old_red_wales", "older_hard_rock", "torridonian", "moine", "dalradian", "tertiary_clay", "soft_clay")
DRIFT_UNITS = (*SUPERFICIAL, "brickearth", "clayey_till")
LAID_ROCK = ("sandstone", "conglomerate_breccia", "mudstone_shale", "siltstone_heterolithic")
# unit, pattern in the name BGS gives the rock, pattern in its youngest period, classes it may come from (none: any). First match wins.
UNIT_RULES = (
    ("millstone_grit", "^MILLSTONE GRIT", "", ()),
    ("permo_triassic_sandstone", "", "PERMIAN|TRIASSIC", ("sandstone", "conglomerate_breccia")),
    ("mercia_mudstone", "^(TRIASSIC|MERCIA)", "", ("mudstone_shale",)),
    ("old_red_scotland", "^(ARBUTHNOTT|STRATHMORE|STRATHEDEN|LANARK|RESTON|(LOWER|MIDDLE|UPPER) OLD RED)", "", LAID_ROCK),
    ("old_red_wales", "^(PRIDOLI|LOWER DEVONIAN|RED BAY)", "", LAID_ROCK),
    ("old_red_wales", "", "DEVONIAN", ("sandstone", "conglomerate_breccia")),
    ("torridonian", "^(TORRIDON|SLEAT|STOER)", "", ()),
    ("moine", "^(MOINE|MORAR|GLENFINNAN|LOCH EIL)", "", ()),
    ("dalradian", "^(GRAMPIAN|APPIN|ARGYLL|SOUTHERN HIGHLAND)", "", ("metamorphic_psammite_quartzite", "metamorphic_pelite_schist")),
    ("older_hard_rock", "", "CAMBRIAN|ORDOVICIAN|SILURIAN", LAID_ROCK),
    ("tertiary_clay", "^(THAMES|LOUGH NEAGH)", "", ()),
    ("soft_clay", "", "JURASSIC|CRETACEOUS", ("mudstone_shale",)),
)
# Transmissivity, m2 a day. Medians of pumped holes, which are sunk where water is hoped for, so they lean high; but clays by tests in the ground over their weathered metres.
ROCK_FLOW = {
    "unknown": 5.0, "chalk": 100.0, "limestone": 100.0, "sandstone": 20.0, "mudstone_shale": 5.0, "siltstone_heterolithic": 5.0, "conglomerate_breccia": 20.0,
    "coal_bearing": 5.0, "evaporite_bearing": 5.0, "felsic_igneous": 4.4, "mafic_igneous": 4.4, "volcaniclastic": 4.4, "metamorphic_psammite_quartzite": 5.0,
    "metamorphic_pelite_schist": 5.0, "gneiss_migmatite": 0.2, "unconsolidated_tertiary": 20.0, "permo_triassic_sandstone": 206.0, "mercia_mudstone": 0.1, "millstone_grit": 26.0,
    "old_red_scotland": 61.0, "old_red_wales": 14.3, "older_hard_rock": 18.7, "torridonian": 16.0, "moine": 0.2, "dalradian": 1.4, "tertiary_clay": 0.003,
    "soft_clay": 0.003,
}
ROCK_RANGE = {"mercia_mudstone": (0.01, 1.2), "tertiary_clay": (0.002, 0.03), "soft_clay": (0.002, 0.03)}  # low and high, where tests give them
# Conductivity of drift, m a day: low, middle and high. For clayey till they are fresh till, till not told apart, and weathered till.
DRIFT_FLOW = {
    "till": (0.006, 0.027, 0.10), "glaciofluvial_sand_gravel": (0.9, 3.4, 6.2), "raised_beach_marine_terrace": (0.9, 1.7, 3.0), "blown_sand": (4.4, 8.6, 9.5),
    "river_terrace": (0.9, 3.4, 6.2), "glaciolacustrine": (4e-4, 1.5e-3, 7e-3), "lacustrine": (4e-4, 1.5e-3, 7e-3), "marine_estuarine": (0.004, 0.04, 0.4), "alluvium": (0.1, 1.0, 10.0),
    "peat": (0.05, 0.5, 5.0), "head_colluvium": (0.05, 0.5, 5.0), "other_diamicton": (0.006, 0.027, 0.10), "brickearth": (0.01, 0.1, 1.0), "clayey_till": (5e-5, 2.5e-3, 8e-3),
}
# Downward, m a day, where it differs: banded lake clay, and marsh clay before it was drained.
DRIFT_DOWN = {"glaciolacustrine": (5e-6, 1.6e-5, 5e-5), "lacustrine": (5e-6, 1.6e-5, 5e-5), "marine_estuarine": (1.7e-5, 2.2e-5, 2.8e-5)}
WET_DRIFT_M = 10.0  # assumed, but for the thin ones
THIN_DRIFT_M = {"peat": 2.0, "head_colluvium": 2.0, "brickearth": 2.0}
LEVELS = ("low", "middle", "high")


def rock_unit(lex: str, period: str, cls: int) -> int:
    """The unit of ROCK_UNITS a rock belongs to, by its name, its youngest period and its class in BEDROCK; the class itself where no rule fits."""
    lex, period = lex.upper(), period.upper()
    return next((ROCK_UNITS.index(u) for u, name, age, of in UNIT_RULES if re.search(name, lex) and re.search(age, period) and (not of or BEDROCK[cls] in of)), cls)


def drift_unit(lex: str, cls: int) -> int:
    """The unit of DRIFT_UNITS: as `cls`, its class in SUPERFICIAL, but for river terraces and brickearth, which the classes take for glacial gravel and for none."""
    lex = lex.upper()
    return DRIFT_UNITS.index("river_terrace" if "RIVER TERRACE" in lex else "brickearth" if "BRICKEARTH" in lex else SUPERFICIAL[cls])


def part_till(drift: np.ndarray, first: np.ndarray) -> np.ndarray:
    """`drift`, codes of DRIFT_UNITS, with till called clayey where the first named topsoil texture is finer than sandy loam.

    A range ending in sandy loam can still start with clayey loam.
    Unknown (zero) and missing textures leave till undivided.
    """
    return np.where((drift == DRIFT_UNITS.index("till")) & (first > SOIL_TEXTURE.index("sandy_loam")), DRIFT_UNITS.index("clayey_till"), drift)


def bgs625k_units(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """Rock and drift unit per pixel, codes of ROCK_UNITS and DRIFT_UNITS. NaN off the bedrock map."""
    out = {}
    for kind, name in (("bedrock", "rock_unit"), ("superficial", "drift_unit")):
        path = str(raw.get("bgs625k", f"bgs/{kind}625k.geojson"))
        cls, g = _bgs(path, grid.crs, kind), gpd.read_file(path, ignore_geometry=True)
        text = {c: g[c].fillna("").astype(str) if c in g else pd.Series("", g.index) for c in ("lex_d", "min_period")}
        unit = ([rock_unit(x, p, c) for x, p, c in zip(text["lex_d"], text["min_period"], cls["cls"], strict=True)] if kind == "bedrock"
                else [drift_unit(x, c) for x, c in zip(text["lex_d"], cls["cls"], strict=True)])
        g = cls.assign(unit=unit)
        g = g[g.intersects(box(*grid.bounds))]
        if kind == "bedrock":
            mapped = _burn(g, grid) > 0
        out[name] = _burn(g[g["unit"] > 0], grid, g["unit"][g["unit"] > 0]).astype(int)
    return {k: np.where(mapped, v, np.nan) for k, v in out.items()}


def flows(rock: np.ndarray, drift: np.ndarray, level: str = "middle") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What rock and drift carry: transmissivity of the drift and of the rock below it, m2 a day, and how fast the drift lets water down, m a day, inf where there is none.
    `rock` and `drift` are codes of ROCK_UNITS and DRIFT_UNITS, or of BEDROCK and SUPERFICIAL; `level` is for the drift and the clays.
    Most rock values are medians of pumped holes, sunk where water is hoped for, so they lean high. `transmissivity` is the older rule, by cover else rock."""
    at = LEVELS.index(level)
    side = np.array([DRIFT_FLOW.get(n, (0.0,) * 3)[at] for n in DRIFT_UNITS])
    down = np.array([DRIFT_DOWN.get(n, DRIFT_FLOW.get(n, (np.inf,) * 3))[at] for n in DRIFT_UNITS])
    wet = np.array([THIN_DRIFT_M.get(n, WET_DRIFT_M) for n in DRIFT_UNITS])
    below = np.array([(ROCK_RANGE.get(n, (ROCK_FLOW[n],) * 2)[0], ROCK_FLOW[n], ROCK_RANGE.get(n, (ROCK_FLOW[n],) * 2)[1])[at] for n in ROCK_UNITS])
    return (side * wet)[drift], below[rock], down[drift]


SDTM = "bgs_sdtm/BGS_SDTM_GB_Open_V2_colour_lookup.zip"


def bgs_sdtm(raw: Raw, grid: Grid) -> np.ndarray:
    """Mean superficial thickness (m) of the hexagon holding each cell centre."""
    p = raw.get("bgs_sdtm", SDTM)
    g = gpd.read_file(f"zip://{p.resolve()}!BGS_SDTM_GB_Open_V2_4326.shp", bbox=grid.lonlat_bounds(0.05),
                      columns=["ODM_MEAN"]).to_crs(grid.crs)
    ny, nx = grid.shape
    xx, yy = np.meshgrid(grid.xmin + (np.arange(nx) + 0.5) * grid.res, grid.ymax - (np.arange(ny) + 0.5) * grid.res)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xx.ravel(), yy.ravel()), crs=grid.crs)
    hit = gpd.sjoin(pts, g, predicate="within", how="left")
    return hit[~hit.index.duplicated()]["ODM_MEAN"].to_numpy(float).reshape(grid.shape)


BDTICM = "https://files.isric.org/soilgrids/former/2017-03-10/data/BDTICM_M_250m_ll.tif"


def soilgrids2017_depth(raw: Raw, grid: Grid) -> np.ndarray:
    p = cropped(raw, "soilgrids2017_depth", "soilgrids/bdticm.tif", BDTICM, grid)
    return rasters.read(p, grid, "average" if grid.res >= 250 else "bilinear", scale=0.01)


DEPTH = {"bgs_sdtm": bgs_sdtm, "soilgrids2017_depth": soilgrids2017_depth}


# ---- soil ---------------------------------------------------------------------------------------

SPMM, SPMM_URL = "bgs_spmm/spmm_1km.zip", "https://www.bgs.ac.uk/?wpdmdl=72034"
HUTTON = "hutton/soils250k_v1_4.zip"
HUTTON_URL = "https://www.hutton.ac.uk/sites/default/files/files/soils/downloads/Hutton_Soils250K_v1_4.zip"
SOIL_TEXTURE = ("unknown", "sand", "sandy_loam", "loam", "silt_loam", "clay_loam", "clay")  # coarsest first
SPMM_NAMES = {"SAND": "sand", "SANDY LOAM": "sandy_loam", "SANDY": "sandy_loam", "LOAM": "loam", "SILTY LOAM": "silt_loam", "SILTY": "silt_loam", "SILT": "silt_loam",
              "CLAYEY LOAM": "clay_loam", "CLAY": "clay", "CLAYEY": "clay"}


def named_textures(text: str) -> list[int]:
    """The classes of SOIL_TEXTURE that a range such as 'CLAYEY LOAM TO SANDY LOAM' names, in its order. None for peat or varied ground."""
    text = str(text).upper()
    if "PEAT" in text or "VARIED" in text:
        return []
    parts = text.replace(" OR ", " TO ").replace(" AND ", " TO ").split(" TO ")
    names = (p.replace("CHALKY,", "").replace("CHALKY", "").split(",")[0].strip() for p in parts)
    return [SOIL_TEXTURE.index(SPMM_NAMES[n]) for n in names if n in SPMM_NAMES]


def _centres(g, grid: Grid, columns: list[str]) -> list[np.ndarray]:
    """Columns of the polygon holding each cell's centre."""
    ny, nx = grid.shape
    xx, yy = np.meshgrid(grid.xmin + (np.arange(nx) + 0.5) * grid.res, grid.ymax - (np.arange(ny) + 0.5) * grid.res)
    point, poly = shapely.STRtree(g.geometry.values).query(shapely.points(xx.ravel(), yy.ravel()), predicate="intersects")
    first = np.unique(point, return_index=True)[1]
    out = []
    for c in columns:
        v = np.full(ny * nx, np.nan)
        v[point[first]] = g[c].to_numpy(float)[poly[first]]
        out.append(v.reshape(ny, nx))
    return out


def bgs_spmm(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """The first and the coarsest topsoil texture named at each cell's centre, and whether clay is named at all."""
    p = raw.fetch_url("bgs_spmm", SPMM, SPMM_URL)
    g = gpd.read_file(f"/vsizip/{p.resolve()}/SoilParentMateriall_V1_portal1km.shp", bbox=grid.bounds, columns=["SOIL_TEX"])
    text = g["SOIL_TEX"].fillna("").astype(str)
    named = {t: named_textures(t) for t in text.unique()}
    g["first"], g["coarsest"] = text.map(lambda t: (named[t] or [0])[0]), text.map(lambda t: min(named[t] or [0]))
    g["clay"] = text.str.upper().str.contains("CLAY").astype(float)
    return dict(zip(("texture_first", "texture_coarsest", "clay_named"), _centres(g, grid, ["first", "coarsest", "clay"]), strict=True))


DEPTH_CLASS = ("unknown", "shallow", "intermediate_shallow", "intermediate", "deep_intermediate", "deep")


def depth_class(raw: Raw, grid: Grid) -> np.ndarray:
    """How deep the soil parent material map says the ground can be dug at each cell's centre, a row of DEPTH_CLASS."""
    p = raw.fetch_url("bgs_spmm", SPMM, SPMM_URL)
    g = gpd.read_file(f"/vsizip/{p.resolve()}/SoilParentMateriall_V1_portal1km.shp", bbox=grid.bounds, columns=["SOIL_DEPTH"])
    g["k"] = g["SOIL_DEPTH"].fillna("").str.strip().str.lower().str.replace("-", "_").map({k: i for i, k in enumerate(DEPTH_CLASS)}).fillna(0)
    return _centres(g, grid, ["k"])[0]


def hutton_soils250k(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """Share of the map unit at each cell's centre that is gley soil, in the 2013 classification. Scotland only."""
    p = raw.fetch_url("hutton_soils250k", HUTTON, HUTTON_URL)
    parts = range(1, 9)
    g = gpd.read_file(f"/vsizip/{p.resolve()}/Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp", bbox=grid.bounds,
                      columns=[f"{k}{i}" for i in parts for k in ("PCENT", "MSG13_")])
    g["gley"] = sum(g[f"PCENT{i}"].astype(float).fillna(0) * (g[f"MSG13_{i}"] == "Gleys") for i in parts) / 100
    return {"gleyed_share": _centres(g, grid, ["gley"])[0]}


SOIL = {"bgs_spmm": bgs_spmm, "hutton_soils250k": hutton_soils250k}


def cropped(raw: Raw, source: str, rel: str, url: str, grid: Grid, times: int = 1):
    """The local copy if it covers the whole cut (`raw.reach`), else a crop made for the cut and named by
    its box. A grid outside the cut stands for itself. `times`: as `rasters.crop_remote`."""
    r = raw.reach
    if r is not None and r.crs == grid.crs and box(*r.bounds).covers(box(*grid.bounds)):
        grid = r
    if (p := raw.find(rel)) and rasters.covers(p, grid):
        return raw.get(source, rel)
    stem, name = rel.rsplit("/", 1)
    key = "_".join(f"{v:.0f}" for v in grid.bounds)
    mine = f"{stem}/{grid.crs.replace(':', '')}_{key}/{name}"
    if raw.exists(mine):
        return raw.get(source, mine)
    return raw.add(source, mine, url, lambda tmp: rasters.crop_remote(url, grid, tmp, **({} if times == 1 else {"times": times})))


def __getattr__(name: str):
    if name == "_tile20":
        warnings.warn("wold.sources.ground._tile20 is now wold.os_tile", DeprecationWarning, stacklevel=2)
        return os_tile
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
