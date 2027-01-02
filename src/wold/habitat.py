"""Habitat classes: fine terrain summarised to class fractions and conditions per coarse cell.

Fine pixels are shared between open water, a riverbank strip and one of the other classes, so a
strip narrower than a pixel keeps its true area. `PARAMS` holds every threshold with its source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numba
import numpy as np
import pyflwdir
from affine import Affine
from pyflwdir import dem
from scipy import ndimage

from .grid import YEAR_DAYS, YEAR_S, Grid, block_mean, blocks

PARAMS = {
    "channel_min_km2": (1.0, "prior: smallest drained area that holds a channel"),
    "channel_chalk_km2": (16.0, "measured: median area drained by natural OS Open Rivers heads on bare chalk "
                          "(17.2 km2 south, n=328; 9.2 north, n=30). Limestone and covered chalk are near 1"),
    "wet_slope_floor": (0.001, "prior: gentlest slope that still drains"),
    "wetness_rescale": (0.1967, "measured: class wetness over per-cell wetness, both averaged over the land of Britain "
                        "(0.105 / 0.535, natural water). One number for every cut, so a cell does not depend on its box"),
    "wetness_pixel_m": (50.0, "chosen: a / tan(slope) depends on pixel size, so terrain is averaged to the nearest size that divides a cell"),
    "river_carve_m": (30.0, "prior: depth mapped rivers are cut into the terrain for routing only, so flats drain along them"),
    "transmissivity_unknown": (10.0, "prior: m2/day where there is no geology"),
    "river_burn_km2": (10.0, "prior: rivers at least this large take their course from the context terrain"),
    "bankfull_x_mean": (5.0, "prior (landsim priors/rivers.yaml): bankfull over mean flow, British rivers"),
    "width_coef": (3.33, "Hey and Thorne 1986: bankfull width = a Q^0.5, a = 4.33 grassy to 2.34 wooded banks"),
    "bank_top_coef": (0.497, "measured: height of the bank top over the water = a W^b, m, on 1355 of the least modified River Habitat Survey sites; "
                      "70 to 89 % of the others fall within a factor of 2 (experiments/bank_height.py)"),
    "bank_top_exponent": (0.421, "measured: as bank_top_coef"),
    "bed_reach_m": (250.0, "prior: a river's level is the median ground of its pixels this far up and down it. On 125 squares of lidar the middle river pixel then "
                         "misses by 0.63 m and not 0.76 (experiments/ground.yaml)"),
    "bank_top_min_width_m": (1.0, "prior: a narrower channel has the banks of one this wide"),
    "bank_widths": (1.0, "prior: riverbank strip as a multiple of channel width, each side"),
    "bank_min_m": (5.0, "prior: narrowest strip, about one tree crown"),
    "bank_max_m": (30.0, "prior: widest strip"),
    "river_max_width_m": (200.0, "prior: mapped water wider than this is a lake or estuary and gets no riverbank"),
    "floodplain_min_km2": (10.0, "prior: smallest drained area with a floodplain"),
    "floodplain_b": (0.3, "Nardi et al. 2019 (GFPLAIN): flood depth in proportion to area^b; a coefficient of 1, in m and km2, is pyflwdir's"),
    "hollow_m2": (2000.0, "Montgomery and Foufoula-Georgiou 1993, Tennessee Valley, California: a channel begins where area x slope squared passes this, m2"),
    "valley_search_m": (50.0, "prior: look this far along each axis for a channel near a valley bottom, one Terrain 50 pixel"),
    "hollow_far_m": (5000.0, "prior: a longer way to a channel counts as this"),
    "hollow_slope_floor": (0.01, "prior: gentler ground counts as this steep where channels begin"),
    "steep_deg": (30.0, "prior: near the angle of repose of loose debris"),
    "band_edges_m": ((2.0, 10.0, 40.0), "prior: height above the nearest stream; bands follow the idea of Swenson et al. 2019"),
    "evaporation_exponent": (2.0, "Turc 1954, Pike 1964: yearly evaporation = P / (1 + (P / PET)^n)^(1/n), PET Thornthwaite and Mather"),
    "runoff_unknown_mm": (300.0, "prior: yearly runoff where there is no climate"),
    "soil_max_m": (1.5, "prior: deepest rooted soil"),
    "soil_slope_deg": (20.0, "landsim t0 rule: depth falls as exp(-slope/20)"),
}
P = {k: v[0] for k, v in PARAMS.items()}

# The classes' own wetness is the default; per-cell wetness follows from `wetness()`.
# Riverbank scour: ground lost to the river, 0.0012 to 0.0046 a year in seven English and Welsh catchments (Janes et al.
# 2017, eroded area by channel length and width, over banks one channel width wide on each side); 0.03 fits only an actively moving bend.
# Flood days: English and Welsh rivers top their banks 0.6 % of the time, just over 2 days a year (Nixon 1959, in Soar and Thorne 2001 p. 158). The floodplain's come from gauges;
# before 2026-12-23 they were 10, without a source.
# name, wetness, treeless, flood_days, soil_depth, scour. All priors; None means per cell.
GAUGED_FLOOD_DAYS = 2.2  # the middle of 139 English gauges, over the flood passed in two years of three (experiments/floods.yaml)
CLASSES = [
    dict(name="water", wetness=1.0, treeless=True, flood_days=365.0, soil_depth=None, scour=0.0),
    dict(name="riverbank", wetness=0.3, treeless=False, flood_days=2.0, soil_depth=1.5, scour=0.003),
    dict(name="floodplain", wetness=0.4, treeless=False, flood_days=GAUGED_FLOOD_DAYS, soil_depth=1.5, scour=0.002),
    dict(name="valley_floor", wetness=0.5, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0),
    dict(name="lower_slope", wetness=0.15, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0),
    dict(name="mid_slope", wetness=0.05, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0),
    dict(name="upper_slope", wetness=0.0, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0),
    dict(name="steep", wetness=0.0, treeless=False, flood_days=0.0, soil_depth=None, scour=0.005),
]
NAMES = [c["name"] for c in CLASSES]
WATER, BANK, FLOODPLAIN, FLOOR, LOWER, MID, UPPER, STEEP = range(8)
PRESETS = ("tile", "mosaic")
# What heights over the stream count from: the water, or the ground of the stream's own pixel, which on coarse terrain is mostly bank.
HEIGHTS = ("water", "ground")
BEDS = ("even", "pixel")  # the level of a river pixel: evened along the river, or its own
FOLLOW = ("arrows", "terrain")  # which way mapped rivers run: as the map says, or as the terrain lets them
WIDTH_RULES = ("hey", "rhs")  # bankfull width rule: Hey and Thorne at 5x mean flow (default), or RHS build fit
NODATA = -9999.0


def classes(floodplain_flood_days: float | None = None, **bank) -> list[dict]:
    """The classes, with other values for the riverbank (`scour`, `flood_days`) or the floodplain's flood days."""
    if unknown := bank.keys() - {"scour", "flood_days"}:
        raise ValueError(f"only the riverbank's scour and flood_days can be set, not {sorted(unknown)}")
    other = {"riverbank": bank, "floodplain": {} if floodplain_flood_days is None else {"flood_days": floodplain_flood_days}}
    return [c | other.get(c["name"], {}) for c in CLASSES]


def slope_deg(z: np.ndarray, res: float, over: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slope (degrees) and the eastward and northward gradients, central differences between pixels `over` to either side."""
    if over > 1:
        p = np.pad(z, over, mode="edge")
        dr, dc = ((np.roll(p, -over, a) - np.roll(p, over, a))[over:-over, over:-over] / (2 * over * res) for a in (0, 1))
    else:
        dr, dc = np.gradient(z, res)
    return np.degrees(np.arctan(np.hypot(dr, dc))), dc, -dr


def soil_depth(slope: np.ndarray) -> np.ndarray:
    return P["soil_max_m"] * np.exp(-slope / P["soil_slope_deg"])


def runoff(pr: np.ndarray, pet: np.ndarray) -> np.ndarray:
    """Yearly runoff per cell, whole mm, from monthly rain and potential evaporation. Whole numbers keep
    sums along rivers exact, so they do not depend on how a cut is split."""
    p, e, n = pr.sum(-1), pet.sum(-1), P["evaporation_exponent"]
    with np.errstate(invalid="ignore", divide="ignore"):
        q = p - p / (1 + (p / np.maximum(e, 1e-9)) ** n) ** (1 / n)
    return np.where(np.isfinite(q), np.round(np.maximum(q, 1)), P["runoff_unknown_mm"])


def channel_width(flow_mm_km2, rule: str = "hey"):
    """Bankfull width (m) from the mean flow, given as yearly runoff (mm) times area (km2).
    `rule` is "hey" (Hey and Thorne 1986 at 5x mean flow, default) or "rhs" (measured RHS build fit)."""
    if rule not in WIDTH_RULES:
        raise ValueError(f"width rule is one of {', '.join(WIDTH_RULES)}, not {rule!r}")
    if rule == "rhs":
        from .rivers import bankfull_width

        return bankfull_width(np.maximum(flow_mm_km2, 0) * 1e3 / YEAR_S)
    return P["width_coef"] * np.sqrt(P["bankfull_x_mean"] * np.maximum(flow_mm_km2, 0) * 1e3 / YEAR_S)


def bank_top(width):
    """Height of the bank top over the water (m) beside a channel of bankfull `width`, m. The water is as River Habitat
    Survey finds it on the day, which it asks not to be in spate."""
    return P["bank_top_coef"] * np.maximum(width, P["bank_top_min_width_m"]) ** P["bank_top_exponent"]


def carve(z: np.ndarray, courses) -> np.ndarray:
    """Terrain to route water over. `courses` marks mapped rivers, or is the `Ways` they run (`sources.ground.river_ways`)."""
    if courses is None:
        return z
    if not hasattr(courses, "level"):
        return np.where(courses, z - P["river_carve_m"], z)
    out = z + np.asarray(P["river_carve_m"], z.dtype)
    on = np.isfinite(courses.level) & np.isfinite(z)
    out[on] = courses.level[on]
    return out


@numba.njit
def _even(idxs_ds, channel, area, z, reach):
    """Ground of each channel pixel as the median of up to `reach` channel pixels up and as many down the largest river through it.
    As many each way: a bed that only falls keeps its own ground, however steep."""
    n = z.size
    up, most = np.full(n, -1, np.int64), np.zeros(n)
    for i in range(n):
        d = idxs_ds[i]
        if channel[i] and d >= 0 and d != i and area[i] > most[d]:
            up[d], most[d] = i, area[i]
    out, seen = z.copy(), np.empty(2 * reach + 1)
    for i in range(n):
        if not channel[i]:
            continue
        seen[0], k = z[i], 1
        above = below = i
        for _ in range(reach):
            above, d = up[above], idxs_ds[below]
            if above < 0 or d < 0 or d == below or not channel[d]:
                break
            below = d
            seen[k], seen[k + 1] = z[above], z[below]
            k += 2
        out[i] = np.median(seen[:k])
    return out


@numba.njit
def _carry(idxs_ds, seq, drain, value):
    """Each pixel's value at the drain it reaches; 0 where it reaches none."""
    out = np.zeros(value.size, value.dtype)
    for i in seq:
        out[i] = value[i] if drain[i] else out[idxs_ds[i]] if idxs_ds[i] != i else 0
    return out


@numba.njit
def _routed_drain(idxs_ds, seq, drain, z, nx, res):
    """Height above the downstream `drain` pixel (`hand`, m), D8 flow-path distance (`path`, m)
    and chord distance (`chord`, m) to that same drain pixel. Pixels leaving the grid before
    meeting a drain get `meets = -1` and NaN."""
    n = z.size
    meets = np.full(n, -1, np.int64)
    path = np.full(n, np.nan)
    hand = np.full(n, np.nan)
    chord = np.full(n, np.nan)
    diag = res * math.sqrt(2.0)
    for i in seq:
        if drain[i]:
            meets[i] = i
            path[i] = 0.0
            hand[i] = 0.0
            chord[i] = 0.0
        else:
            d = idxs_ds[i]
            if d >= 0 and d != i and meets[d] >= 0:
                m = meets[d]
                meets[i] = m
                step = diag if (i // nx != d // nx and i % nx != d % nx) else res
                path[i] = path[d] + step
                hand[i] = max(z[i] - z[m], 0.0)
                dr = (i // nx) - (m // nx)
                dc = (i % nx) - (m % nx)
                chord[i] = res * math.hypot(dr, dc)
    return meets, hand, path, chord


def routed_mound(z: np.ndarray, drain: np.ndarray, res: float, flw=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Routed height above nearest `drain` pixel (m), D8 flow-path distance (m) and chord distance (m)
    to that same drain pixel along downhill flow paths on terrain `z` (pixel size `res`, m).
    Pixels that leave the grid before meeting `drain` are NaN. Pass an existing pyflwdir flow graph
    `flw` to avoid rebuilding depressions."""
    if flw is None:
        flw = _flow(z, res)
    zf = np.where(np.isfinite(z), z, 0.0).astype(np.float64)
    _, hand, path, chord = _routed_drain(flw.idxs_ds, flw.idxs_seq, np.asarray(drain, bool).ravel(), zf.ravel(), z.shape[1], float(res))
    land = np.isfinite(z)
    return tuple(np.where(land, v.reshape(z.shape), np.nan) for v in (hand, path, chord))


def mound_fall(hand: np.ndarray, dist: np.ndarray, half: np.ndarray, slope: np.ndarray | None = None, on_drain: np.ndarray | None = None) -> np.ndarray:
    """Dupuit mound shape, 1/m: height above the stream over x * (L - x / 2), where `half` is the
    stream-to-divide distance L (floored at `dist`). Times transmissivity T (m2/day), this is the
    maximum steady recharge (m/day) the ground can shed before the water mound reaches the surface.
    On `on_drain` pixels (dist == 0), reduces to the exact x -> 0 limit `slope / half` when `slope`
    is given, rather than zeroing out a narrow stream's whole terrain pixel."""
    h = np.maximum(np.asarray(hand, float), 0.0)
    x = np.asarray(dist, float)
    L = np.maximum(np.asarray(half, float), np.maximum(x, 0.0))
    denom = x * (L - 0.5 * x)
    out = np.where(x > 0, h / np.where(x > 0, denom, 1.0), np.where(np.isfinite(x), 0.0, np.nan))
    if on_drain is not None and slope is not None:
        out = np.where(on_drain, np.asarray(slope, float) / np.maximum(L, 1e-9), out)
    return out


# pyflwdir runs these two loops over every pixel in plain Python.
_hand, _floodplains = numba.njit(dem.height_above_nearest_drain), numba.njit(dem.floodplains)


@numba.njit
def _circles(d8, dr, dc):
    """One pixel of each circle that the codes run in, as flat indices."""
    ny, nx = d8.shape
    seen, out = np.zeros(ny * nx, np.uint8), []
    for start in range(ny * nx):
        i = start
        while seen[i] == 0:
            seen[i] = 1
            code = d8[i // nx, i % nx]
            if code == 0 or code == 247:
                break
            r, c = i // nx + dr[code], i % nx + dc[code]
            if not (0 <= r < ny and 0 <= c < nx):
                break
            i = r * nx + c
            if seen[i] == 1:
                out.append(i)
        i = start
        while seen[i] == 1:
            seen[i] = 2
            code = d8[i // nx, i % nx]
            if code == 0 or code == 247:
                break
            r, c = i // nx + dr[code], i % nx + dc[code]
            if not (0 <= r < ny and 0 <= c < nx):
                break
            i = r * nx + c
    return out


def steer(d8: np.ndarray, z: np.ndarray, ways) -> np.ndarray:
    """Flow directions, changed in place: each mapped river pixel (`sources.ground.river_ways`) leads to the next of its own river, and water stops at the open sea,
    where it would else run on along the coast till one mouth drains half a country. Where a river's end spills back to its own upper course, it stops."""
    land = d8 != 247
    on = land & (ways.to != 255)
    d8[on] = ways.to[on]
    d8[land & (ways.level == 0) & ~(z > 0)] = 0
    dr, dc = np.zeros(256, np.int64), np.zeros(256, np.int64)
    for code, step in {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}.items():
        dr[code], dc[code] = step
    d8.flat[np.array(_circles(d8, dr, dc), np.int64)] = 0
    return d8


def _flow(z: np.ndarray, res: float, ways=None):
    """`z` as `carve` leaves it."""
    if hasattr(ways, "level"):
        d8 = pyflwdir.dem.fill_depressions(np.where(np.isfinite(z), z, NODATA).astype("float32"), nodata=NODATA)[1]
        return pyflwdir.from_array(steer(d8, z, ways), ftype="d8", check_ftype=False, transform=Affine(res, 0, 0, 0, -res, 0), latlon=False)
    return pyflwdir.from_dem(np.where(np.isfinite(z), z, NODATA).astype("float32"), nodata=NODATA,
                             transform=Affine(res, 0, 0, 0, -res, 0), latlon=False)


@dataclass
class Rivers:
    """River courses from a wider, coarser terrain: vertices (x, y) in flow order, drained area (km2),
    mean flow (mm km2) and distance to the outlet (m)."""

    paths: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


def channel_share(chalk: np.ndarray) -> np.ndarray:
    """How much of a channel each km2 of ground makes: channels start where the sum upstream reaches 1."""
    return np.where(chalk, 1 / P["channel_chalk_km2"], 1 / P["channel_min_km2"])


def context_rivers(z: np.ndarray, grid: Grid, share: np.ndarray | None = None,
                   courses: np.ndarray | None = None, runoff_mm=300.0) -> Rivers:
    """`courses` marks mapped rivers. Without them a flat below sea level is crossed by the straight
    lines that pit filling draws."""
    flw = _flow(carve(z, courses), grid.res, courses)
    upa = flw.upstream_area("km2")
    flow = flw.accuflux(np.where(np.isfinite(z), runoff_mm, 0.0) * (grid.res**2 / 1e6))
    on = upa >= P["river_burn_km2"]
    if share is not None:
        on &= flw.accuflux(np.where(np.isfinite(z), share * grid.res**2 / 1e6, 0.0)) >= 1
    paths = []
    if on.any():
        ds = np.asarray(flw.idxs_ds)
        flat, area = on.ravel(), upa.ravel()
        ncol = grid.shape[1]
        heads = flat.copy()
        idx = np.flatnonzero(flat)
        heads[ds[idx][ds[idx] != idx]] = False
        seen, dist = np.zeros(flat.size, bool), np.zeros(flat.size)
        for h in np.flatnonzero(heads):
            path = [h]
            while not seen[path[-1]] and ds[path[-1]] != path[-1] and ds[path[-1]] >= 0:
                seen[path[-1]] = True
                path.append(ds[path[-1]])
            seen[path[-1]] = True
            p = np.array(path)
            x, y = grid.xmin + (p % ncol + 0.5) * grid.res, grid.ymax - (p // ncol + 0.5) * grid.res
            # A path that joins an earlier one ends at the junction, which already has its distance.
            step = np.r_[np.hypot(np.diff(x), np.diff(y)), 0.0]
            dist[p] = dist[p[-1]] + step[::-1].cumsum()[::-1]
            paths.append((x, y, area[p], flow.ravel()[p], dist[p]))
    return Rivers(paths)


def _burn(z: np.ndarray, grid: Grid, rivers: Rivers) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lower the terrain along the context rivers, deeper towards the outlet so each course falls
    all the way, and return the area (km2) and flow (mm km2) that enter the grid from outside."""
    out, inflow, inq = z.copy(), np.zeros(z.shape), np.zeros(z.shape)
    ny, nx = z.shape
    depth = np.zeros(z.shape)
    far = max((d.max() for *_, d in rivers.paths), default=0.0)
    for x, y, a, q, dist in rivers.paths:
        n = max(1, math.ceil(np.hypot(np.diff(x), np.diff(y)).max(initial=0) / grid.res * 2))
        t = np.arange((len(x) - 1) * n + 1) / n if len(x) > 1 else np.zeros(1)
        k = np.arange(len(x))
        c = np.floor((np.interp(t, k, x) - grid.xmin) / grid.res).astype(int)
        r = np.floor((grid.ymax - np.interp(t, k, y)) / grid.res).astype(int)
        at = np.floor(t).astype(int)
        ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        entry = ok & ~np.r_[True, ok[:-1]]
        for total, v in ((inflow, a), (inq, q)):
            total[r[entry], c[entry]] = np.maximum(total[r[entry], c[entry]], v[at][entry])
        np.maximum.at(depth, (r[ok], c[ok]), 1000 + 0.01 * (far - np.interp(t, k, dist)[ok]))
    on = (depth > 0) & np.isfinite(z)
    out[on] = -depth[on]
    land = np.isfinite(z)
    return out, np.where(land, inflow, 0), np.where(land, inq, 0)


def _overlap(d, half, lo, hi):
    """Share of a pixel whose centre is d from a line, spanning d +- half, between lo and hi.
    The pixel on the line spans 0..half on both sides."""
    a, b = np.where(d < half, 0.0, d - half), np.where(d < half, half, d + half)
    return np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0, None) / (b - a)


@numba.njit(inline="always")
def _trap_cdf(x, a, b):
    """CDF of the signed perpendicular distance across a square pixel, sum of Uniform[-a, a] and Uniform[-b, b] (0 <= a <= b)."""
    u = abs(x)
    if u <= b - a:
        g = u / (2.0 * b)
    elif u < b + a and a > 0.0:
        t = b + a - u
        g = 0.5 - 0.5 * t * t / (4.0 * a * b)
    else:
        g = 0.5
    return 0.5 + (g if x >= 0.0 else -g)


@numba.njit
def _end_area(tc, tr, lo, hi, v, half):
    """Clip a unit pixel in along/across coordinates to the finite strip."""
    # Each half-plane can add at most one vertex to a convex polygon.
    points = np.empty((8, 2))
    out = np.empty_like(points)
    n = 4
    for i in range(n):
        x = 0.5 if i in (1, 2) else -0.5
        y = 0.5 if i >= 2 else -0.5
        points[i, 0] = tc * x + tr * y
        points[i, 1] = tc * y - tr * x
    for axis, sign, bound in ((0, -1, -lo), (0, 1, hi), (1, -1, half + v), (1, 1, half - v)):
        count = 0
        for i in range(n):
            prev = sign * points[(i - 1) % n, axis] - bound
            curr = sign * points[i, axis] - bound
            if (prev > 0) != (curr > 0):
                t = prev / (prev - curr)
                for j in range(2):
                    start = points[(i - 1) % n, j]
                    out[count, j] = start + t * (points[i, j] - start)
                count += 1
            if curr <= 0:
                out[count, 0], out[count, 1] = points[i, 0], points[i, 1]
                count += 1
        points, out = out, points
        n = count
    twice_area = 0.0
    for i in range(n):
        twice_area += points[(i - 1) % n, 0] * points[i, 1] - points[i, 0] * points[(i - 1) % n, 1]
    return 0.5 * abs(twice_area)


@numba.njit
def _line_shares(line, width, r0_arr, c0_arr, d_edt, res, bank_widths, bank_min, bank_max):
    """Exact square-pixel water and bank shares of 1-pixel channels at any orientation.

    Each channel pixel finds its local direction and perpendicular offset by Gaussian-weighted PCA over
    connected channel pixels within two steps (sigma^2 = 2 pixels), and each nearby pixel integrates the
    square overlap with the water and bank strips, both cut square across the channel at each end.
    """
    radius = 2
    ny, nx = line.shape
    nr = np.ones((ny, nx), np.float64)
    nc = np.zeros((ny, nx), np.float64)
    pshift = np.zeros((ny, nx), np.float64)
    umin = np.zeros((ny, nx), np.float64)
    umax = np.zeros((ny, nx), np.float64)
    side = 2 * radius + 1
    qr = np.empty(side * side, np.int64)
    qc = np.empty(side * side, np.int64)
    qd = np.empty(side * side, np.int64)
    seen = np.zeros((side, side), np.uint8)
    for r0 in range(ny):
        for c0 in range(nx):
            if not line[r0, c0]:
                continue
            for i in range(side):
                for j in range(side):
                    seen[i, j] = 0
            head, tail = 0, 1
            qr[0], qc[0], qd[0] = r0, c0, 0
            seen[radius, radius] = 1
            while head < tail:
                r, c, dist = qr[head], qc[head], qd[head]
                head += 1
                if dist >= radius:
                    continue
                for dr in (-1, 0, 1):
                    rr = r + dr
                    if rr < 0 or rr >= ny:
                        continue
                    lr = rr - r0 + radius
                    if lr < 0 or lr >= side:
                        continue
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        cc = c + dc
                        if cc < 0 or cc >= nx:
                            continue
                        lc = cc - c0 + radius
                        if lc < 0 or lc >= side:
                            continue
                        if not seen[lr, lc] and line[rr, cc]:
                            seen[lr, lc] = 1
                            qr[tail], qc[tail], qd[tail] = rr, cc, dist + 1
                            tail += 1
            if tail == 1:
                continue
            wsum, mr, mc = 0.0, 0.0, 0.0
            for k in range(tail):
                dr, dc = float(qr[k] - r0), float(qc[k] - c0)
                wt = math.exp(-(dr * dr + dc * dc) / 4.0)
                wsum += wt
                mr += wt * dr
                mc += wt * dc
            mr /= wsum
            mc /= wsum
            vrr, vcc, vrc = 0.0, 0.0, 0.0
            for k in range(tail):
                dr, dc = float(qr[k] - r0), float(qc[k] - c0)
                wt = math.exp(-(dr * dr + dc * dc) / 4.0)
                dr -= mr
                dc -= mc
                vrr += wt * dr * dr
                vcc += wt * dc * dc
                vrc += wt * dr * dc
            if vrr + vcc < 1e-12:
                continue
            ang = 0.5 * math.atan2(2.0 * vrc, vcc - vrr)
            tc, tr = math.cos(ang), math.sin(ang)
            n_r, n_c = tc, -tr
            nr[r0, c0], nc[r0, c0] = n_r, n_c
            pshift[r0, c0] = mr * n_r + mc * n_c
            lo_u, hi_u = 0.0, 0.0
            for k in range(tail):
                u = (qr[k] - r0) * tr + (qc[k] - c0) * tc
                if u < lo_u:
                    lo_u = u
                if u > hi_u:
                    hi_u = u
            umin[r0, c0], umax[r0, c0] = lo_u, hi_u

    wshare = np.zeros((ny, nx), np.float64)
    bank = np.zeros((ny, nx), np.float64)
    for r in range(ny):
        for c in range(nx):
            r0, c0 = r0_arr[r, c], c0_arr[r, c]
            w = width[r0, c0]
            st = bank_widths * w
            if st < bank_min:
                st = bank_min
            elif st > bank_max:
                st = bank_max
            hw = 0.5 * w
            hi = hw + st
            ps = pshift[r0, c0]
            lo_u, hi_u = umin[r0, c0], umax[r0, c0]
            um = -lo_u if -lo_u > hi_u else hi_u
            if d_edt[r, c] > hi / res + 1.0 + abs(ps) + um:
                continue
            n_r, n_c = nr[r0, c0], nc[r0, c0]
            tr, tc = -n_c, n_r
            dr, dc = float(r - r0), float(c - c0)
            u = dr * tr + dc * tc
            v = dr * n_r + dc * n_c - ps
            ax, ay = abs(n_c), abs(n_r)
            extent = 0.5 * (ax + ay)
            # Extend the terminal centre by half a raster step along the line.
            step = 0.5 / max(ax, ay)
            lo, upper = lo_u - step - u, hi_u + step - u
            if lo >= extent or upper <= -extent or abs(v) >= hi / res + extent:
                continue
            if lo > -extent or upper < extent:
                ws = _end_area(tc, tr, lo, upper, v, hw / res)
                total = _end_area(tc, tr, lo, upper, v, hi / res)
                wshare[r, c] = ws
                bank[r, c] = max(0.0, total - ws)
                continue
            d = abs(v) * res
            a = 0.5 * res * min(ax, ay)
            b = 0.5 * res * max(ax, ay)
            f0m, fwm, fhm = _trap_cdf(-d, a, b), _trap_cdf(hw - d, a, b), _trap_cdf(hi - d, a, b)
            f0p, fwp, fhp = _trap_cdf(d, a, b), _trap_cdf(hw + d, a, b), _trap_cdf(hi + d, a, b)
            ws = (fwm - f0m) + (fwp - f0p)
            bk = (fhm - fwm) + (fhp - fwp)
            wshare[r, c] = ws if ws > 0.0 else 0.0
            bank[r, c] = bk if bk > 0.0 else 0.0
    return wshare, bank


@dataclass
class Pixels:
    water: np.ndarray  # share of the pixel
    bank: np.ndarray  # share of the pixel
    kind: np.ndarray  # class of the rest
    slope: np.ndarray
    hand: np.ndarray
    area_km2: np.ndarray
    wetness: np.ndarray
    height: np.ndarray  # over the water, m
    bank_height: np.ndarray  # of the bank top over the water, m
    meets: np.ndarray | None = None  # the pixel, as a flat index, where its way down first meets a channel or water; -1 if none
    flow: np.ndarray | None = None  # mean, m3/s
    down: np.ndarray | None = None  # the next pixel down, as a flat index; itself where water ends


def free_share(px: Pixels) -> np.ndarray:
    """The share of each pixel that is neither water, bank nor floodplain."""
    return np.where(px.kind == FLOODPLAIN, 0.0, 1 - px.water - px.bank)


def flood_by_level(z: np.ndarray, channel: np.ndarray, upa: np.ndarray) -> np.ndarray:
    """Ground below the flood level of the nearest river and joined to it. The level is the river's
    height plus area^b, the depth the flow-path rule uses, but a ditch cannot divert it."""
    river = channel & (upa >= P["floodplain_min_km2"])
    if not river.any():
        return river
    idx = ndimage.distance_transform_edt(~river, return_distances=False, return_indices=True)
    stage = np.where(river, z + np.maximum(upa, 0) ** P["floodplain_b"], 0)[tuple(idx)]
    lab, n = ndimage.label((z <= stage) | river)
    joined = np.zeros(n + 1, bool)
    joined[np.unique(lab[river])] = True
    joined[0] = False
    return joined[lab]


def wetness_step(cell: int, res: float) -> int:
    """How many pixels along a side wetness averages. It divides the cell, or cells smaller than that share squares of the grid, so the result does not depend on the box."""
    if cell * res < P["wetness_pixel_m"]:
        return round(P["wetness_pixel_m"] / res)
    return min((n for n in range(1, cell + 1) if cell % n == 0), key=lambda n: abs(math.log(n * res / P["wetness_pixel_m"])))


def drained_km2(z: np.ndarray, res: float, courses: np.ndarray | None = None) -> np.ndarray:
    return _flow(carve(z, courses), res).accuflux(np.where(np.isfinite(z), 1.0, 0.0)) * (res * res / 1e6)


def wetness(z: np.ndarray, res: float, runoff_mm, trans, cell: int | None = None, courses: np.ndarray | None = None,
            area_km2: np.ndarray | None = None) -> np.ndarray:
    """Share of the soil that is saturated in an average year: recharge from upslope over what the slope
    can carry, R a / (T tan slope), at most 1 (O'Loughlin 1986; Montgomery and Dietrich 1994).
    `cell` is the pixels along a tile cell. `area_km2` is the drained area, if known, on terrain averaged
    by `wetness_step`. Runoff may vary by pixel; each uses its own."""
    k = wetness_step(cell or math.gcd(*z.shape), res)
    t, q = (np.broadcast_to(np.asarray(v, "float64"), z.shape) for v in (trans, runoff_mm))
    if k > 1:
        z, t, q, res = block_mean(z, k), block_mean(t, k), block_mean(q, k), res * k
        courses = None if courses is None else blocks(courses, k).any(-1)
    land = np.isfinite(z)
    if area_km2 is None:
        area_km2 = drained_km2(z, res, courses)
    a = area_km2 * 1e6 / res
    fall = np.maximum(np.tan(np.radians(np.nan_to_num(slope_deg(z, res)[0]))), P["wet_slope_floor"])
    w = np.where(land, np.minimum(q / 1000 / YEAR_DAYS * a / (t * fall), 1.0), 1.0)
    return w.repeat(k, 0).repeat(k, 1)


def hollows(z: np.ndarray, water: np.ndarray, course: np.ndarray, area_km2: np.ndarray, res: float, *, convergent: bool = False, valleys: bool = False) -> np.ndarray:
    """Where water leaves the ground: mapped rivers and water, the sea (nan in `z`), and pixels that drain `hollow_m2` over their slope squared."""
    steep = np.nan_to_num(np.hypot(*np.gradient(np.where(np.isfinite(z), z, 0.0), res)))
    inferred = area_km2 * 1e6 >= P["hollow_m2"] / np.maximum(steep, P["hollow_slope_floor"]) ** 2
    if convergent or valleys:
        # Parallel strips of open slope gather area too. Look for a local
        # peak across a row or column, so a diagonal stream counts as well.
        peak = np.zeros_like(inferred)
        for a, out in ((area_km2, peak), (area_km2.T, peak.T)):
            out[1:-1] |= (a[1:-1] > a[:-2]) & (a[1:-1] > a[2:])
        inferred &= peak
    if valleys:
        # Look across the valley on the axis bending upwards most.
        # A low in slope there can be offset from the routed area peak.
        gy, gx = np.gradient(z)
        yy, xx = np.gradient(gy, axis=0), np.gradient(gx, axis=1)
        g = np.hypot(gy, gx)
        bottom = np.zeros_like(inferred)
        for v, across, out in ((g, yy > xx, bottom), (g.T, (xx >= yy).T, bottom.T)):
            out[1:-1] |= across[1:-1] & (v[1:-1] < v[:-2]) & (v[1:-1] <= v[2:])
        radius = math.floor(P["valley_search_m"] / res)
        inferred = bottom & (yy + xx > 0) & ndimage.maximum_filter(inferred, 2 * radius + 1)
    return ~np.isfinite(z) | water | course | inferred


def fifths(z: np.ndarray, free: np.ndarray, channel: np.ndarray, res: float, f: int, many: int = 5) -> dict[str, np.ndarray]:
    """The free ground of each cell of `f` by `f` pixels in `many` parts of equal area, slowest to drain first, by slope over the way to the nearest `channel`. `free` is
    the share of a pixel to count, as `free_share`. Of each part the mean way, m (`part_to_hollow`), the mean of slope over way, per m (`part_drain`), and the mean slope,
    rise over run (`part_slope`): (rows, columns, many), nan where nothing is free. Ways count to `hollow_far_m`: give a margin as wide, or a channel beyond the edge is missed."""
    steep = np.nan_to_num(np.hypot(*np.gradient(np.where(np.isfinite(z), z, 0.0), res)))
    way = res * np.maximum(ndimage.distance_transform_edt(~channel), 0.5) if channel.any() else np.full(z.shape, np.inf)
    way = np.minimum(way, P["hollow_far_m"])
    ny, nx = z.shape[0] // f, z.shape[1] // f
    s, w, share = (blocks(np.asarray(v, float)[: ny * f, : nx * f], f) for v in (steep, way, np.where(np.isfinite(z), free, 0.0)))
    order = np.argsort(s / w, axis=-1, kind="stable")
    s, w, share = (np.take_along_axis(v, order, -1) for v in (s, w, share))
    end = np.cumsum(share, -1)
    total = np.where(end[..., -1:] > 0, end[..., -1:], np.nan)
    end = end / total * many
    start = np.concatenate([np.zeros((ny, nx, 1)), end[..., :-1]], -1)
    out = {k: np.empty((ny, nx, many)) for k in ("part_to_hollow", "part_drain", "part_slope")}
    for i in range(many):
        own = np.clip(np.minimum(end, i + 1) - np.maximum(start, i), 0, None)
        own = own / own.sum(-1, keepdims=True)
        for k, v in (("part_to_hollow", w), ("part_drain", s / w), ("part_slope", s)):
            out[k][..., i] = (own * v).sum(-1)
    return out


@dataclass
class Routing:
    """What a pixel knows of the river basin it lies in."""

    count: np.ndarray  # pixels drained, itself included
    flow: np.ndarray  # yearly runoff drained, mm km2
    signed_hand: np.ndarray  # ground minus ground at the drain, m
    flood: np.ndarray
    channel: np.ndarray
    drop: np.ndarray  # from the ground of that stream's pixel to its water, m
    meets: np.ndarray | None = None  # that stream's pixel, as a flat index; -1 if none
    down: np.ndarray | None = None  # the next pixel down, as a flat index; itself where water ends

    @property
    def hand(self) -> np.ndarray:
        """Height for ground classes, with depressions counted as valley floor."""
        return np.maximum(self.signed_hand, 0)


def route(flw, z: np.ndarray, res: float, water: np.ndarray, share: np.ndarray, runoff_mm,
          dug: np.ndarray | None = None, inflow: np.ndarray | None = None, inq: np.ndarray | None = None,
          flood_rule: str = "path", beds: str = "even", over: int = 1, streams: bool = False, width_rule: str = "hey") -> Routing:
    """Everything that depends on the whole basin. Sums are of whole pixels, whole millimetres and
    sixteenths, so they are exact in any order. The heights in `z` are `over` pixels apart, if smoothed."""
    land, km2 = np.isfinite(z), res * res / 1e6
    zero = 0.0
    count = np.where(land, flw.accuflux(np.where(land, 1.0 + (zero if inflow is None else inflow / km2), 0.0)), 0.0)
    flow = np.where(land, flw.accuflux(np.where(land, runoff_mm + (zero if inq is None else inq / km2), 0.0)), 0.0) * km2
    starts = flw.accuflux(np.where(land, share + (zero if inflow is None else inflow / km2), 0.0))
    channel = land & (starts >= 1 / km2)
    if dug is not None:
        channel &= ~dug
    upa = count * km2

    zf = np.where(land, z, NODATA).astype("float32")
    drain = channel | (water & land)
    hand = _hand(flw.idxs_ds, flw.idxs_seq, drain.ravel(), zf.ravel()).reshape(z.shape).astype("float32")
    # Slopes that leave the box before meeting a channel: height above the lowest point they reach.
    lost = land & (hand == NODATA)
    if lost.any():
        outlet = zf.ravel()[np.asarray(flw.idxs_pit)]
        basin = np.asarray(flw.basins()).astype(int)
        hand[lost] = (zf - np.r_[np.float32(0), outlet][np.clip(basin, 0, len(outlet))])[lost]
    hand[~land] = 0
    # A pixel wider than its channel is mostly bank. Mapped water is at the height the terrain gives it.
    width = channel_width(flow, rule=width_rule)
    under = np.where(channel & ~water, bank_top(width) * np.maximum(1 - width / (res * over), 0), 0).astype("float32")
    if beds == "even":  # the pixel of a narrow river holds bank, bridge or slope as it falls; its neighbours along the river say the same less by chance
        under += (zf - _even(flw.idxs_ds, channel.ravel(), upa.ravel(), zf.ravel(), max(round(P["bed_reach_m"] / res), 1)).reshape(z.shape)) * channel
    drop = _carry(flw.idxs_ds, flw.idxs_seq, drain.ravel(), under.ravel()).reshape(z.shape)
    if flood_rule == "level":
        flood = flood_by_level(np.where(land, z, np.inf), channel, upa)
    else:
        # Only channels seed floods. Other pixels can still flood from downstream.
        flood = _floodplains(flw.idxs_ds, flw.idxs_seq, zf.ravel(), np.where(channel, upa, 0.0).ravel(),
                             P["floodplain_min_km2"], P["floodplain_b"]).reshape(z.shape) == 1
    meets = _carry(flw.idxs_ds, flw.idxs_seq, drain.ravel(), np.arange(1, z.size + 1)).reshape(z.shape) - 1 if streams else None
    return Routing(count, flow, hand, flood, channel, drop, meets, np.asarray(flw.idxs_ds).reshape(z.shape).astype(np.int64) if streams else None)


def narrow_water(mapped: np.ndarray, channel: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray]:
    """Mapped water narrow enough for banks, and where of it a channel passes within 100 m."""
    r_max = P["river_max_width_m"] / 2
    pad = np.pad(mapped, 1, mode="edge")
    core = (ndimage.distance_transform_edt(pad)[1:-1, 1:-1] * res > r_max) if mapped.any() else mapped
    wide = mapped & (ndimage.distance_transform_edt(~core) * res <= r_max * 1.5) if core.any() else core
    narrow = mapped & ~wide
    return narrow, narrow & ndimage.binary_dilation(channel, iterations=max(1, round(100 / res)))


def joined_rivers(narrow: np.ndarray, met: np.ndarray) -> np.ndarray:
    """The connected pieces of `narrow` that hold a pixel of `met`."""
    lab, n = ndimage.label(narrow, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[met])] = True
    keep[0] = False
    return keep[lab]


def pixel_shares(z: np.ndarray, res: float, mapped: np.ndarray, rt: Routing, river: np.ndarray, wet: np.ndarray, heights: str = "water", over: int = 1, width_rule: str = "hey") -> Pixels:
    """Classes and strips. Classes follow the shape of the ground, whatever `heights` counts from. Steepness is measured `over` pixels to either side. A pixel depends on nothing further than one kilometre away."""
    upa, channel = rt.count * (res * res / 1e6), rt.channel
    width = channel_width(rt.flow, rule=width_rule)
    half = res / 2
    bank, beside = np.zeros(z.shape), np.zeros(z.shape)  # beside: width of the channel the bank belongs to
    wshare = mapped.astype(float)

    def strip(w):
        return np.clip(P["bank_widths"] * w, P["bank_min_m"], P["bank_max_m"])

    # Unmapped channels: a line with its hydraulic width. Near a mapped river the map wins.
    line = channel & ~mapped
    if river.any():
        d, idx = ndimage.distance_transform_edt(~river, return_indices=True)
        line &= ~((d * res <= 150) & (upa >= P["river_burn_km2"]))
        w = ndimage.maximum_filter(np.where(channel, width, 0), size=2 * max(1, round(100 / res)) + 1)[tuple(idx)]
        d = d * res - half
        bank = np.where(mapped, 0, _overlap(d, half, 0.0, strip(w)))
        beside = np.where(bank > 0, w, 0)
    if line.any():
        d, idx = ndimage.distance_transform_edt(~line, return_indices=True)
        w = width[tuple(idx)]
        water_line, own = _line_shares(line, width, idx[0], idx[1], d, res, P["bank_widths"], P["bank_min_m"], P["bank_max_m"])
        wshare = np.maximum(wshare, water_line)
        beside = np.where(own > bank, w, beside)
        bank = np.maximum(bank, own)
    bank = np.minimum(bank, 1 - wshare)

    slope = np.nan_to_num(slope_deg(z, res, over)[0])
    hand = rt.hand
    kind = FLOOR + np.digitize(hand, P["band_edges_m"])
    kind = np.where(rt.flood, FLOODPLAIN, kind)
    kind = np.where(slope >= P["steep_deg"], STEEP, kind)
    # A high channel pixel cancels against its share of the drop only before clipping.
    over = (np.maximum(rt.signed_hand + rt.drop, 0), bank_top(beside)) if heights == "water" else (hand, hand)
    return Pixels(wshare, bank, kind, slope, hand, upa, wet, *over)


def classify(z: np.ndarray, grid: Grid, water: np.ndarray, runoff_mm, rivers: Rivers | None = None,
             share: np.ndarray | None = None, dug: np.ndarray | None = None, trans: np.ndarray | None = None,
             flood_rule: str = "path", cell: int | None = None, courses: np.ndarray | None = None, heights: str = "water",
             ways=None, beds: str = "even", over: int = 1, streams: bool = False, width_rule: str = "hey") -> Pixels:
    """Class shares for every fine pixel. `water` marks mapped open water; missing terrain is sea.
    `share` makes channels depend on the ground, `dug` marks channels to ignore, and `courses` mapped
    rivers for water to follow, `ways` in place of `courses` which way too (`sources.ground.river_ways`). `beds` "pixel" takes each river pixel's own ground. `runoff_mm` is one number or one per pixel."""
    res, inflow, inq = grid.res, None, None
    if rivers:
        zb, inflow, inq = _burn(z, grid, rivers)
    else:
        zb = carve(z, courses if ways is None else ways)
    rt = route(_flow(zb, res, None if rivers else ways), z, res, water, np.full(z.shape, 1 / P["channel_min_km2"]) if share is None else share,
               runoff_mm, dug, inflow, inq, flood_rule, beds, over, streams, width_rule=width_rule)
    mapped = water | ~np.isfinite(z)
    river = joined_rivers(*narrow_water(mapped, rt.channel, res))
    wet = wetness(z, res, runoff_mm, P["transmissivity_unknown"] if trans is None else trans, cell, courses,
                  None if rivers or wetness_step(cell or math.gcd(*z.shape), res) > 1 else rt.count * (res * res / 1e6))
    px = pixel_shares(z, res, mapped, rt, river, wet, heights, over, width_rule=width_rule)
    return replace(px, meets=rt.meets, flow=rt.flow * 1e3 / YEAR_S, down=rt.down) if streams else px


@numba.njit
def _next_cells(start, down, cell, stream):
    """From pixel `start` of each cell, the first other cell where the way down is in a `stream` pixel; -1 if the way ends first."""
    out = np.full(start.size, -1, np.int64)
    for k in range(start.size):
        i = start[k]
        while i >= 0:
            d = down[i]
            if d < 0 or d == i or cell[d] < 0:
                break
            i = d
            if cell[i] != k and stream[i]:
                out[k] = cell[i]
                break
    return out


def cell_streams(meets: np.ndarray, flow: np.ndarray, down: np.ndarray, f: int) -> dict[str, np.ndarray]:
    """The stream of each cell of f by f pixels: its own if any pixel holds a channel or water, else that of the cell where most of its pixels first meet one.
    `stream_east` and `stream_south`, in cells to it, and `stream_flow`, the largest mean flow there, m3/s. nan where the way down meets none.
    `next_east` and `next_south`, for cells with a stream of their own: cells to the next such cell that this largest stream enters. Its flow is no smaller and its largest stream lies further down, so steps never run in a ring: that rests on every pixel shedding some runoff, so that flow must grow along a way."""
    ny, nx = (n // f for n in meets.shape)
    to = blocks(np.where(meets >= 0, meets // meets.shape[1] // f * nx + meets % meets.shape[1] // f, -1), f)
    here = np.arange(ny * nx).reshape(ny, nx)
    own = blocks(meets == np.arange(meets.size).reshape(meets.shape), f)
    most = np.where(own, blocks(flow, f), 0).max(-1)
    order = np.sort(to, -1)
    n = (order[..., :, None] == order[..., None, :]).sum(-1) * (order >= 0)
    at = np.where(own.any(-1), here, np.take_along_axis(order, n.argmax(-1)[..., None], -1)[..., 0])
    ok = at >= 0
    inside = blocks(np.arange(meets.size).reshape(meets.shape), f)
    first = np.take_along_axis(inside, np.where(own, blocks(flow, f), -1).argmax(-1)[..., None], -1)[..., 0]
    of = here.repeat(f, 0).repeat(f, 1)
    then = _next_cells(np.where(own.any(-1), first, -1).ravel(), down.ravel(), of.ravel(), (meets == np.arange(meets.size).reshape(meets.shape)).ravel()).reshape(ny, nx)
    on = then >= 0
    steps = {"next_east": np.where(on, then % nx - here % nx, np.nan), "next_south": np.where(on, then // nx - here // nx, np.nan)}
    return steps | {"stream_east": np.where(ok, at % nx - here % nx, np.nan), "stream_south": np.where(ok, at // nx - here // nx, np.nan), "stream_flow": np.where(ok, most.ravel()[at], np.nan)}


def summarise(px: Pixels, f: int, base: np.ndarray | None, keep_empty: bool = False, up: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Fractions and per-class conditions, arrays (ny, nx, classes), from f x f pixels a cell.
    `up` is `storm.lift` at each pixel. A class absent from a cell carries the cell's mean condition."""
    rest = 1 - px.water - px.bank
    share = np.stack([px.water, px.bank] + [np.where(px.kind == k, rest, 0) for k in range(2, len(CLASSES))])
    frac = np.stack([blocks(s, f).mean(-1) for s in share], -1)
    frac /= frac.sum(-1, keepdims=True)
    out = {"site_fraction": frac}

    def per_class(v):
        cell = block_mean(v, f)
        ok = np.isfinite(v)
        cols = []
        for s in share:
            w = np.where(ok, s, 0)
            n = blocks(w, f).sum(-1)
            cols.append(np.where(n > 0, blocks(w * np.where(ok, v, 0), f).sum(-1) / np.maximum(n, 1e-12), cell))
        return np.stack(cols, -1)

    depth = per_class(soil_depth(px.slope))
    for k, c in enumerate(CLASSES):
        if c["soil_depth"] is not None:
            depth[..., k] = c["soil_depth"]
    out["soil_depth"] = depth
    wet = per_class(px.wetness)
    for k in (WATER, BANK):  # a bank stands above the channel whose drained area its pixels carry
        wet[..., k] = CLASSES[k]["wetness"]
    out["wetness"] = wet
    out["height_over_stream"] = per_class(px.height)
    n = blocks(px.bank, f).sum(-1)
    out["height_over_stream"][..., BANK] = np.where(n > 0, blocks(px.bank * px.bank_height, f).sum(-1) / np.maximum(n, 1e-12),
                                                    out["height_over_stream"][..., BANK])
    out["wetness_rescaled"] = np.where(np.isin(np.arange(len(CLASSES)), (WATER, BANK)), wet, wet * P["wetness_rescale"])
    if base is not None and (keep_empty or np.isfinite(base).any()):
        out["base_status"] = per_class(base)
    if up is not None:
        out["hill_lift"] = per_class(up)
    return out


def to_tile(h: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The `tile` preset: each cell is wholly its largest class, with the cell's mean conditions."""
    f = h["site_fraction"]
    one = np.eye(f.shape[-1])[f.argmax(-1)]
    out = {"site_fraction": one}
    for k, v in h.items():
        if k != "site_fraction":
            out[k] = np.repeat((f * v).sum(-1, keepdims=True), f.shape[-1], -1)
    return out


def environments(frac: np.ndarray, base: np.ndarray | None = None, min_share: float = 0.0) -> dict:
    """How many environments a block of cells holds. `effective` is exp(Shannon) of the area shares."""
    share = frac.reshape(-1, frac.shape[-1]).mean(0)
    p = share[share > 0]
    out = {
        "classes": int((share > min_share).sum()),
        "classes_over_1pct": int((share >= 0.01).sum()),
        "effective": float(np.exp(-(p * np.log(p)).sum())),
        "classes_per_cell": float((frac > min_share).sum(-1).mean()),
        "area_pct": {n: round(100 * float(s), 3) for n, s in zip(NAMES, share, strict=True)},
    }
    if base is not None:
        level = np.where(np.isfinite(base), np.floor(np.clip(base, 0, 0.999) * 5), -1).astype(int)
        k = np.broadcast_to(np.arange(frac.shape[-1]), frac.shape)
        out["class_x_base_fifths"] = len({*zip(k[frac > min_share].tolist(), level[frac > min_share].tolist(), strict=True)})
    return out
