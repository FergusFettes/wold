"""Habitat classes: fine terrain summarised to class fractions and conditions per coarse cell.

Fine pixels are shared between open water, a riverbank strip and one of the other classes, so a
strip narrower than a pixel keeps its true area. `PARAMS` holds every threshold with its source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyflwdir
from affine import Affine
from scipy import ndimage

from .grid import Grid, block_mean, blocks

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
    "bank_widths": (1.0, "prior: riverbank strip as a multiple of channel width, each side"),
    "bank_min_m": (5.0, "prior: narrowest strip, about one tree crown"),
    "bank_max_m": (30.0, "prior: widest strip"),
    "river_max_width_m": (200.0, "prior: mapped water wider than this is a lake or estuary and gets no riverbank"),
    "floodplain_min_km2": (10.0, "prior: smallest drained area with a floodplain"),
    "floodplain_b": (0.3, "pyflwdir default, after Nardi et al. 2019 (GFPLAIN): flood depth = area^b, m and km2"),
    "steep_deg": (30.0, "prior: near the angle of repose of loose debris"),
    "band_edges_m": ((2.0, 10.0, 40.0), "prior: height above the nearest stream; bands follow the idea of Swenson et al. 2019"),
    "evaporation_exponent": (2.0, "Turc 1954, Pike 1964: yearly evaporation = P / (1 + (P / PET)^n)^(1/n), PET Thornthwaite and Mather"),
    "runoff_unknown_mm": (300.0, "prior: yearly runoff where there is no climate"),
    "soil_max_m": (1.5, "prior: deepest rooted soil"),
    "soil_slope_deg": (20.0, "landsim t0 rule: depth falls as exp(-slope/20)"),
}
P = {k: v[0] for k, v in PARAMS.items()}

# The classes' own wetness is the default; per-cell wetness follows from `wetness()`.
# name, wetness, treeless, flood_days, soil_depth, scour. All priors; None means per cell.
CLASSES = [
    dict(name="water", wetness=1.0, treeless=True, flood_days=365.0, soil_depth=None, scour=0.0),
    dict(name="riverbank", wetness=0.3, treeless=False, flood_days=40.0, soil_depth=1.5, scour=0.03),
    dict(name="floodplain", wetness=0.4, treeless=False, flood_days=10.0, soil_depth=1.5, scour=0.002),
    dict(name="valley_floor", wetness=0.5, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0),
    dict(name="lower_slope", wetness=0.15, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0),
    dict(name="mid_slope", wetness=0.05, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0),
    dict(name="upper_slope", wetness=0.0, treeless=False, flood_days=0.0, soil_depth=None, scour=0.0),
    dict(name="steep", wetness=0.0, treeless=False, flood_days=0.0, soil_depth=None, scour=0.005),
]
NAMES = [c["name"] for c in CLASSES]
WATER, BANK, FLOODPLAIN, FLOOR, LOWER, MID, UPPER, STEEP = range(8)
PRESETS = ("tile", "mosaic")
NODATA = -9999.0


def slope_deg(z: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slope (degrees) and the eastward and northward gradients, central differences."""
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


def channel_width(flow_mm_km2):
    """Bankfull width (m) from the mean flow, given as yearly runoff (mm) times area (km2)."""
    return P["width_coef"] * np.sqrt(P["bankfull_x_mean"] * np.maximum(flow_mm_km2, 0) * 1e3 / 31_556_952)


def carve(z: np.ndarray, courses: np.ndarray | None) -> np.ndarray:
    return z if courses is None else np.where(courses, z - P["river_carve_m"], z)


def _flow(z: np.ndarray, res: float):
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
    flw = _flow(carve(z, courses), grid.res)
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


@dataclass
class Pixels:
    water: np.ndarray  # share of the pixel
    bank: np.ndarray  # share of the pixel
    kind: np.ndarray  # class of the rest
    slope: np.ndarray
    hand: np.ndarray
    area_km2: np.ndarray
    wetness: np.ndarray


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
    """How many pixels along a side wetness averages. It divides the cell, so the result does not depend on the box."""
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
    w = np.where(land, np.minimum(q / 1000 / 365.25 * a / (t * fall), 1.0), 1.0)
    return w.repeat(k, 0).repeat(k, 1)


@dataclass
class Routing:
    """What a pixel knows of the river basin it lies in."""

    count: np.ndarray  # pixels drained, itself included
    flow: np.ndarray  # yearly runoff drained, mm km2
    hand: np.ndarray  # height above the stream it drains to, m
    flood: np.ndarray
    channel: np.ndarray


def route(flw, z: np.ndarray, res: float, water: np.ndarray, share: np.ndarray, runoff_mm,
          dug: np.ndarray | None = None, inflow: np.ndarray | None = None, inq: np.ndarray | None = None,
          flood_rule: str = "path") -> Routing:
    """Everything that depends on the whole basin. Sums are of whole pixels, whole millimetres and
    sixteenths, so they are exact in any order."""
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
    hand = np.asarray(flw.hand(drain, zf), "float32")
    # Slopes that leave the box before meeting a channel: height above the lowest point they reach.
    lost = land & (hand == NODATA)
    if lost.any():
        outlet = zf.ravel()[np.asarray(flw.idxs_pit)]
        basin = np.asarray(flw.basins()).astype(int)
        hand[lost] = (zf - np.r_[np.float32(0), outlet][np.clip(basin, 0, len(outlet))])[lost]
    hand = np.where(land, np.maximum(hand, 0), 0).astype("float32")
    if flood_rule == "level":
        flood = flood_by_level(np.where(land, z, np.inf), channel, upa)
    else:
        flood = np.asarray(flw.floodplains(zf, uparea=np.where(land, upa, NODATA), upa_min=P["floodplain_min_km2"],
                                           b=P["floodplain_b"])) == 1
    return Routing(count, flow, hand, flood, channel)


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


def pixel_shares(z: np.ndarray, res: float, mapped: np.ndarray, rt: Routing, river: np.ndarray, wet: np.ndarray) -> Pixels:
    """Classes and strips. A pixel depends on nothing further than one kilometre away."""
    upa, channel = rt.count * (res * res / 1e6), rt.channel
    width = channel_width(rt.flow)
    half = res / 2
    bank = np.zeros(z.shape)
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
    if line.any():
        d, idx = ndimage.distance_transform_edt(~line, return_indices=True)
        w = width[tuple(idx)]
        d = d * res
        wshare = np.maximum(wshare, _overlap(d, half, 0.0, w / 2))
        bank = np.maximum(bank, _overlap(d, half, w / 2, w / 2 + strip(w)))
    bank = np.minimum(bank, 1 - wshare)

    slope = np.nan_to_num(slope_deg(z, res)[0])
    kind = FLOOR + np.digitize(rt.hand, P["band_edges_m"])
    kind = np.where(rt.flood, FLOODPLAIN, kind)
    kind = np.where(slope >= P["steep_deg"], STEEP, kind)
    return Pixels(wshare, bank, kind, slope, rt.hand, upa, wet)


def classify(z: np.ndarray, grid: Grid, water: np.ndarray, runoff_mm, rivers: Rivers | None = None,
             share: np.ndarray | None = None, dug: np.ndarray | None = None, trans: np.ndarray | None = None,
             flood_rule: str = "path", cell: int | None = None, courses: np.ndarray | None = None) -> Pixels:
    """Class shares for every fine pixel. `water` marks mapped open water; missing terrain is sea.
    `share` makes channels depend on the ground, `dug` marks channels to ignore, and `courses` mapped
    rivers for water to follow. `runoff_mm` is one number or one per pixel."""
    res, inflow, inq = grid.res, None, None
    if rivers:
        zb, inflow, inq = _burn(z, grid, rivers)
    else:
        zb = carve(z, courses)
    rt = route(_flow(zb, res), z, res, water, np.full(z.shape, 1 / P["channel_min_km2"]) if share is None else share,
               runoff_mm, dug, inflow, inq, flood_rule)
    mapped = water | ~np.isfinite(z)
    river = joined_rivers(*narrow_water(mapped, rt.channel, res))
    wet = wetness(z, res, runoff_mm, P["transmissivity_unknown"] if trans is None else trans, cell, courses,
                  None if rivers or wetness_step(cell or math.gcd(*z.shape), res) > 1 else rt.count * (res * res / 1e6))
    return pixel_shares(z, res, mapped, rt, river, wet)


def summarise(px: Pixels, f: int, base: np.ndarray | None, keep_empty: bool = False) -> dict[str, np.ndarray]:
    """Fractions and per-class conditions, arrays (ny, nx, classes), from f x f pixels a cell.
    A class absent from a cell carries the cell's mean condition."""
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
            if not s.any():
                cols.append(cell)
                continue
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
    out["wetness_rescaled"] = np.where(np.isin(np.arange(len(CLASSES)), (WATER, BANK)), wet, wet * P["wetness_rescale"])
    if base is not None and (keep_empty or np.isfinite(base).any()):
        out["base_status"] = per_class(base)
    return out


def open_sea(ny: int, nx: int) -> dict[str, np.ndarray]:
    """What `summarise` gives for cells with neither terrain nor geology."""
    one = np.zeros((1, 1))
    cell = summarise(Pixels(one + 1, one, one.astype(int) + FLOOR, one, one, one, one + 1), 1, one + np.nan, keep_empty=True)
    return {k: np.broadcast_to(v, (ny, nx, v.shape[-1])) for k, v in cell.items()}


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
