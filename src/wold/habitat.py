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
    "evapotranspiration_mm": (500.0, "prior: taken from annual precipitation to give runoff, floor 100 mm"),
    "soil_max_m": (1.5, "prior: deepest rooted soil"),
    "soil_slope_deg": (20.0, "landsim t0 rule: depth falls as exp(-slope/20)"),
}
P = {k: v[0] for k, v in PARAMS.items()}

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


def channel_width(area_km2, runoff_mm: float):
    q_mean = np.maximum(area_km2, 0) * 1e6 * runoff_mm / 1000 / 31_556_952
    return P["width_coef"] * np.sqrt(P["bankfull_x_mean"] * q_mean)


def _flow(z: np.ndarray, res: float):
    return pyflwdir.from_dem(np.where(np.isfinite(z), z, NODATA).astype("float32"), nodata=NODATA,
                             transform=Affine(res, 0, 0, 0, -res, 0), latlon=False)


@dataclass
class Rivers:
    """River courses from a wider, coarser terrain: vertices (x, y) in flow order, drained area (km2)
    and distance to the outlet (m)."""

    paths: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


def context_rivers(z: np.ndarray, grid: Grid, min_km2: float = P["river_burn_km2"]) -> Rivers:
    flw = _flow(z, grid.res)
    upa = flw.upstream_area("km2")
    on = upa >= min_km2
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
            paths.append((x, y, area[p], dist[p]))
    return Rivers(paths)


def _burn(z: np.ndarray, grid: Grid, rivers: Rivers) -> tuple[np.ndarray, np.ndarray]:
    """Lower the terrain along the context rivers, deeper towards the outlet so each course falls
    all the way, and return the area (km2) that enters the grid from outside."""
    out, inflow = z.copy(), np.zeros(z.shape)
    ny, nx = z.shape
    depth = np.zeros(z.shape)
    far = max((d.max() for *_, d in rivers.paths), default=0.0)
    for x, y, a, dist in rivers.paths:
        n = max(1, math.ceil(np.hypot(np.diff(x), np.diff(y)).max(initial=0) / grid.res * 2))
        t = np.arange((len(x) - 1) * n + 1) / n if len(x) > 1 else np.zeros(1)
        k = np.arange(len(x))
        c = np.floor((np.interp(t, k, x) - grid.xmin) / grid.res).astype(int)
        r = np.floor((grid.ymax - np.interp(t, k, y)) / grid.res).astype(int)
        area = a[np.floor(t).astype(int)]
        ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        entry = ok & ~np.r_[True, ok[:-1]]
        inflow[r[entry], c[entry]] = np.maximum(inflow[r[entry], c[entry]], area[entry])
        np.maximum.at(depth, (r[ok], c[ok]), 1000 + 0.01 * (far - np.interp(t, k, dist)[ok]))
    on = (depth > 0) & np.isfinite(z)
    out[on] = -depth[on]
    return out, np.where(np.isfinite(z), inflow, 0)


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


def classify(z: np.ndarray, grid: Grid, water: np.ndarray, runoff_mm: float, rivers: Rivers | None = None) -> Pixels:
    """Class shares for every fine pixel. `water` marks mapped open water; missing terrain is sea."""
    res, land = grid.res, np.isfinite(z)
    zb, inflow = _burn(z, grid, rivers) if rivers else (z, np.zeros(z.shape))
    flw = _flow(zb, res)
    upa = flw.accuflux(np.where(land, res * res / 1e6 + inflow, 0.0))
    upa = np.where(land, upa, 0.0)
    channel = land & (upa >= P["channel_min_km2"])
    mapped = water | ~land

    zf = np.where(land, z, NODATA).astype("float32")
    drain = channel | (water & land)
    hand = np.asarray(flw.hand(drain, zf), "float64")
    # Slopes that leave the box before meeting a channel: height above the lowest point they reach.
    lost = land & (hand == NODATA)
    if lost.any():
        outlet = z.ravel()[np.asarray(flw.idxs_pit)]
        basin = np.asarray(flw.basins()).astype(int)
        hand[lost] = (z - np.r_[0.0, outlet][np.clip(basin, 0, len(outlet))])[lost]
    hand = np.where(land, np.maximum(hand, 0), 0)
    flood = np.asarray(flw.floodplains(zf, uparea=np.where(land, upa, NODATA), upa_min=P["floodplain_min_km2"],
                                       b=P["floodplain_b"])) == 1

    width = channel_width(upa, runoff_mm)
    half = res / 2

    # Mapped rivers: open water that is narrow and carries a channel.
    r_max = P["river_max_width_m"] / 2
    pad = np.pad(mapped, 1, mode="edge")
    core = (ndimage.distance_transform_edt(pad)[1:-1, 1:-1] * res > r_max) if mapped.any() else mapped
    wide = mapped & (ndimage.distance_transform_edt(~core) * res <= r_max * 1.5) if core.any() else core
    narrow = mapped & ~wide
    near = ndimage.binary_dilation(channel, iterations=max(1, round(100 / res)))
    lab, n = ndimage.label(narrow, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[near & narrow])] = True
    keep[0] = False
    river = keep[lab]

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
    kind = FLOOR + np.digitize(hand, P["band_edges_m"])
    kind = np.where(flood, FLOODPLAIN, kind)
    kind = np.where(slope >= P["steep_deg"], STEEP, kind)
    return Pixels(wshare, bank, kind, slope, hand, upa)


def summarise(px: Pixels, f: int, base: np.ndarray | None) -> dict[str, np.ndarray]:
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
            w = np.where(ok, s, 0)
            n = blocks(w, f).sum(-1)
            cols.append(np.where(n > 0, blocks(w * np.where(ok, v, 0), f).sum(-1) / np.maximum(n, 1e-12), cell))
        return np.stack(cols, -1)

    depth = per_class(soil_depth(px.slope))
    for k, c in enumerate(CLASSES):
        if c["soil_depth"] is not None:
            depth[..., k] = c["soil_depth"]
    out["soil_depth"] = depth
    if base is not None and np.isfinite(base).any():
        out["base_status"] = per_class(base)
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
