"""Cut a box of ground into a tile store."""

from __future__ import annotations

import copy
import json
import math
import re
import shutil
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import card, habitat, licence, split, store
from .engine.storm import HILL_REACH_M, lift
from .grid import Grid, block_mean, blocks
from .settings import code
from .sources import Raw
from .sources.climate import (
    CLIMATE,
    PERIOD,
    _uk,
    beside_the_sea,
    hargreaves,
    sunny_land,
    thornthwaite,
)
from .sources.ground import (
    BEDROCK,
    CUT_SHARE,
    DAMMED,
    DEPTH,
    DEPTH_CLASS,
    DRIFT_UNITS,
    ROCK_UNITS,
    SOIL,
    SOIL_TEXTURE,
    SUBSTRATE,
    SUPERFICIAL,
    WATER,
    WATER_NEEDS,
    Ways,
    _all_links,
    _bgs,
    _lakes,
    _network,
    bare_chalk,
    base_status,
    bgs625k_units,
    cut_off,
    depth_class,
    part_till,
    river_courses,
    river_ways,
    transmissivity,
)
from .sources.terrain import ELEVATION, HOLDS_M, NATIVE_M

# Ordered source ids per variable; a later source fills cells the earlier ones leave empty.
REGIONS = {
    "britain": {"elevation": ["os_terrain50"], "water": ["os_vmd"], "substrate": ["bgs625k"],
                "climate": ["hadukgrid", "chelsa_v21"], "depth": [], "soil": ["bgs_spmm"]},
    "global": {"elevation": ["copernicus_glo30"], "water": ["hydrolakes"], "substrate": [],
               "climate": ["chelsa_v21"], "depth": [], "soil": []},
}
ADAPTERS = {"elevation": ELEVATION, "water": WATER, "substrate": SUBSTRATE, "climate": CLIMATE, "depth": DEPTH, "soil": SOIL}

STATIC = {
    "elevation": ("m", "mean of the fine terrain"),
    "slope": ("deg", "mean slope of the fine terrain, not the slope between cells"),
    "aspect": ("deg", "downslope direction of the mean gradient, clockwise from north"),
    "land_fraction": ("1", "share of the cell that is not sea or tidal water"),
    "open_water_fraction": ("1", "share of the cell under mapped inland water, under the cut's water mode"),
    "dammed_lake": ("enum", "natural lake that a dam changed, given back. Its size is surveyed about 1904, good to a quarter: lochs drawn by lot missed the mark set against today's map twice (experiments/dammed_lakes.yaml). In a raised reservoir its shore is a guess. Not for scoring lakes or water"),
    "bedrock_class": ("enum", "most common bedrock class"),
    "superficial_class": ("enum", "most common superficial deposit class"),
    "base_status": ("0-1", "0 acid to 1 calcareous; looked up on bedrock and superficial class"),
    "depth_to_bedrock": ("m", "thickness of loose material over rock"),
    "soil_depth": ("m", "1.5 exp(-slope/20 deg), no deeper than depth_to_bedrock where that is supplied"),
    "texture_first": ("enum", "topsoil texture named first for the ground the soil forms from"),
    "texture_coarsest": ("enum", "coarsest topsoil texture named for that ground"),
    "clay_named": ("0-1", "1 where clay is among the textures named"),
    "rock_unit": ("enum", "most common rock by how it carries water, `sources.ground.flows`"),
    "drift_unit": ("enum", "most common loose cover by how it carries water, `sources.ground.flows`; till is clayey where the first named topsoil is finer than sandy loam"),
    "depth_class": ("enum", "how deep the ground can be dug, as the soil parent material map has it; soil_depth does not use it"),
    "gleyed_share": ("1", "share of the soil map unit that is gley soil, kept wet long enough to lose its rust colour"),
}
CLIMATE_FIELDS = {
    "tas": ("degC", "monthly mean"),
    "pr": ("mm/month", "monthly total"),
    "pet": ("mm/month", "potential evaporation, Thornthwaite and Mather 1957, from tas and latitude; the one ForClim's drought tolerances assume"),
    "pet_hargreaves": ("mm/month", "potential evaporation of short grass, Hargreaves and Samani 1985 (FAO-56 eq. 52), from tas and dtr"),
    "pet_sun": ("mm/month", "potential evaporation of short grass, Penman-Monteith (FAO-56 eq. 6), from the Met Office's averages of warmth, daily range, sun, damp and wind; carried to land its grids leave out"),
    "dtr": ("K", "mean daily maximum less mean daily minimum"),
    "rsds": ("MJ/m2/day", "sunshine reaching a level surface, monthly mean"),
}
WATER_MODES = ("present", "natural", "wild")
FLOOD_RULES = ("path", "level")
PRIOR = {"soil_depth", "base_status", "dammed_lake"}
HABITAT = {
    "site_fraction[class]": ("1", "share of the cell in each habitat class; sums to 1"),
    "soil_depth[class]": ("m", "class mean; the bundle's value where the class sets one; no deeper than depth_to_bedrock where that is supplied"),
    "base_status[class]": ("0-1", "class mean"),
    "wetness_rescaled[class]": ("0-1", "wetness[class] times one national factor, so Britain averages what the class values give"),
    "height_over_stream[class]": ("m", "class mean height over the water of the stream each pixel drains to; for the riverbank, of the bank top; optional"),
    "hill_lift[class]": ("1", "class mean of how far the ground stands into the wind (wold.engine.storm.lift), on a 200 m grid; optional"),
    "wetness[class]": ("0-1", "class mean of the saturated share of the soil, R a / (T tan slope); fixed for water and riverbank"),
}


PARTS = {
    "part_to_hollow": ("m", "way to the nearest channel, mean of each fifth of the ground that is neither water, bank nor floodplain, slowest to drain first; nan where there is none"),
    "part_drain": ("1/m", "mean of slope over that way in each fifth"),
    "part_slope": ("1", "mean slope of each fifth, rise over run"),
}
STREAMS = {
    "stream_east": ("cells", "how far east of the cell the stream lies that it drains to: 0 with stream_south 0 if it holds one. Channels and mapped water as habitats has them; a cell by a ditch names the ditch, not the river that floods it"),
    "stream_south": ("cells", "how far south; may lie outside the box. nan where the way down meets no stream within a kilometre of the box"),
    "stream_flow": ("m3/s", "mean flow of that stream, the largest in its cell, from runoff as habitats takes it; the same for all cells that name it"),
    "next_east": ("cells", "for cells with a stream of their own: how far east the next such cell lies that this stream runs into. nan elsewhere, and where the stream ends or leaves the box and its margin of a kilometre"),
    "next_south": ("cells", "how far south the next one lies"),
}
MORE = ("units", "parts", "convergent", "valleys", "streams", "depth_class")
COASTS = ("next", "carried")
MARGIN_M, STREAMS_MARGIN_M = 1000, 5000  # fine ground about a box; the least with which its streams are the same wherever its edge lies


@dataclass(frozen=True)
class Rules:
    """Which rules a cut follows. The defaults are today's; what each name means is in `wold cut -h`."""

    water: str = "present"
    floodplain: str = "path"
    heights: str = "water"
    follow: str = "arrows"
    beds: str = "even"
    parts: bool = False  # each cell's free ground in fifths by its drainage, `habitat.fifths`
    streams: bool = False  # which cell's stream each cell drains to, `habitat.cell_streams`
    valleys: bool = False  # look for valley bottoms near area peaks
    convergent: bool = False  # require a peak in drained area for an inferred channel

    width_rule: str = "hey"

    def __post_init__(self):
        for name, value, known in (("water mode", self.water, WATER_MODES), ("floodplain rule", self.floodplain, FLOOD_RULES), ("heights", self.heights, habitat.HEIGHTS),
                                   ("follow", self.follow, habitat.FOLLOW), ("beds", self.beds, habitat.BEDS), ("width rule", self.width_rule, habitat.WIDTH_RULES)):  # fmt: skip
            if value not in known:
                raise ValueError(f"unknown {name} {value!r}; choose from {known}")


class Box(NamedTuple):
    """What is cut: cells of `grid`, `f` pixels of `fine` to a cell, with `halo` cells of margin; its sources; and mm of runoff a year by cell, margin too."""

    grid: Grid
    fine: Grid
    f: int
    halo: int
    plan: dict
    terrain: str
    runoff: np.ndarray


class Parts(NamedTuple):
    """How a cut split by basin is worked."""

    scratch: str | Path
    group_px: int
    block: int


def plan_sources(grid: Grid, region: str | None, use: dict[str, list[str]] | None) -> tuple[str, dict]:
    """The region's name, and which sources each kind of map comes from, first choice first; `use` overrides the region's own."""
    region = region or ("britain" if grid.crs == "EPSG:27700" else "global")
    plan = {k: list(v) for k, v in REGIONS[region].items()} | (use or {})
    for var, ids in plan.items():
        if var not in ADAPTERS:
            raise ValueError(f"unknown variable {var!r}; choose from {sorted(ADAPTERS)}")
        for s in ids:
            if s not in ADAPTERS[var]:
                raise ValueError(f"{s!r} does not supply {var}; choose from {sorted(ADAPTERS[var])}")
    return region, plan


def _first(layers: list[tuple[str, np.ndarray]], shape) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Fill in source order. Returns the values and which cells each source supplied."""
    out, by = np.full(shape, np.nan), {}
    for sid, a in layers:
        take = ~np.isfinite(out) & np.isfinite(a)
        out[take] = a[take]
        by[sid] = take
    return out, by


def _mode(a: np.ndarray, f: int) -> np.ndarray:
    b = blocks(np.nan_to_num(a, nan=-1).astype(int), f)
    n = np.stack([(b == k).sum(-1) for k in range(max(b.max(), 0) + 1)], -1)
    return np.where(n.sum(-1) > 0, n.argmax(-1), np.nan)


def ground_block(raw: Raw, g: Grid, plan: dict, water: str = "present", units: bool = False, depths: bool = False, coast: str = "next", sun: bool = False) -> tuple[dict, dict]:
    """Static and climate fields for one block, and the cells each source filled."""
    out, by = {}, {}
    f = max(1, round(g.res / NATIVE_M[plan["elevation"][0]]))
    pad = g.refine(f, pad_cells=1)
    z, zby = _first([(s, ELEVATION[s](raw, pad)) for s in plan["elevation"]], pad.shape)
    core = (slice(f, -f), slice(f, -f))
    slope, east, north = habitat.slope_deg(z, pad.res)
    mask = WATER[plan["water"][0]][water](raw, g.refine(f)) if plan["water"] else {}
    tidal = mask.get("tidal", np.zeros((g.shape[0] * f, g.shape[1] * f), bool))
    out["elevation"] = block_mean(z[core], f)
    out["slope"] = block_mean(slope[core], f)
    e, n = block_mean(east[core], f), block_mean(north[core], f)
    out["aspect"] = np.where(np.hypot(e, n) > 1e-6, np.degrees(np.arctan2(-e, -n)) % 360, np.nan)
    out["land_fraction"] = blocks((np.isfinite(z[core]) & ~tidal).astype(float), f).mean(-1)
    elev = {s: blocks(a[core].astype(float), f).max(-1) > 0 for s, a in zby.items()}
    by |= {k: elev for k in ("elevation", "slope", "aspect")}
    by["land_fraction"] = elev | ({plan["water"][0]: tidal.any() & np.ones(g.shape, bool)} if plan["water"] else {})
    if "inland" in mask:
        out["open_water_fraction"] = blocks((mask["inland"] & ~tidal).astype(float), f).mean(-1)
        by["open_water_fraction"] = {plan["water"][0]: np.ones(g.shape, bool)}

    if "dammed_lake" in mask:
        out["dammed_lake"] = blocks(mask["dammed_lake"], f).max(-1).astype(float)
        by["dammed_lake"] = {"lochs_1910": np.ones(g.shape, bool)}

    if plan["substrate"]:
        fs = max(1, math.ceil(g.res / 200))
        sid = plan["substrate"][0]
        s = SUBSTRATE[sid](raw, g.refine(fs))
        out["bedrock_class"], out["superficial_class"] = _mode(s["bedrock_class"], fs), _mode(s["superficial_class"], fs)
        out["base_status"] = block_mean(s["base_status"], fs)
        by |= {k: {sid: np.isfinite(out[k])} for k in ("bedrock_class", "superficial_class", "base_status")}

    out["soil_depth"], by["soil_depth"] = block_mean(habitat.soil_depth(slope[core]), f), dict(elev)
    if plan["depth"]:
        d, dby = _first([(s, DEPTH[s](raw, g)) for s in plan["depth"]], g.shape)
        out["depth_to_bedrock"], by["depth_to_bedrock"] = d, dby
        out["soil_depth"] = np.fmin(out["soil_depth"], np.where(np.isfinite(out["soil_depth"]), d, np.nan))
        by["soil_depth"] |= dby

    for sid in plan.get("soil", []):
        for k, v in SOIL[sid](raw, g).items():
            out[k], by[k] = v, {sid: np.isfinite(v)}
    if units:
        if plan["substrate"] != ["bgs625k"] or "bgs_spmm" not in plan.get("soil", []):
            raise ValueError("rock and drift units need the British maps bgs625k and bgs_spmm")
        u = {k: _mode(v, fs) for k, v in bgs625k_units(raw, g.refine(fs)).items()}
        on = np.isfinite(u["drift_unit"])
        till = on & (u["drift_unit"] == DRIFT_UNITS.index("till"))
        out["rock_unit"] = u["rock_unit"]
        out["drift_unit"] = part_till(u["drift_unit"], out["texture_first"])
        by["rock_unit"], by["drift_unit"] = {"bgs625k": np.isfinite(u["rock_unit"])}, {"bgs625k": on, "bgs_spmm": till}

    if depths:
        if "bgs_spmm" not in plan.get("soil", []):
            raise ValueError("depth_class needs the British map bgs_spmm")
        out["depth_class"] = depth_class(raw, g)
        by["depth_class"] = {"bgs_spmm": np.isfinite(out["depth_class"])}

    clim, cby = climate_fields(raw, g, plan, (np.nan_to_num(out["land_fraction"]) > 0, out["elevation"]) if coast == "carried" else None)
    if sun:
        if plan["climate"][:1] != ["hadukgrid"]:
            raise ValueError("evaporation by the sun needs the Met Office's grids of sun, damp and wind, which end at the United Kingdom")
        clim["pet_sun"], cby["pet_sun"] = _by_sun(raw, g, out["elevation"], out["land_fraction"])
    return out | clim, by | cby


def _by_sun(raw: Raw, g: Grid, elevation: np.ndarray, land_fraction: np.ndarray, heights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    out, _ = sunny_land(raw, g, np.nan_to_num(elevation.astype(float)), np.nan_to_num(land_fraction) > 0, heights)
    return out, {s: np.isfinite(out).all(-1) for s in ("hadukgrid", "os_terrain50")}


def climate_fields(raw: Raw, g: Grid, plan: dict, carry: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[dict, dict]:
    """Monthly climate on a grid, by the sources of `plan`, with evaporation worked out from it; and which source gave each cell.
    `carry`: cells of land, and heights. Those of them that HadUK-Grid leaves out take warmth and rain from its nearest squares, not from the next source."""
    out, by = {}, {}
    clim = {s: CLIMATE[s](raw, g) for s in plan["climate"]}
    for v in ("tas", "pr", "dtr", "rsds"):
        have = [(s, c[v]) for s, c in clim.items() if v in c]
        if have:
            out[v], cby = _first(have, (*g.shape, 12))
            by[v] = {s: m.any(-1) for s, m in cby.items()}
    if carry is not None:
        lost = carry[0] & ~(by["tas"]["hadukgrid"] & by["pr"]["hadukgrid"])
        if lost.any():
            for v, a in beside_the_sea(raw, g, lost, carry[1]).items():
                out[v][lost] = a
                by[v] = {s: m | lost if s == "hadukgrid" else m & ~lost for s, m in by[v].items()}
    lat = g.latitudes()
    out["pet"], by["pet"] = thornthwaite(out["tas"], lat), {k: v.copy() for k, v in by["tas"].items()}
    out["pet_hargreaves"], by["pet_hargreaves"] = hargreaves(out["tas"], out["dtr"], lat), {k: v.copy() for k, v in by["dtr"].items()}
    return out, by


def _pixel_grid(grid: Grid, terrain: str, margin: float = MARGIN_M) -> tuple[Grid, int, int]:
    """The fine grid, `margin` m wider than the box on each side, its pixels per cell and its margin in cells."""
    f = round(grid.res / NATIVE_M[terrain])
    if f < 2:
        raise ValueError(f"{terrain} is too coarse to divide a {grid.res} m cell")
    halo, w = math.ceil(margin / grid.res), habitat.P["wetness_pixel_m"]
    if grid.res < w:  # such cells share squares of that size, on the national grid
        n = w * f / grid.res
        if abs(n - round(n)) > 1e-9 or halo * grid.res % w:
            raise ValueError(f"cells of {grid.res:g} m on {terrain} do not share squares of {w:g} m evenly; try 25 m")
        if any(v % w for v in grid.bounds):
            raise ValueError(f"cells under {w:g} m share their wetness: give a box with its edges on whole {w:g} m")
    return grid.refine(f, pad_cells=halo), f, halo


def _over(terrain: str, fine: Grid) -> int:
    """Pixels to either side over which steepness is measured, so that a class means the same whatever the cell."""
    return max(1, round(HOLDS_M.get(terrain, fine.res) / fine.res))


def _inputs(raw: Raw, fine: Grid, plan: dict, terrain: str, water_mode: str) -> dict:
    """Pixel layers that come straight from the sources."""
    z = ELEVATION[terrain](raw, fine).astype("float32").astype("float64")
    mask = WATER[plan["water"][0]][water_mode](raw, fine) if plan["water"] else {}
    ground = SUBSTRATE[plan["substrate"][0]](raw, fine) if plan["substrate"] else None
    tidal = mask.get("tidal", np.zeros(fine.shape, bool))
    return {"z": z, "water": tidal | mask.get("inland", tidal), "dug": mask.get("dug", np.zeros(fine.shape, bool)),
            "course": river_courses(raw, fine) if plan["water"] == ["os_vmd"] else np.zeros(fine.shape, bool),
            "ground": ground, "removed": {k: v for k, v in mask.items() if k.startswith("removed_")}}


LIFT_M = 200.0


def hill_lift(raw: Raw, grid: Grid) -> np.ndarray | None:
    """`storm.lift` on LIFT_M squares over a British box, sea and gaps at 0 m; None elsewhere, where the storm winds are not known."""
    if grid.crs != "EPSG:27700":
        return None
    pad = math.ceil(HILL_REACH_M / LIFT_M) * LIFT_M
    x0, y0, x1, y1 = (math.floor(grid.xmin / LIFT_M) * LIFT_M, math.floor(grid.ymin / LIFT_M) * LIFT_M, math.ceil(grid.xmax / LIFT_M) * LIFT_M, math.ceil(grid.ymax / LIFT_M) * LIFT_M)
    wide = Grid(grid.crs, LIFT_M, x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    z, step = np.zeros(wide.shape), round(100_000 / LIFT_M)  # read in squares: the 50 m map of a country does not fit in memory
    for r in range(0, z.shape[0], step):
        for c in range(0, z.shape[1], step):
            r1, c1 = min(r + step, z.shape[0]), min(c + step, z.shape[1])
            part = Grid(grid.crs, LIFT_M, wide.xmin + c * LIFT_M, wide.ymax - r1 * LIFT_M, wide.xmin + c1 * LIFT_M, wide.ymax - r * LIFT_M)
            z[r:r1, c:c1] = np.nan_to_num(ELEVATION["os_terrain50"](raw, part))
    up = lift(z, LIFT_M)
    n = round(pad / LIFT_M)
    return up[n:-n, n:-n]


def _on_pixels(up: np.ndarray | None, grid: Grid, f: int, rows=slice(None), cols=slice(None)) -> np.ndarray | None:
    """`hill_lift(grid)` at each pixel, f to a cell, of the cells in `rows` and `cols`."""
    if up is None:
        return None
    res = grid.res / f
    left, top = math.floor(grid.xmin / LIFT_M) * LIFT_M, math.ceil(grid.ymax / LIFT_M) * LIFT_M
    y, x = (np.arange(n)[s].repeat(f) * f + np.tile(np.arange(f), len(range(n)[s])) + 0.5 for n, s in zip(grid.shape, (rows, cols), strict=True))
    r, c = ((top - grid.ymax + y * res) // LIFT_M).astype(int), ((grid.xmin - left + x * res) // LIFT_M).astype(int)
    return up[np.ix_(r, c)]


def _share(ground: dict | None, shape) -> np.ndarray:
    return habitat.channel_share(np.zeros(shape, bool) if ground is None else bare_chalk(ground))


def habitats(raw: Raw, grid: Grid, plan: dict, preset: str, terrain: str | None = None, context: Grid | None = None,
             runoff: np.ndarray | None = None, water_mode: str = "present", flood_rule: str = "path",
             scratch=None, group_px: int = split.GROUP_PX, block: int = 128, heights: str = "water",
             follow: str = "arrows", beds: str = "even", bands=(), parts: bool = False, streams: bool = False, margin: float = MARGIN_M, convergent: bool = False, valleys: bool = False, width_rule: str = "hey") -> tuple[dict, dict]:
    """Habitat fields for a box, and diagnostics. Terrain is read `margin` m past the box.
    `context` is a wider box whose OS Terrain 50 rivers carry in the water that drains from outside.
    `runoff` is mm a year per cell; the margin takes the edge's, unless it covers the margin too. `scratch` is a directory: with it, basins are routed in turn,
    and `bands`, northings, part the box so that each band is cut by itself: less memory and scratch."""
    terrain = terrain or plan["elevation"][0]
    fine, f, halo = _pixel_grid(grid, terrain, margin)
    if runoff is None:
        runoff = np.full(grid.shape, habitat.P["runoff_unknown_mm"])
    if runoff.shape == grid.shape:
        runoff = np.pad(runoff, halo, mode="edge")
    rules, box = Rules(water_mode, flood_rule, heights, follow, beds, parts=parts, streams=streams, convergent=convergent, valleys=valleys, width_rule=width_rule), Box(grid, fine, f, halo, plan, terrain, runoff)
    up = hill_lift(raw, grid)
    if scratch is None:
        h, tally = _whole(raw, box, rules, _on_pixels(up, grid, f), context)
    else:
        if grid.res < habitat.P["wetness_pixel_m"]:
            raise ValueError("a cut split by basin takes cells of 50 m or more")
        if streams:
            raise ValueError("a cut split by basin does not name streams")
        if context is not None or flood_rule != "path":
            raise ValueError("a cut split by basin takes no context box and only the path floodplain rule")
        how = Parts(scratch, group_px, block)
        h, tally = _in_bands(raw, box, rules, how, bands) if bands else _by_basin(raw, box, rules, how, up)
    ha, n = fine.res**2 / 1e4, grid.shape[0] * grid.shape[1] * f * f
    diag = {"terrain": terrain, "pixel_m": fine.res, "runoff_mm": round(float(runoff.mean()), 1),
            "missing_terrain": tally["missing"] / n, "largest_catchment_km2": tally["largest"],
            "mapped_water_ha": {k: round(v * ha, 1) for k, v in tally["water"].items()}}
    if plan["water"] == ["os_vmd"]:
        lost, name = cut_off(raw, grid, (context or fine).bounds)
        n_lost = int((lost > CUT_SHARE).sum())
        diag["cut_off_rivers"] = {"cells": n_lost, "largest": name, "largest_share_lost": round(float(np.nanmax(lost)), 3) if np.isfinite(lost).any() else 0.0}
        if n_lost:
            warnings.warn(f"{n_lost} of {lost.size} cells hold a river cut off from more than {CUT_SHARE:.0%} of its channels upstream (largest: {name}). "
                          "It comes out too small. Give a wider box with --context.", stacklevel=2)
    fifths = {k: h.pop(k) for k in (*PARTS, *STREAMS) if k in h}
    mosaic = habitat.environments(h["site_fraction"], h.get("base_status"))
    if preset == "tile":
        h = habitat.to_tile(h)
        diag["environments_mosaic"] = mosaic
    diag["environments"] = habitat.environments(h["site_fraction"], h.get("base_status"))
    return h | fifths, diag


def _tally(z, area, water, removed) -> dict:
    return {"missing": int((~np.isfinite(z)).sum()), "largest": float(area.max()),
            "water": {"kept": int(water.sum())} | {k: int(v.sum()) for k, v in removed.items()}}


def _ways(raw, grid, z, plan, follow) -> Ways | None:
    return river_ways(raw, grid, z) if follow == "arrows" and plan["water"] == ["os_vmd"] else None


def _pixels(raw: Raw, box: Box, rules: Rules, context: Grid | None):
    """Classified pixels without the margin, the raw layers they came from and the window that drops the margin."""
    _, fine, f, halo, plan, terrain, runoff = box
    i = _inputs(raw, fine, plan, terrain, rules.water)
    ground, rivers = i["ground"], None
    if context is not None:
        c = Grid(context.crs, 50, *context.bounds)
        chalk = _share(SUBSTRATE[plan["substrate"][0]](raw, c) if plan["substrate"] else None, c.shape)
        cells = Grid(context.crs, 1000, *context.bounds)
        clim, _ = climate_fields(raw, cells, plan)
        wide = habitat.runoff(clim["pr"], clim["pet"]).repeat(20, 0).repeat(20, 1)
        wide_z = ELEVATION["os_terrain50"](raw, c)
        rivers = habitat.context_rivers(wide_z, c, chalk, river_ways(raw, c, wide_z) if rules.follow == "arrows" else river_courses(raw, c), wide)
    px = habitat.classify(
        i["z"], fine, i["water"], runoff.repeat(f, 0).repeat(f, 1), rivers, share=_share(ground, fine.shape), dug=i["dug"],
        trans=transmissivity(ground) if ground else None, flood_rule=rules.floodplain, cell=f, courses=i["course"], heights=rules.heights,
        ways=None if rivers else _ways(raw, fine, i["z"], plan, rules.follow), beds=rules.beds, over=_over(terrain, fine), streams=rules.streams, width_rule=rules.width_rule)
    core = (slice(halo * f, -halo * f),) * 2
    fifths = {}
    if rules.parts:
        channel = habitat.hollows(i["z"], i["water"], _natural(i), px.area_km2, fine.res, convergent=rules.convergent, valleys=rules.valleys)
        fifths = {k: v[halo:-halo, halo:-halo] for k, v in habitat.fifths(i["z"], habitat.free_share(px), channel, fine.res, f).items()}
    if rules.streams:
        fifths |= {k: v[halo:-halo, halo:-halo] for k, v in habitat.cell_streams(px.meets, px.flow, px.down, f).items()}
    px = habitat.Pixels(**{k: v[core] for k, v in vars(px).items() if v is not None})
    return px, i, core, fifths


def _natural(i) -> np.ndarray:
    """Pixels of mapped rivers that the water mode does not take for dug."""
    return i["course"] & ~i["dug"]


def _whole(raw: Raw, box: Box, rules: Rules, up: np.ndarray | None, context: Grid | None) -> tuple[dict, dict]:
    px, i, core, fifths = _pixels(raw, box, rules, context)
    ground = i["ground"]
    h = habitat.summarise(px, box.f, ground["base_status"][core] if ground else None, up=up)
    return h | fifths, _tally(i["z"][core], px.area_km2, i["water"][core], {k: v[core] for k, v in i["removed"].items()})


BAND_REACH_M = 100_000.0


def _in_bands(raw: Raw, box: Box, rules: Rules, how: Parts, bands: Sequence[float]) -> tuple[dict, dict]:
    """`_by_basin` on each band with BAND_REACH_M more on either side, which must hold the whole basin of every river in the band."""
    grid = box.grid
    edge = [0, *(round((grid.ymax - y) / grid.res) for y in sorted(bands, reverse=True)), grid.shape[0]]
    reach, out, tally = round(BAND_REACH_M / grid.res), {}, {"missing": 0, "largest": 0.0, "water": {}}
    rows = lambda a, b: Grid(grid.crs, grid.res, grid.xmin, grid.ymax - b * grid.res, grid.xmax, grid.ymax - a * grid.res)  # noqa: E731
    parts = [(a, b, max(a - reach, 0), min(b + reach, grid.shape[0])) for a, b in pairwise(edge)]
    if box.plan["water"] == ["os_vmd"]:
        for a, b, p, q in parts:
            lost, name = cut_off(raw, rows(a, b), rows(p, q).bounds)
            if (np.nan_to_num(lost - cut_off(raw, rows(a, b), grid.bounds)[0]) > CUT_SHARE).any():
                raise ValueError(f"the band from {rows(a, b).ymin:.0f} to {rows(a, b).ymax:.0f} does not hold the whole of its rivers (largest: {name}). Part the box elsewhere")
    for a, b, p, q in parts:
        g = rows(p, q)
        fine, f, _ = _pixel_grid(g, box.terrain)
        part = box._replace(grid=g, fine=fine, f=f, runoff=box.runoff[p : q + 2 * box.halo])
        h, t = _by_basin(raw, part, rules, how, hill_lift(raw, g), keep=(a - p, b - p))
        for k, v in h.items():
            out.setdefault(k, np.full((*grid.shape, v.shape[-1]), np.nan))[a:b] = v[a - p:b - p]
        tally["missing"] += t["missing"]
        tally["largest"] = max(tally["largest"], t["largest"])
        for k, v in t["water"].items():
            tally["water"][k] = tally["water"].get(k, 0) + v
    return out, tally


def _block_fifths(px, free: np.ndarray, top: int, left: int, res: float, f: int, rules: Rules) -> dict[str, np.ndarray]:
    """`habitat.fifths` of a block whose first pixel is (top, left), with channels looked for as far round it as ways count."""
    # A valley needs two neighbours for curvature, or the search radius
    # plus one neighbour to check the routed peak.
    extra = max(2, math.floor(habitat.P["valley_search_m"] / res) + 1) if rules.valleys else 1
    far = math.ceil((habitat.P["hollow_far_m"] / res + extra) / f) * f
    a, b = max(top - far, 0), max(left - far, 0)
    w = slice(a, top + free.shape[0] + far), slice(b, left + free.shape[1] + far)
    z = np.asarray(px.z[w], "float64")
    channel = habitat.hollows(z, np.asarray(px.water[w]), np.asarray(px.course[w]) & ~np.asarray(px.dug[w]), split.routing(px, w).count * (res * res / 1e6), res, convergent=rules.convergent, valleys=rules.valleys)
    r, c, whole = (top - a) // f, (left - b) // f, np.zeros(z.shape)
    whole[top - a : top - a + free.shape[0], left - b : left - b + free.shape[1]] = free
    on = slice(r, r + free.shape[0] // f), slice(c, c + free.shape[1] // f)
    return {k: v[on] for k, v in habitat.fifths(z, whole, channel, res, f).items()}


def _by_basin(raw: Raw, box: Box, rules: Rules, how: Parts, up: np.ndarray | None, keep: tuple[int, int] | None = None) -> tuple[dict, dict]:
    """`keep`: the first and last row of cells to work out, if not all."""
    (grid, fine, f, halo, plan, terrain, runoff), (scratch, group_px, block) = box, how
    ny, nx = fine.shape
    res, geology = fine.res, bool(plan["substrate"])
    top, end = keep or (0, grid.shape[0])
    tally = {"missing": 0, "largest": 0.0, "water": {"kept": 0}}
    say = split.stages()
    with split.scratch(Path(scratch)) as d:
        px = split.Layers(d, fine.shape)
        px.new("z", "float32")
        for k in ("water", "dug", "course"):
            px.new(k, bool)
        for k in ("bedrock", "superficial"):  # 255 is off the map
            px.new(k, "uint8")[:] = 255
        k_wet = habitat.wetness_step(f, res)
        if k_wet > 1:  # wetness averages the terrain first, and then needs its own whole-area drainage
            wet_z, wet_course = np.full((ny // k_wet, nx // k_wet), np.nan), np.zeros((ny // k_wet, nx // k_wet), bool)
        for core, _, _ in split.squares(fine.shape, block * f):
            r, c = core
            g = object.__new__(Grid)
            for k, v in dict(crs=fine.crs, res=res, xmin=fine.xmin + c.start * res, xmax=fine.xmin + c.stop * res,
                             ymin=fine.ymax - r.stop * res, ymax=fine.ymax - r.start * res).items():
                object.__setattr__(g, k, v)
            i = _inputs(raw, g, plan, terrain, rules.water)
            for k in ("z", "water", "dug", "course"):
                getattr(px, k)[core] = i[k]
            if geology:
                for k in ("bedrock", "superficial"):
                    px_k = i["ground"][f"{k}_class"]
                    getattr(px, k)[core] = np.where(np.isfinite(px_k), px_k, 255)
            m = halo * f
            y, x = np.arange(r.start, r.stop), np.arange(c.start, c.stop)
            inside = np.ix_((y >= m + top * f) & (y < m + end * f), (x >= m) & (x < nx - m))
            if k_wet > 1:
                wr, wc = (slice(s.start // k_wet, s.stop // k_wet) for s in core)
                wet_z[wr, wc] = block_mean(i["z"], k_wet)
                wet_course[wr, wc] = blocks(i["course"], k_wet).any(-1)
            for k, v in i["removed"].items():
                tally["water"][k] = tally["water"].get(k, 0) + int(v[inside].sum())
            px.release()

        def ground(w):
            if not geology:
                return None
            b, s = np.asarray(px.bedrock[w]), np.asarray(px.superficial[w])
            off = b == 255
            b, s = np.where(off, 0, b), np.where(off, 0, s)
            return {k: np.where(off, np.nan, v) for k, v in (
                ("bedrock_class", b), ("superficial_class", s), ("base_status", base_status(b, s)))}

        if (ways := _ways(raw, fine, np.asarray(px.z), plan, rules.follow)) is not None:
            px.new("level", "float32")[:], px.new("to", "uint8")[:] = ways
            del ways
        for cached in (_uk, _bgs, _lakes, _all_links, _network):  # routing needs the memory
            cached.cache_clear()
        say("source layers")
        over = _over(terrain, fine)
        split.pixels(px, fine, runoff, f, lambda w: _share(ground(w), px.z[w].shape), group_px, say, rules.beds, over=over, width_rule=rules.width_rule)
        wet_area = habitat.drained_km2(wet_z, res * k_wet, wet_course) if k_wet > 1 else None
        out = {}
        for r in range(top, end, block):
            for c in range(0, grid.shape[1], block):
                r1, c1 = min(r + block, end), min(c + block, grid.shape[1])
                # One halo of real pixels round the block; the box's own halo makes it always exist.
                w = slice(r * f, (r1 + 2 * halo) * f), slice(c * f, (c1 + 2 * halo) * f)
                z, gr = np.asarray(px.z[w], "float64"), ground(w)
                water, rt = np.asarray(px.water[w]), split.routing(px, w)
                q = runoff[r:r1 + 2 * halo, c:c1 + 2 * halo].repeat(f, 0).repeat(f, 1)
                wet = habitat.wetness(z, res, q, transmissivity(gr) if gr else habitat.P["transmissivity_unknown"], f,
                                      area_km2=rt.count * (res * res / 1e6) if wet_area is None else
                                      wet_area[tuple(slice(s.start // k_wet, s.stop // k_wet) for s in w)])
                p = habitat.pixel_shares(z, res, water | ~np.isfinite(z), rt, np.asarray(px.river[w]), wet, rules.heights, over, width_rule=rules.width_rule)
                core = (slice(halo * f, -halo * f),) * 2
                p = habitat.Pixels(**{k: v[core] for k, v in vars(p).items() if v is not None})
                free = habitat.free_share(p) if rules.parts else None
                h = habitat.summarise(p, f, gr["base_status"][core] if gr else None, geology, _on_pixels(up, grid, f, slice(r, r1), slice(c, c1)))
                if rules.parts:
                    h |= _block_fifths(px, free, (r + halo) * f, (c + halo) * f, res, f, rules)
                for k, v in h.items():
                    out.setdefault(k, np.full((*grid.shape, v.shape[-1]), np.nan))[r:r1, c:c1] = v
                t = _tally(z[core], p.area_km2, water[core], {})
                tally["missing"] += t["missing"]
                tally["largest"] = max(tally["largest"], t["largest"])
                tally["water"]["kept"] += t["water"]["kept"]
                del z, gr, water, rt, q, wet, p, h
                px.release()
        say("classes")
    if "base_status" in out and not np.isfinite(out["base_status"]).any():
        del out["base_status"]
    return out, tally


def _windows(grid: Grid, block: int):
    """Blocks on the parent lattice, clipped to the box, so cuts of one lattice share block edges."""
    lat = grid.lattice
    ny, nx = grid.shape
    for r in range(lat["y0"] // block, (lat["y0"] + ny - 1) // block + 1):
        for c in range(lat["x0"] // block, (lat["x0"] + nx - 1) // block + 1):
            r0, r1 = max(r * block - lat["y0"], 0), min((r + 1) * block - lat["y0"], ny)
            c0, c1 = max(c * block - lat["x0"], 0), min((c + 1) * block - lat["x0"], nx)
            yield r, c, slice(r0, r1), slice(c0, c1), Grid(
                grid.crs, grid.res, grid.xmin + c0 * grid.res, grid.ymax - r1 * grid.res,
                grid.xmin + c1 * grid.res, grid.ymax - r0 * grid.res)


def recut(was: str | Path, out: str | Path, raw: Raw | None = None, profile: str = "open", scratch: str | Path | None = None, overwrite: bool = False) -> tuple[dict, list[str]]:
    """Cut the box of the store `was` again, as its manifest says it was cut, with the code of today. Returns the new manifest and what differs from the old: raw files, then blocks."""
    old = store.load_manifest(was, profile)
    if "call" not in old:
        raise ValueError(f"{was} was cut before stores kept their settings")
    how = {"sun": False} | old["call"]  # a store from before the sun was laid has none
    if not how.pop("by_basin"):
        scratch = None
    elif scratch is None:
        raise ValueError("this store was cut basin by basin: name a scratch folder")
    if c := how["context"]:
        how["context"] = Grid(c["crs"], c["res"], *c["bounds"])
    new = cut(Grid(old["crs"], old["res"], *old["bounds"]), profile, out, raw, scratch=scratch, overwrite=overwrite, **how)
    files = lambda m: {f"{s}/{f}": v.get("sha256") for s, x in m["sources"].items() for f, v in x["files"].items()}  # noqa: E731
    blocks = lambda m: {b["path"]: b["sha256"] for b in m["blocks"]}  # noqa: E731
    return new, [k for of in (files, blocks) for a, b in [(of(old), of(new))] for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]


def with_sun(was: str | Path, out: str | Path, raw: Raw | None = None, profile: str = "open") -> dict:
    """The store `was` again as `out`, every block of it as it is, with `pet_sun` beside its `pet`. Returns the new manifest. For British stores."""
    was, out = Path(was) / profile, Path(out) / profile
    m = copy.deepcopy(store.load_manifest(was.parent, profile))  # the one read is kept for others
    if out.exists():
        raise FileExistsError(f"{out} is there already; give a new name")
    if m["region"] != "britain" or m["crs"] != "EPSG:27700":
        raise ValueError("evaporation by the sun needs the Met Office's grids of sun, damp and wind, which end at the United Kingdom")
    if "pet_sun" in m["fields"]:
        raise ValueError(f"{was} has evaporation by the sun already")
    raw = raw or Raw.default()
    f, g = store.fetch(m["bounds"], profile, was.parent).fields, Grid(m["crs"], m["res"], *m["bounds"])
    raw.used.clear()
    whole = tuple(m["bounds"]) == (0, 0, 660_000, 1_230_000) and m["res"] == 1000
    a, by = _by_sun(raw, g, f["elevation"], f["land_fraction"], f["elevation"] if whole else None)
    land = f["land_fraction"] >= 0.5
    ok = np.isfinite(a).all(-1)
    units, note = CLIMATE_FIELDS["pet_sun"]
    m["fields"]["pet_sun"] = {"group": "sun", "units": units, "status": "present" if ok[land].all() else "partial", "land_coverage": round(float(ok[land].mean()), 6), "land_cells_missing": int((land & ~ok).sum()),
                              "blocks_with_gaps": [], "sources": {s: round(float(v.mean()), 6) for s, v in by.items()}, "note": note, "period": [PERIOD["hadukgrid"]]}  # fmt: skip
    m["groups"]["sun"] = [{"field": "pet_sun", "index": k} for k in range(12)]
    for s in by:
        v = raw.registry[s]
        entry = m["sources"].setdefault(s, {"title": v["title"], "version": v["version"], "licence": v["licence"], "notes": v.get("notes", ""), "files": {}})
        entry["files"] = entry["files"] | raw.used.get(s, {})
    m["code"] = {"before": m.get("code"), "sun": code()}
    with store.replacing(out) as new:
        shutil.copytree(was, new, dirs_exist_ok=True)
        for p in (new, *new.iterdir()):  # the old store may be kept from being written to
            p.chmod(p.stat().st_mode | 0o200)
        there = {(b["row"], b["col"]) for b in m["blocks"]}
        for r, c, rs, cs, block in _windows(g, m["block_cells"]):
            if (r, c) in there:
                m["blocks"].append(store.write_block(new, "sun", r, c, block, [(f"pet_sun.{k}", a[rs, cs, k]) for k in range(12)]))
        report = (new / "LICENCE.md").read_text()
        for s in by:
            report = re.sub(rf"(\(`{s}`\) \|[^|]*\|[^|]*\| )", r"\1pet_sun, ", report)
        (new / "LICENCE.md").write_text(report)
        (new / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
        card.write(new)
    return m


def cut(grid: Grid, profile: str, out: str | Path, raw: Raw | None = None, region: str | None = None,
        use: dict[str, list[str]] | None = None, habitat_preset: str | None = None, terrain: str | None = None,
        context: Grid | None = None, block: int = 256, overwrite: bool = False, water: str = "present",
        floodplain: str = "path", scratch: str | Path | None = None, heights: str = "water", bank: dict | None = None,
        follow: str = "arrows", beds: str = "even", bands: Sequence[float] = (), more: Sequence[str] = (), margin: float = MARGIN_M, coast: str = "next", width_rule: str = "hey", sun: bool | None = None) -> dict:
    """Write `<out>/<profile>/` and return its manifest. `sun`: lay evaporation by the sun beside that by warmth; if not said, wherever the Met Office's grids come first, which is Britain."""
    t0 = time.perf_counter()
    raw = raw or Raw.default()
    region, plan = plan_sources(grid, region, use)
    if habitat_preset and habitat_preset not in habitat.PRESETS:
        raise ValueError(f"unknown habitat preset {habitat_preset!r}; choose from {habitat.PRESETS}")
    if odd := set(more) - set(MORE):
        raise ValueError(f"nothing called {sorted(odd)} to add; choose from {MORE}")
    for option in ("convergent", "valleys"):
        if option in more and "parts" not in more:
            raise ValueError(f"{option} needs parts")
    if {"parts", "streams"} & set(more) and not habitat_preset:
        raise ValueError("parts and streams need habitats")
    if margin < MARGIN_M or (scratch is not None and margin != MARGIN_M):
        raise ValueError(f"the margin is {MARGIN_M} m or more, and no other in a cut split by basin")
    if "streams" in more and scratch is None and margin < STREAMS_MARGIN_M:
        raise ValueError(f"with less fine ground about the box its streams change as the box is moved: give a margin of {STREAMS_MARGIN_M} m or more")
    sun = plan["climate"][:1] == ["hadukgrid"] if sun is None else sun
    if coast not in COASTS:
        raise ValueError(f"coast is one of {', '.join(COASTS)}, not {coast!r}")
    if coast == "carried" and (plan["climate"][:1] != ["hadukgrid"] or context is not None or margin > MARGIN_M):
        raise ValueError("HadUK-Grid can be carried to the coast only where it is the first source, with no context box and the usual margin")
    Rules(water, floodplain, heights, follow, beds, width_rule=width_rule)  # says at once if there is no such rule
    also = WATER_NEEDS.get((plan["water"][0], water), []) if plan["water"] else []
    if context is not None:
        also = sorted({*also, "os_open_rivers", "os_terrain50"})
    # Survey fits travel with the cut even though it reads no survey files.
    survey_params = []
    if habitat_preset and heights == "water":
        survey_params.extend(["bank_top_coef", "bank_top_exponent"])
    if habitat_preset and width_rule == "rhs":
        survey_params.extend(["bankfull_at_mean", "bankfull_exp"])
    wanted = {s for ids in plan.values() for s in ids} | set(also)
    if habitat_preset:
        wanted |= {terrain} if terrain else set()
        wanted |= {"os_terrain50"} if context is not None or grid.crs == "EPSG:27700" else set()
    if survey_params:
        wanted.add("rhs")
    licence.check({s: raw.registry[s]["licence"] for s in wanted}, profile)

    root = Path(out) / profile
    if root.exists() and any(root.iterdir()):
        if not (root / "manifest.json").exists():
            raise FileExistsError(f"{root} is not empty and is not a wold store")
        if not overwrite:
            raise FileExistsError(f"{root} already holds a store; pass overwrite to replace it")

    call = {"region": region, "use": use or {}, "habitat_preset": habitat_preset, "terrain": terrain, "context": context and {"crs": context.crs, "res": context.res, "bounds": list(context.bounds)}, "block": block,
            "water": water, "floodplain": floodplain, "heights": heights, "bank": bank or {}, "follow": follow, "beds": beds, "width_rule": width_rule, "bands": list(bands), "by_basin": scratch is not None, "more": sorted(more), "sun": sun, "margin": margin, "coast": coast}  # fmt: skip
    raw.reach = grid
    raw.used.clear()
    wins = list(_windows(grid, block))
    parts = [ground_block(raw, g, plan, water, "units" in more, "depth_class" in more, coast, sun) for *_, g in wins]
    names = [k for k in (*STATIC, *CLIMATE_FIELDS) if k in parts[0][0]]
    full = {}
    for k in names:
        a = np.full((*grid.shape, *parts[0][0][k].shape[2:]), np.nan)
        for (_, _, rs, cs, _), (p, _) in zip(wins, parts, strict=True):
            a[rs, cs] = p[k]
        full[k] = a
    if not np.isfinite(full["elevation"]).any():
        raise ValueError(f"no terrain in {grid.bounds} from {plan['elevation']}: nothing to cut")
    land = full["land_fraction"] >= 0.5
    fields, used_by = {}, {}

    def declare(name, group, units, note, valid, sources, **extra):
        cover = float((valid[land] if land.any() else valid).mean())
        fields[name] = {"group": group, "units": units, "status": "present" if cover == 1 else "partial" if cover else "missing",
                        "land_coverage": round(cover, 6), "land_cells_missing": int((land & ~valid).sum()),
                        "blocks_with_gaps": [f"{r:04d}_{c:04d}" for r, c, rs, cs, _ in wins if (land & ~valid)[rs, cs].any()],
                        "sources": sources, "note": note, **extra}
        used_by[name] = sorted(sources)
        if name in ("open_water_fraction", *HABITAT):
            used_by[name] = sorted({*sources, *also})

    for k in names:
        share = {}
        for _, by in parts:
            for s, m in by[k].items():
                share[s] = share.get(s, 0) + int(m.sum())
        share = {s: round(n / land.size, 6) for s, n in share.items() if n}
        ok = np.isfinite(full[k]) if full[k].ndim == 2 else np.isfinite(full[k]).all(-1)
        if k in CLIMATE_FIELDS:
            declare(k, "climate", *CLIMATE_FIELDS[k], ok, share, period=sorted({PERIOD[s] for s in share if s in PERIOD}))
        else:
            extra = {"confidence": "prior"} if k in PRIOR else {}
            if k.endswith("_class"):
                extra["enum"] = {"bedrock_class": BEDROCK, "superficial_class": SUPERFICIAL, "depth_class": DEPTH_CLASS}[k]
            if k == "dammed_lake":
                extra["enum"] = DAMMED
            if k.endswith("_unit"):
                extra["enum"] = ROCK_UNITS if k == "rock_unit" else DRIFT_UNITS
            if k.startswith("texture_"):
                extra["enum"] = SOIL_TEXTURE
            declare(k, "static", *STATIC[k], ok, share, **extra)
    for k, (units, note) in (STATIC | CLIMATE_FIELDS).items():
        if k not in names and ("units" in more or not k.endswith("_unit")) and (water == "wild" or k != "dammed_lake") and ("depth_class" in more or k != "depth_class") and (sun or k != "pet_sun"):
            fields[k] = {"group": "static" if k in STATIC else "climate", "units": units, "status": "missing", "land_coverage": 0.0, "sources": {},
                         "note": f"no source selected for this box: {note}"}

    groups = {
        "static": [{"field": k, "index": None} for k in names if k in STATIC and fields[k]["status"] != "missing"],
        "climate": [{"field": k, "index": m} for k in names if k in CLIMATE_FIELDS for m in range(12)],
    }
    classes, diag = [], None
    if habitat_preset:
        runoff = habitat.runoff(full["pr"], full["pet"])
        if margin > MARGIN_M:  # its own rain, or flows would change with the edge
            n = math.ceil(margin / grid.res)
            about, _ = climate_fields(raw, grid.refine(1, pad_cells=n), plan)
            about = habitat.runoff(about["pr"], about["pet"])
            about[n:-n, n:-n], runoff = runoff, about
        h, diag = habitats(raw, grid, plan, habitat_preset, terrain, context, runoff, water, floodplain, scratch, heights=heights, follow=follow, beds=beds, width_rule=width_rule, bands=bands, parts="parts" in more, convergent="convergent" in more, valleys="valleys" in more, streams="streams" in more, margin=margin)
        named = {k: h.pop(k) for k in STREAMS if k in h}
        fifths = {k: h.pop(k) for k in PARTS if k in h}
        if "depth_to_bedrock" in full:
            h["soil_depth"] = np.fmin(h["soil_depth"], full["depth_to_bedrock"][..., None])
        diag["preset"], classes = habitat_preset, habitat.classes(**(bank or {}))
        src = {diag["terrain"]: 1.0} | {s: 1.0 for s in plan["water"]} | ({"os_terrain50": 1.0} if context is not None else {})
        src |= {s: 1.0 for s in plan["climate"] if s in fields["pr"]["sources"]}
        for k, v in h.items():
            name = f"{k}[class]"
            full[name] = v
            extra = {s: 1.0 for s in plan["substrate"] + (plan["depth"] if k == "soil_depth" else []) + (["os_terrain50"] if k == "hill_lift" else [])}
            declare(name, "habitat", *HABITAT[name], np.isfinite(v).all(-1), src | extra, confidence="prior")
        if "base_status[class]" not in full:
            fields["base_status[class]"] = {"group": "habitat", "units": "0-1", "status": "missing", "land_coverage": 0.0,
                                            "sources": {}, "note": "no substrate source selected for this box"}
        for k, v in fifths.items():
            full[k] = v
            declare(k, "parts", *PARTS[k], np.isfinite(v).all(-1), src, confidence="prior")
            used_by[k] = sorted({*src, *also})
        if fifths:
            groups["parts"] = [{"field": k, "index": i} for k in fifths for i in range(fifths[k].shape[-1])]
        for k, v in named.items():
            full[k] = v
            declare(k, "streams", *STREAMS[k], np.isfinite(v), src, confidence="prior")
            used_by[k] = sorted({*src, *also})
        if named:
            groups["streams"] = [{"field": k, "index": None} for k in named]
        groups["habitat"] = [{"field": f"{k}[class]", "index": i} for k in h for i in range(len(classes))]

    ids = {s for v in used_by.values() for s in v}
    if unlisted := {s for s, files in raw.used.items() if files} - ids:
        raise RuntimeError(f"files of {sorted(unlisted)} were read but no field names them, so LICENCE.md would be wrong")
    if survey_params:
        ids.add("rhs")
        used_by["fitted parameters (" + ", ".join(survey_params) + ")"] = ["rhs"]
    used = {s: raw.registry[s] for s in sorted(ids)}
    lic = {s: v["licence"] for s, v in used.items()}
    licence.check(lic, profile)
    params = habitat.PARAMS.copy()
    # Routing computes a drop even when ground heights discard it.
    if heights == "ground":
        for key in ("bank_top_coef", "bank_top_exponent", "bank_top_min_width_m"):
            del params[key]
    if heights == "ground" or beds == "pixel":
        del params["bed_reach_m"]
    if habitat_preset and width_rule == "rhs":
        from . import rivers

        params = {k: v for k, v in params.items() if k not in ("bankfull_x_mean", "width_coef")}
        params.update({k: rivers.PARAMS[k] for k in ("bankfull_at_mean", "bankfull_exp")})
    manifest = {
        "format": store.FORMAT, "wold": version("wold-ground"), "profile": profile, "region": region, "water": water, "floodplain": floodplain if habitat_preset else None,
        "heights": heights if habitat_preset else None, "follow": follow if habitat_preset else None, "beds": beds if habitat_preset else None, "width_rule": width_rule if habitat_preset else None,
        "licence": licence.output_licence(lic), "crs": grid.crs, "res": grid.res, "bounds": list(grid.bounds),
        "shape": list(grid.shape), "lattice": grid.lattice, "block_cells": block, "fields": fields, "groups": groups,
        "classes": classes, "habitat": diag,
        "habitat_params": {k: {"value": v, "source": s} for k, (v, s) in params.items()} if habitat_preset else None,
        "sources": {s: {"title": v["title"], "version": v["version"], "licence": v["licence"], "notes": v.get("notes", ""),
                        "files": raw.used.get(s, {})} for s, v in used.items()},
        "call": call, "code": code(), "blocks": [],
    }
    if survey_params:
        manifest["sources"]["rhs"]["fitted_params"] = survey_params
    with store.replacing(root) as new:
        for r, c, rs, cs, g in wins:
            for group, bands in groups.items():
                layers = []
                for b in bands:
                    whole, part = full[b["field"]][rs, cs], b["index"]
                    layers.append((b["field"], whole) if part is None else (f"{b['field']}.{part}", whole[..., part]))
                manifest["blocks"].append(store.write_block(new, group, r, c, g, layers))
        (new / "LICENCE.md").write_text(licence.report(used, used_by, profile))
        (new / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
        card.write(new)
    return manifest | {"seconds": round(time.perf_counter() - t0, 2)}
