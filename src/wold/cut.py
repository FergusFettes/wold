"""Cut a box of ground into a tile store."""

from __future__ import annotations

import json
import math
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from . import habitat, licence, store
from .grid import Grid, block_mean, blocks
from .sources import Raw
from .sources.climate import CLIMATE, PERIOD, hargreaves, thornthwaite
from .sources.ground import (
    BEDROCK, DEPTH, SUBSTRATE, SUPERFICIAL, WATER, WATER_NEEDS, bare_chalk, river_courses, transmissivity,
)
from .sources.terrain import ELEVATION, NATIVE_M

# Ordered source ids per variable; a later source fills cells the earlier ones leave empty.
REGIONS = {
    "britain": {"elevation": ["os_terrain50"], "water": ["os_vmd"], "substrate": ["bgs625k"],
                "climate": ["hadukgrid", "chelsa_v21"], "depth": []},
    "global": {"elevation": ["copernicus_glo30"], "water": ["hydrolakes"], "substrate": [],
               "climate": ["chelsa_v21"], "depth": []},
}
ADAPTERS = {"elevation": ELEVATION, "water": WATER, "substrate": SUBSTRATE, "climate": CLIMATE, "depth": DEPTH}

STATIC = {
    "elevation": ("m", "mean of the fine terrain"),
    "slope": ("deg", "mean slope of the fine terrain, not the slope between cells"),
    "aspect": ("deg", "downslope direction of the mean gradient, clockwise from north"),
    "land_fraction": ("1", "share of the cell that is not sea or tidal water"),
    "open_water_fraction": ("1", "share of the cell under mapped inland water, under the cut's water mode"),
    "bedrock_class": ("enum", "most common bedrock class"),
    "superficial_class": ("enum", "most common superficial deposit class"),
    "base_status": ("0-1", "0 acid to 1 calcareous; landsim's lookup on bedrock and superficial class"),
    "depth_to_bedrock": ("m", "thickness of loose material over rock"),
    "soil_depth": ("m", "1.5 exp(-slope/20 deg), no deeper than depth_to_bedrock where that is supplied"),
}
CLIMATE_FIELDS = {
    "tas": ("degC", "monthly mean"),
    "pr": ("mm/month", "monthly total"),
    "pet": ("mm/month", "potential evaporation, Thornthwaite and Mather 1957, from tas and latitude; the one ForClim's drought tolerances assume"),
    "pet_hargreaves": ("mm/month", "potential evaporation of short grass, Hargreaves and Samani 1985 (FAO-56 eq. 52), from tas and dtr"),
    "dtr": ("K", "mean daily maximum less mean daily minimum"),
    "rsds": ("MJ/m2/day", "sunshine reaching a level surface, monthly mean"),
}
WATER_MODES = ("present", "natural")
FLOOD_RULES = ("path", "level")
PRIOR = {"soil_depth", "base_status"}
HABITAT = {
    "site_fraction[class]": ("1", "share of the cell in each habitat class; sums to 1"),
    "soil_depth[class]": ("m", "class mean; the bundle's value where the class sets one"),
    "base_status[class]": ("0-1", "class mean"),
    "wetness[class]": ("0-1", "class mean of the saturated share of the soil, R a / (T tan slope); fixed for water and riverbank"),
}


def plan_sources(grid: Grid, region: str | None, use: dict[str, list[str]] | None) -> tuple[str, dict]:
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


def ground_block(raw: Raw, g: Grid, plan: dict, water: str = "present") -> tuple[dict, dict]:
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

    clim = {s: CLIMATE[s](raw, g) for s in plan["climate"]}
    for v in ("tas", "pr", "dtr", "rsds"):
        have = [(s, c[v]) for s, c in clim.items() if v in c]
        if have:
            out[v], cby = _first(have, (*g.shape, 12))
            by[v] = {s: m.any(-1) for s, m in cby.items()}
    lat = g.latitudes()
    out["pet"], by["pet"] = thornthwaite(out["tas"], lat), {k: v.copy() for k, v in by["tas"].items()}
    out["pet_hargreaves"], by["pet_hargreaves"] = hargreaves(out["tas"], out["dtr"], lat), {k: v.copy() for k, v in by["dtr"].items()}
    return out, by


def habitats(raw: Raw, grid: Grid, plan: dict, preset: str, terrain: str | None = None, context: Grid | None = None,
             runoff_mm: float | None = None, water_mode: str = "present", flood_rule: str = "path",
             runoff_cells: np.ndarray | None = None) -> tuple[dict, dict]:
    """Habitat fields for a box, and diagnostics. Terrain is read one kilometre past the box.
    `context` is a wider box whose OS Terrain 50 rivers carry in the water that drains from outside."""
    terrain = terrain or plan["elevation"][0]
    f = round(grid.res / NATIVE_M[terrain])
    if f < 2:
        raise ValueError(f"{terrain} is too coarse to divide a {grid.res} m cell")
    halo = math.ceil(1000 / grid.res)
    fine = grid.refine(f, pad_cells=halo)
    z = ELEVATION[terrain](raw, fine)
    mask = WATER[plan["water"][0]][water_mode](raw, fine) if plan["water"] else {}
    tidal = mask.get("tidal", np.zeros(fine.shape, bool))
    natural = water_mode == "natural"
    ground = SUBSTRATE[plan["substrate"][0]](raw, fine) if plan["substrate"] else None
    water = tidal | mask.get("inland", tidal)
    rivers = None
    if context is not None:
        c = Grid(context.crs, 50, *context.bounds)
        chalk = bare_chalk(SUBSTRATE[plan["substrate"][0]](raw, c)) if natural and ground else None
        rivers = habitat.context_rivers(ELEVATION["os_terrain50"](raw, c), c, None if chalk is None else habitat.channel_share(chalk),
                                        river_courses(raw, c))
    local = None if runoff_cells is None else np.pad(runoff_cells, halo, mode="edge").repeat(f, 0).repeat(f, 1)
    px = habitat.classify(
        z, fine, water, runoff_mm if runoff_mm is not None else 300.0, rivers,
        share=habitat.channel_share(bare_chalk(ground)) if natural and ground else None,
        dug=mask.get("dug"), trans=transmissivity(ground) if ground else None,
        flood_rule=flood_rule, cell=f, local_runoff=local)
    core = (slice(halo * f, -halo * f),) * 2
    px = habitat.Pixels(**{k: v[core] for k, v in vars(px).items()})
    base = ground["base_status"][core] if ground else None
    h = habitat.summarise(px, f, base)
    diag = {"terrain": terrain, "pixel_m": fine.res, "runoff_mm": runoff_mm, "missing_terrain": float(np.mean(~np.isfinite(z[core]))),
            "largest_catchment_km2": float(px.area_km2.max())}
    ha = fine.res**2 / 1e4
    diag["mapped_water_ha"] = {"kept": round(float(water[core].sum()) * ha, 1)} | {
        k: round(float(v[core].sum()) * ha, 1) for k, v in mask.items() if k.startswith("removed_")}
    mosaic = habitat.environments(h["site_fraction"], h.get("base_status"))
    if preset == "tile":
        h = habitat.to_tile(h)
        diag["environments_mosaic"] = mosaic
    diag["environments"] = habitat.environments(h["site_fraction"], h.get("base_status"))
    return h, diag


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


def cut(grid: Grid, profile: str, out, raw: Raw | None = None, region: str | None = None,
        use: dict[str, list[str]] | None = None, habitat_preset: str | None = None, terrain: str | None = None,
        context: Grid | None = None, block: int = 256, overwrite: bool = False, water: str = "present",
        floodplain: str = "path") -> dict:
    """Write `<out>/<profile>/` and return its manifest."""
    t0 = time.perf_counter()
    raw = raw or Raw.default()
    region, plan = plan_sources(grid, region, use)
    if habitat_preset and habitat_preset not in habitat.PRESETS:
        raise ValueError(f"unknown habitat preset {habitat_preset!r}; choose from {habitat.PRESETS}")
    if water not in WATER_MODES:
        raise ValueError(f"unknown water mode {water!r}; choose from {WATER_MODES}")
    if floodplain not in FLOOD_RULES:
        raise ValueError(f"unknown floodplain rule {floodplain!r}; choose from {FLOOD_RULES}")
    also = WATER_NEEDS.get((plan["water"][0], water), []) if plan["water"] else []
    if context is not None:
        also = sorted({*also, "os_open_rivers", "os_terrain50"})
    wanted = {s for ids in plan.values() for s in ids} | set(also)
    if habitat_preset:
        wanted |= {terrain} if terrain else set()
        wanted |= {"os_terrain50"} if context is not None else set()
    licence.check({s: raw.registry[s]["licence"] for s in wanted}, profile)

    root = Path(out) / profile
    if root.exists() and any(root.iterdir()):
        if not (root / "manifest.json").exists():
            raise FileExistsError(f"{root} is not empty and is not a wold store")
        if not overwrite:
            raise FileExistsError(f"{root} already holds a store; pass overwrite to replace it")
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    wins = list(_windows(grid, block))
    parts = [ground_block(raw, g, plan, water) for *_, g in wins]
    names = [k for k in (*STATIC, *CLIMATE_FIELDS) if k in parts[0][0]]
    full = {}
    for k in names:
        a = np.full((*grid.shape, *parts[0][0][k].shape[2:]), np.nan)
        for (_, _, rs, cs, _), (p, _) in zip(wins, parts, strict=True):
            a[rs, cs] = p[k]
        full[k] = a
    land = full["land_fraction"] >= 0.5
    fields, used_by = {}, {}

    def declare(name, group, units, note, valid, sources, **extra):
        cover = float(valid[land].mean()) if land.any() else 0.0
        fields[name] = {"group": group, "units": units, "status": "present" if cover == 1 else "partial" if cover else "missing",
                        "land_coverage": round(cover, 6), "sources": sources, "note": note, **extra}
        used_by[name] = sorted(sources)
        if name in ("open_water_fraction", *HABITAT):
            used_by[name] = sorted({*sources, *also})

    for k in names:
        share = {}
        for (_, _, rs, cs, _), (_, by) in zip(wins, parts, strict=True):
            for s, m in by[k].items():
                share[s] = share.get(s, 0) + int(m.sum())
        share = {s: round(n / land.size, 6) for s, n in share.items() if n}
        ok = np.isfinite(full[k]) if full[k].ndim == 2 else np.isfinite(full[k]).all(-1)
        if k in CLIMATE_FIELDS:
            declare(k, "climate", *CLIMATE_FIELDS[k], ok, share, period=sorted({PERIOD[s] for s in share}))
        else:
            extra = {"confidence": "prior"} if k in PRIOR else {}
            if k.endswith("_class"):
                extra["enum"] = BEDROCK if k == "bedrock_class" else SUPERFICIAL
            declare(k, "static", *STATIC[k], ok, share, **extra)
    for k, (units, note) in (STATIC | CLIMATE_FIELDS).items():
        if k not in names:
            fields[k] = {"group": "static" if k in STATIC else "climate", "units": units, "status": "missing", "land_coverage": 0.0, "sources": {},
                         "note": f"no source selected for this box: {note}"}

    groups = {
        "static": [{"field": k, "index": None} for k in names if k in STATIC and fields[k]["status"] != "missing"],
        "climate": [{"field": k, "index": m} for k in names if k in CLIMATE_FIELDS for m in range(12)],
    }
    classes, diag = [], None
    if habitat_preset:
        pr = full["pr"].sum(-1)
        runoff = max(float(np.nanmean(pr[land] if land.any() else pr)) - habitat.P["evapotranspiration_mm"], 100.0)
        each = np.maximum(pr - habitat.P["evapotranspiration_mm"], 100.0)
        h, diag = habitats(raw, grid, plan, habitat_preset, terrain, context, runoff, water, floodplain,
                           np.where(np.isfinite(each), each, runoff))
        diag["preset"], classes = habitat_preset, habitat.CLASSES
        src = {diag["terrain"]: 1.0} | {s: 1.0 for s in plan["water"]} | ({"os_terrain50": 1.0} if context is not None else {})
        src |= {s: 1.0 for s in plan["climate"] if s in fields["pr"]["sources"]}
        for k, v in h.items():
            name = f"{k}[class]"
            full[name] = v
            extra = {s: 1.0 for s in plan["substrate"]}
            declare(name, "habitat", *HABITAT[name], np.isfinite(v).all(-1), src | extra, confidence="prior")
        if "base_status[class]" not in full:
            fields["base_status[class]"] = {"group": "habitat", "units": "0-1", "status": "missing", "land_coverage": 0.0,
                                            "sources": {}, "note": "no substrate source selected for this box"}
        groups["habitat"] = [{"field": f"{k}[class]", "index": i} for k in h for i in range(len(classes))]

    written = []
    for r, c, rs, cs, g in wins:
        for group, bands in groups.items():
            layers = [(b["field"] if b["index"] is None else f"{b['field']}.{b['index']}",
                       full[b["field"]][rs, cs] if b["index"] is None else full[b["field"]][rs, cs, b["index"]]) for b in bands]
            written.append(store.write_block(root, group, r, c, g, layers))

    ids = {s for v in used_by.values() for s in v}
    used = {s: raw.registry[s] for s in sorted(ids)}
    lic = {s: v["licence"] for s, v in used.items()}
    licence.check(lic, profile)
    manifest = {
        "format": store.FORMAT, "wold": version("wold"), "profile": profile, "region": region, "water": water, "floodplain": floodplain if habitat_preset else None,
        "licence": licence.output_licence(lic), "crs": grid.crs, "res": grid.res, "bounds": list(grid.bounds),
        "shape": list(grid.shape), "lattice": grid.lattice, "block_cells": block, "fields": fields, "groups": groups,
        "classes": classes, "habitat": diag,
        "habitat_params": {k: {"value": v, "source": s} for k, (v, s) in habitat.PARAMS.items()} if habitat_preset else None,
        "sources": {s: {"title": v["title"], "version": v["version"], "licence": v["licence"], "notes": v.get("notes", ""),
                        "files": raw.used.get(s, {})} for s, v in used.items()},
        "blocks": written,
    }
    (root / "LICENCE.md").write_text(licence.report(used, used_by, profile))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest | {"seconds": round(time.perf_counter() - t0, 2)}
