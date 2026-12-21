"""Water, geology and depth-to-bedrock adapters."""

from __future__ import annotations

import re
import zipfile
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from shapely.geometry import box

from ..grid import Grid
from . import Raw, rasters


def _burn(gdf: gpd.GeoDataFrame, grid: Grid, values=None) -> np.ndarray:
    if gdf.empty:
        return np.zeros(grid.shape, "uint8")
    g = gdf.geometry if gdf.crs == grid.crs else gdf.geometry.to_crs(grid.crs)
    vals = np.ones(len(g), int) if values is None else values
    shapes = [(s, int(v)) for s, v in zip(g, vals, strict=True) if s is not None and not s.is_empty]
    return rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8")


VMD = "os_vmd/vmdvec_gb_esri_shape.zip"


def os_vmd(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    """{'inland': mask, 'tidal': mask} on the grid (pixel centres inside mapped polygons)."""
    p = raw.get("os_vmd", VMD)
    with zipfile.ZipFile(p) as z:
        names = z.namelist()
    from .terrain import _os_letters

    squares = {_os_letters(e, n) for e in np.arange(grid.xmin // 1e5 * 1e5, grid.xmax, 1e5)
               for n in np.arange(grid.ymin // 1e5 * 1e5, grid.ymax, 1e5)}
    out = {}
    for key, layer in (("inland", "SurfaceWater_Area"), ("tidal", "TidalWater")):
        parts = [gpd.read_file(f"zip://{p.resolve()}!{n}", bbox=grid.bounds, columns=[])
                 for n in names if n.endswith(f"_{layer}.shp") and n.rsplit("/", 1)[-1][:2] in squares]
        parts = [g for g in parts if len(g)]
        g = gpd.GeoDataFrame(pd.concat(parts)) if parts else gpd.GeoDataFrame(geometry=[], crs=grid.crs)
        out[key] = _burn(g, grid) > 0
    return out


HYDROLAKES = "hydrolakes/HydroLAKES_polys_v10_shp.zip"


def hydrolakes(raw: Raw, grid: Grid) -> dict[str, np.ndarray]:
    p = raw.get("hydrolakes", HYDROLAKES)
    g = gpd.read_file(f"zip://{p.resolve()}!HydroLAKES_polys_v10_shp/HydroLAKES_polys_v10.shp",
                      bbox=grid.lonlat_bounds(0.05), columns=[])
    return {"inland": _burn(g, grid) > 0}


WATER = {"os_vmd": os_vmd, "hydrolakes": hydrolakes}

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
    b, s = BEDROCK_BASE[layers["bedrock"]], SUPERFICIAL_BASE[layers["superficial"]]
    base = np.where(np.isfinite(s), 0.5 * b + 0.5 * s, b)
    return {k: np.where(mapped, v, np.nan) for k, v in (
        ("bedrock_class", layers["bedrock"]), ("superficial_class", layers["superficial"]), ("base_status", base))}


SUBSTRATE = {"bgs625k": bgs625k}

# ---- depth to bedrock ---------------------------------------------------------------------------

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


def cropped(raw: Raw, source: str, rel: str, url: str, grid: Grid):
    """A local crop that covers the grid, or a new one named by the box it was cut for."""
    if raw.exists(rel) and rasters.covers(p := raw.get(source, rel), grid):
        return p
    stem, name = rel.rsplit("/", 1)
    key = "_".join(f"{v:.0f}" for v in grid.bounds)
    mine = f"{stem}/{grid.crs.replace(':', '')}_{key}/{name}"
    raw.used.get(source, {}).pop(rel, None)
    if raw.exists(mine):
        return raw.get(source, mine)
    return raw.add(source, mine, url, lambda tmp: rasters.crop_remote(url, grid, tmp))
