"""Land that the sea has taken since the ice, filled into a copy of a national store so that a run can start on it (experiments/coast.yaml, "the drowned
land as ground"). A guess by name: a drowned square keeps its own height and drift, and borrows the rest from a square of today's lowland."""

import json
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
from scipy.ndimage import distance_transform_edt

from ..grid import Grid, blocks
from ..sources import Raw
from ..sources.ground import SUPERFICIAL, _rasterize
from ..store import load_manifest, replacing, write_block

LOW_M = 100.0  # prior: the lowland that lends its slopes
NEAREST = 30  # prior: a square draws its lender from so many of the nearest slope
BORROWED = ("slope", "aspect", "texture_first", "texture_coarsest", "clay_named", "soil_depth", "base_status", "bedrock_class", "site_fraction[class]", "soil_depth[class]", "wetness[class]",
            "height_over_stream[class]", "wetness_rescaled[class]", "base_status[class]", "hill_lift[class]")  # fmt: skip

UNITS, UNITS_LAYER, MATERIAL, FLOOR_NOW = "bgs_offshore/offshore_quaternary_250k.gpkg", "Offshore_Quaternary_250k_v1", "bgs/offshore_quaternary.geojson", "emodnet/substrate.gpkg"
ICE_CLAY, TILL, SAND, BARE = (SUPERFICIAL.index(k) for k in ("glaciolacustrine", "till", "glaciofluvial_sand_gravel", "none_mapped"))
SAID = ((r"glacio-?(?:marine|lacustrine)|\b(?:clays|muds|silts)\b|\b(?:silty|sandy) clay\b", ICE_CLAY), (r"diamict|\btills?\b", TILL), (r"\b(?:sands|gravels|boulders|cobbles)\b", SAND))  # prior: a unit is what is named first
SAID_ONE = ((r"\b(?:clay|mud|silt)\b", ICE_CLAY), (r"\b(?:sand|gravel)\b", SAND))  # if the text has no word of the first kind
MATERIALS = {"diamict": TILL, "sand and gravel": SAND, "mud": ICE_CLAY, "interbedded": TILL}
FOLK = {"2": SAND, "3": SAND, "4": TILL, "5": BARE, "11": ICE_CLAY, "12": ICE_CLAY, "13": ICE_CLAY}  # by the number of the substrate class


def material(text: str | None) -> int:
    """The class of a unit from its description on the map sheet, of its upper part if that is told apart; -1 if it says nothing of the kind."""
    t = re.sub(r"^[^:]*sheet: *", "", text or "")
    t = re.split(r"Overlying|Overlain by|Upper [Mm]ember -", t)[-1].lower()
    for words in (SAID, SAID_ONE):
        found = [(m.start(), k) for pattern, k in words if (m := re.search(pattern, t))]
        if found:
            return min(found)[1]
    return -1


def drift(raw: Raw, grid: Grid, fine: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """What lay on the sea floor of a British box before the sea, as numbers of SUPERFICIAL, and which map said so: 0 units, 1 material, 2 today's floor, 3 none, so
    the nearest square that has one. Each cell takes the commonest class of `fine` by `fine` points."""
    west, south, east, north = grid.lonlat_bounds(margin_deg=0.05)
    g = grid.refine(fine)

    def cells(source: str, path: str, number, **how) -> np.ndarray:
        shapes = gpd.read_file(raw.get(source, path), **how).to_crs(4326).cx[west:east, south:north].to_crs(grid.crs)
        n = np.array([number(row) for _, row in shapes.iterrows()], int)
        on = n >= 0
        b = blocks(_rasterize(list(zip(shapes.geometry.values[on], n[on] + 1, strict=True)), g), fine)
        count = np.stack([(b == k + 1).sum(-1) for k in range(len(SUPERFICIAL))], -1)
        return np.where(count.any(-1), count.argmax(-1), -1)

    since = lambda r: (r["MAX_EPOCH"] or "").startswith("Holocene")  # noqa: E731
    said = [
        cells("bgs_offshore_quaternary", UNITS, lambda r: -1 if since(r) else material(r["MAP_LITH"]), layer=UNITS_LAYER),
        cells("bgs_offshore_material", MATERIAL, lambda r: next((v for k, v in MATERIALS.items() if k in (r["category"] or "").lower()), -1)),
        cells("emodnet_substrate", FLOOR_NOW, lambda r: FOLK.get((r["folk_7cl_txt"] or "").split(".")[0], -1)),
    ]
    by = np.where(said[0] >= 0, 0, np.where(said[1] >= 0, 1, np.where(said[2] >= 0, 2, 3)))
    out = np.where(by == 0, said[0], np.where(by == 1, said[1], said[2]))
    if (out < 0).any() and (out >= 0).any():
        out = out[tuple(distance_transform_edt(out < 0, return_distances=False, return_indices=True))]
    return out, by


def lenders(gone, drift, slope, elevation, land, cells) -> np.ndarray:
    """For each square of `gone`, which square of today's lowland lends it its slopes: one of the NEAREST by slope on the same `drift`, drawn by the square's own
    number. `slope` on one ruler for both, `cells` numbers of the whole map."""
    low = land & ~gone & (elevation < LOW_M)
    out = np.full(gone.sum(), -1)
    want, steep, number = drift[gone], slope[gone], cells[gone]
    draw = np.array([np.random.default_rng([11, int(n)]).random() for n in number])
    for name in np.unique(want):
        pool = np.flatnonzero((low & (drift == name)).ravel())
        if len(pool) < NEAREST:
            pool = np.flatnonzero(low.ravel())
        pool = pool[np.argsort(slope.ravel()[pool], kind="stable")]
        s = np.flatnonzero(want == name)
        first = np.clip(np.searchsorted(slope.ravel()[pool], steep[s]) - NEAREST // 2, 0, len(pool) - NEAREST)
        last = np.clip(np.searchsorted(slope.ravel()[pool], steep[s], "right") + NEAREST // 2, first + NEAREST, len(pool))
        out[s] = pool[(first + draw[s] * (last - first)).astype(int)]
    return out


def fill(fields: dict, gone, height, drift, slope, cells) -> dict:
    """A store's fields with the squares `gone` made land: `height` m, `drift` as numbers of the store's list, and the climate of the nearest land."""
    land = np.nan_to_num(fields["land_fraction"]) >= 0.5
    whole = land & (np.nan_to_num(fields["open_water_fraction"]) < 0.5)
    at = lenders(gone, drift, slope, np.nan_to_num(fields["elevation"]), whole, cells)
    out = {k: v.copy() for k, v in fields.items()}
    for k in BORROWED:
        v = fields[k]
        out[k][gone] = v.reshape(-1, *v.shape[2:])[at]
    near = distance_transform_edt(~(whole & np.isfinite(fields["pr"]).all(-1)), return_indices=True)[1][:, gone]
    for k in ("tas", "pr", "pet", "pet_hargreaves", "dtr", "rsds"):
        out[k][gone] = fields[k][tuple(near)]
    out["elevation"][gone], out["land_fraction"][gone], out["open_water_fraction"][gone] = height[gone], 1.0, out["site_fraction[class]"][gone][:, 0]
    out["superficial_class"][gone] = drift[gone]
    return out


def write(store: Path, out: Path, fields: dict, note: str, credit: list[str]) -> None:
    """The store `out`: `store` with `fields` in place of its own, and a line in its manifest that says what it is and that it stays here."""
    if Path(out).exists():
        raise ValueError(f"{out} is there already; give a new name")
    m = load_manifest(store, "open")
    (west, _, _, north), res, n, blocks = m["bounds"], m["res"], m["block_cells"], []
    some = np.isfinite(fields["land_fraction"])
    with replacing(Path(out)) as tmp:
        for group, bands in m["groups"].items():
            for i in range(0, some.shape[0], n):
                for j in range(0, some.shape[1], n):
                    if some[i : i + n, j : j + n].any():
                        part = [(f"{b['field']} {b['index']}", fields[b["field"]][i : i + n, j : j + n] if b["index"] is None else fields[b["field"]][i : i + n, j : j + n, b["index"]]) for b in bands]
                        ny, nx = part[0][1].shape
                        x, y = west + j * res, north - i * res
                        blocks.append(write_block(tmp / "open", group, i // n, j // n, Grid(m["crs"], res, x, y - ny * res, x + nx * res, y), part))
        licence = {"name": "none: for use on this machine", "redistribute": False, "because": ["drowned"], "restrictions": [note, *credit]}
        (tmp / "open" / "manifest.json").write_text(json.dumps(m | {"blocks": blocks, "licence": licence}, indent=1))
