"""Land that the sea has taken since the ice, filled into a copy of a national store so that a run can start on it (experiments/coast.yaml, "the drowned
land as ground"). A guess by name: a drowned square keeps its own height and drift, and borrows the rest from a square of today's lowland."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..grid import Grid
from ..store import load_manifest, replacing, write_block

LOW_M = 100.0  # prior: the lowland that lends its slopes
NEAREST = 30  # prior: a square draws its lender from so many of the nearest slope
AS = {"offshore_mud": "glaciolacustrine", "offshore_sand": "glaciofluvial_sand_gravel", "offshore_gravel_coarse": "glaciofluvial_sand_gravel", "offshore_mixed": "till", "marine_estuarine": "alluvium", "peat": "alluvium"}  # prior: what
# lay there before the sea laid its own, or a class that lends too few squares
BORROWED = ("slope", "aspect", "texture_first", "texture_coarsest", "clay_named", "soil_depth", "base_status", "bedrock_class", "site_fraction[class]", "soil_depth[class]", "wetness[class]",
            "height_over_stream[class]", "wetness_rescaled[class]", "base_status[class]", "hill_lift[class]")  # fmt: skip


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
