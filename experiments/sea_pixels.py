"""How far the sea stands under a coastal square's streams: as `read_cells` has it from the store, against the square's 50 m ground (sea_floor.yaml).

uv run python experiments/sea_pixels.py STORE BOX     one of BOXES (WOLD_RAW_PATH set)"""

import sys

import numpy as np

from wold.cut import Box, Rules, _pixel_grid, _pixels, plan_sources
from wold.engine.site import read_cells
from wold.grid import Grid
from wold.sources import Raw
from wold.store import fetch, load_manifest

BOXES = {"Norfolk": [580000, 335000, 600000, 350000], "Essex": [590000, 190000, 610000, 205000], "Humber": [500000, 415000, 520000, 430000], "Argyll": [170000, 680000, 190000, 695000]}


def main(store: str, name: str) -> None:
    raw, box, m = Raw.default(download=False), BOXES[name], load_manifest(store, "open")
    g = Grid(m["crs"], m["res"], *box)
    _, plan = plan_sources(g, m["region"], None)
    raw.reach = g
    fine, f, halo = _pixel_grid(g, "os_terrain50")
    runoff = np.full([n + 2 * halo for n in g.shape], 300.0)  # it only sizes the channels
    rules = Rules(m["water"], m["floodplain"], m["heights"], m.get("follow", "terrain"), m.get("beds", "pixel"))
    px, given, core, _ = _pixels(raw, Box(g, fine, f, halo, plan, "os_terrain50", runoff), rules, None)
    by = lambda a: a.reshape(g.shape[0], f, g.shape[1], f).swapaxes(1, 2).reshape(*g.shape, -1)  # noqa: E731
    z, h = by(given["z"][core]), by(px.height)
    land = np.where(np.isfinite(z) & np.isfinite(h), 1 - by(px.water + px.bank), 0)
    share = fetch(box, "open", store).fields["land_fraction"]
    r, c = np.nonzero((share < 0.98) & (share > 0.1) & (land.sum(-1) > 10))
    true = -(np.nan_to_num(z - h) * land).sum(-1)[r, c] / land.sum(-1)[r, c]
    p, _ = read_cells(store, box, r, c)
    d = p.sea - np.minimum(true, 0)
    print(f"{name}: {len(d)} squares, within 0.5 m {np.mean(np.abs(d) < 0.5):.2f}; middle miss {np.median(np.abs(d)):.2f} m, the middle half {np.quantile(d, 0.25):.2f} to {np.quantile(d, 0.75):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
