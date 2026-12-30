"""Building cuts for #110. Run this script against each revision in flood_sources.yaml."""

import numpy as np

from wold import habitat
from wold.cut import REGIONS, Box, Rules, _pixel_grid, _pixels
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import RIVERS, SUPERFICIAL, _all_links, _network

# British National Grid km, then margin in km
BOXES = {
    "canal": (470, 245, 480, 255, 20),
    "aqueduct": (210, 765, 220, 775, 10),
    "chalk": (400, 165, 415, 180, 10),
    "leam_avon": (425, 260, 445, 270, 20),
    "thames": (440, 185, 460, 195, 15),
}


def measure(raw, west, south, east, north, margin):
    grid = Grid("EPSG:27700", 1000, west * 1000, south * 1000, east * 1000, north * 1000)
    fine, f, halo = _pixel_grid(grid, "os_terrain50", margin * 1000)
    runoff = np.full(tuple(n + 2 * halo for n in grid.shape), 300.0)
    box = Box(grid, fine, f, halo, REGIONS["britain"], "os_terrain50", runoff)
    px, inputs, core, _ = _pixels(raw, box, Rules(water="wild"), None)
    flood = np.where(px.kind == habitat.FLOODPLAIN, 1 - px.water - px.bank, 0)
    silt = inputs["ground"]["superficial_class"][core] == SUPERFICIAL.index("alluvium")
    h = habitat.summarise(px, f, None)
    occupied = h["site_fraction"][..., habitat.FLOODPLAIN] > 0
    heights = h["height_over_stream"][..., habitat.FLOODPLAIN][occupied]
    return flood.sum() / f**2, flood[silt].sum() / f**2, silt.sum() / f**2, (heights > 20).sum()


if __name__ == "__main__":
    # Read the lake polygons once across all five padded boxes.
    raw = Raw.default(download=False, reach=Grid("EPSG:27700", 1000, 195000, 150000, 505000, 790000))
    print("box flood_km2 flood_on_alluvium_km2 alluvium_km2 over_20m")
    for name, bounds in BOXES.items():
        print(name, *measure(raw, *bounds), flush=True)
    path = str(raw.get("os_open_rivers", RIVERS).resolve())
    leam = _network(path)[-1] == "River Leam"
    print("River Leam links, total and dug", leam.sum(), _all_links(path)[1][leam].sum())
