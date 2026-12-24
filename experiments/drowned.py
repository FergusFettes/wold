"""A national store with the land the sea has taken since the ice (experiments/coast.yaml, "the drowned land on open maps only"). Stays on this machine.

uv run python experiments/drowned.py STORE OUT [nearest|thin] [AGE=11700]     WOLD_RAW_PATH set. OUT must be new. Two minutes"""

import sys

import numpy as np

from wold.grid import Grid
from wold.habitat import slope_deg
from wold.history.coast import coast
from wold.history.drowned import LOW_M, NEAREST, drift, fill, write
from wold.sources import Raw
from wold.sources.ground import SUPERFICIAL
from wold.store import fetch, load_manifest

NOTE = "land drowned since the ice is a guess: height from GEBCO, drift from maps of the sea floor, slopes, soils and rock lent by today's lowland, climate by the nearest land. Floodplain on it is 13 to 28 %, by how much the sea has smoothed it"
CREDIT = ["bgs_offshore_quaternary", "bgs_offshore_material", "bgs_offshore_thickness", "gebco2024"]


def main(store, out, rest="nearest", age="11700"):
    bounds = load_manifest(store, "open")["bounds"]
    f = fetch(bounds, "open", store).fields
    share = np.nan_to_num(f["site_fraction[class]"])
    land = share[..., 1:].sum(-1)
    raw = Raw.default(download=False)
    c = coast(raw, land, f["elevation"], bounds)
    gone = c.britain & c.sea(0) & ~c.sea(float(age)) & ~np.isfinite(f["pr"]).all(-1) | c.britain & c.sea(0) & ~c.sea(float(age)) & (land == 0)
    what, by = drift(raw, Grid("EPSG:27700", 1000, *bounds), rest=rest)
    print("drift said by", {k: f"{(by[gone] == i).mean():.1%}" for i, k in enumerate(("units", "material", "the nearest square", "thin ground"))})
    low = (land > 0.5) & ~gone & (np.nan_to_num(f["elevation"]) < LOW_M)
    alone = [k for k in np.unique(what[gone]) if (low & (f["superficial_class"] == k)).sum() < NEAREST]
    print("squares whose drift no lowland has, lent by any but ground laid since the ice:", {SUPERFICIAL[int(k)]: int((what[gone] == k).sum()) for k in alone})
    slope = slope_deg(c.height.astype(float), 1000)[0]
    got = fill(f, gone, c.height, what.astype(float), slope, np.arange(gone.size).reshape(gone.shape))
    write(store, out, got, NOTE, [raw.registry[s]["licence"]["attribution"] for s in CREDIT])
    back = fetch(bounds, "open", out).fields
    print(f"{gone.sum():,} squares drowned since {age} years ago; today's others unmoved: {all(np.array_equal(back[k][~gone], f[k][~gone], equal_nan=True) for k in f)}")
    s = np.nan_to_num(back["site_fraction[class]"])
    print("shares by class, drowned", s[gone].mean(0).round(3), "\n                 today's", share[land > 0].mean(0).round(3))
    print("drift of the drowned", {SUPERFICIAL[int(k)]: int(n) for k, n in zip(*np.unique(back["superficial_class"][gone], return_counts=True), strict=True)})


if __name__ == "__main__":
    main(*sys.argv[1:])
