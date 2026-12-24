"""A national store with the land the sea has taken since the ice (experiments/coast.yaml, "the drowned land as ground"), from landsim's store. Stays on this machine.

uv run --with zarr python experiments/drowned.py STORE LANDSIM.zarr OUT [AGE=11700]     WOLD_RAW_PATH set. OUT must be new"""

import sys

import numpy as np
import zarr

from wold.history.coast import coast
from wold.history.drowned import AS, fill, write
from wold.sources import Raw
from wold.sources.ground import SUPERFICIAL
from wold.store import fetch, load_manifest

CUT = (slice(10, 1240), slice(250, 910))  # wold's map in landsim's
THEIRS = [*SUPERFICIAL, "offshore_mud", "offshore_sand", "offshore_gravel_coarse", "offshore_mixed"]
NOTE = "land drowned since the ice is a guess: height and drift from landsim's store, slopes, soils and rock lent by today's lowland, climate by the nearest land"
CREDIT = ["EMODnet Geology (2026) seabed geology, CC BY 4.0 by its data policy, its providers' terms not checked", "GEBCO Compilation Group (2024) GEBCO 2024 Grid", "BGS offshore Quaternary (c) UKRI 2026"]


def main(store, theirs, out, age="11700"):
    bounds = load_manifest(store, "open")["bounds"]
    f = fetch(bounds, "open", store).fields
    share = np.nan_to_num(f["site_fraction[class]"])
    land = share[..., 1:].sum(-1)
    c = coast(Raw.default(download=False), land, f["elevation"], bounds)
    gone = c.britain & c.sea(0) & ~c.sea(float(age)) & ~np.isfinite(f["pr"]).all(-1) | c.britain & c.sea(0) & ~c.sea(float(age)) & (land == 0)
    z = zarr.open(theirs, mode="r")["static"]
    number = {n: i for i, n in enumerate(SUPERFICIAL)}
    of = np.array([number[AS.get(n, n)] for n in THEIRS] + [0] * (256 - len(THEIRS)), float)  # unmapped as none
    drift, slope = of[np.asarray(z["superficial_class"])[CUT]], np.asarray(z["slope"])[CUT].astype(float)
    got = fill(f, gone, c.height, drift, slope, np.arange(gone.size).reshape(gone.shape))
    write(store, out, got, NOTE, CREDIT)
    back = fetch(bounds, "open", out).fields
    print(f"{gone.sum():,} squares drowned since {age} years ago; today's others unmoved: {all(np.array_equal(back[k][~gone], f[k][~gone], equal_nan=True) for k in f)}")
    s = np.nan_to_num(back["site_fraction[class]"])
    print("shares by class, drowned", s[gone].mean(0).round(3), "\n                 today's", share[land > 0].mean(0).round(3))
    print("drift of the drowned", {SUPERFICIAL[int(k)]: int(n) for k, n in zip(*np.unique(back["superficial_class"][gone], return_counts=True), strict=True)})


if __name__ == "__main__":
    main(*sys.argv[1:])
