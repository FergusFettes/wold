"""How many squares of Britain a floor at sea level touches (sea_floor.yaml).

uv run python experiments/sea_squares.py STORE"""

import sys

import numpy as np

from wold.engine.site import read_cells
from wold.store import fetch, load_manifest

FALLS_M = 5.0  # how far below its stream a table has been seen to fall in dry years at level `limited`


def main(store: str) -> None:
    m = load_manifest(store, "open")
    f = fetch(m["bounds"], "open", store).fields
    trees = np.array([not c["treeless"] for c in m["classes"]])
    ok = (np.nansum(f["site_fraction[class]"][..., trees], -1) > 0) & np.isfinite(f["elevation"])
    r, c = np.nonzero(ok & (f["elevation"] < 200))
    p, g = read_cells(store, m["bounds"], r, c)
    tide, touch = np.isfinite(p.sea), g["land_fraction"] < 1
    stream, ground = -p.sea, (p.area * p.height).sum(-1) - p.sea
    n = ok.sum()
    print(f"squares with land {n}")
    print(f"the tide reaches {tide.sum()} ({tide.sum() / n:.1%}): holding tidal water {touch.sum()}, under the sea behind walls {(tide & ~touch).sum()}, of these on peat {(tide & ~touch & (g['cover'] == 'peat')).sum()}")
    can = tide & (stream < FALLS_M)
    print(f"  the floor can matter, stream less than {FALLS_M:.0f} m over the sea: {can.sum()} ({can.sum() / n:.1%})")
    print(f"  ground on the mean under 2 m over the sea: {(tide & (ground < 2)).sum()}; under the sea, so full to the top: {(tide & (ground <= 0)).sum()}")
    near = ~tide & (g["elevation"] < 2)
    print(f"under 2 m and not reached: {near.sum()}, of these on peat {(near & (g['cover'] == 'peat')).sum()}")


if __name__ == "__main__":
    main(sys.argv[1])
