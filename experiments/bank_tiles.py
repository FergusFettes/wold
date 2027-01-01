"""Building. Propagate the two bank rules through the water engine on paired map cuts."""

import sys
from pathlib import Path

import numpy as np

from wold.engine import Engine
from wold.engine.site import read_cells
from wold.store import load_manifest


def tile(root, place, rule):
    store = root / rule / place
    m = load_manifest(store, "open")
    assert m["width_rule"] == rule and m["shape"] == [21, 21]
    rows, cols = np.indices(m["shape"]).reshape(2, -1)
    p, f = read_cells(store, m["bounds"], rows, cols, evaporation="warmth")
    e = Engine(p, ["detailed"], ["river"], ["off"])
    climate = {k: f[k][None] for k in ("tas", "pr", "pet")}
    for year in range(100):
        depth = e.year(climate)["water_depth"][0].mean(-1)
        if year == 98:
            prev = depth
    assert np.max(np.abs(e.residual())) < 1e-7
    days = np.array([c["flood_days"] for c in m["classes"]])
    assert p.habitats == [c["name"] for c in m["classes"]]
    print(
        place, rule, "land days", (p.area @ days).mean(), "centre", (p.area @ days)[220]
    )
    for kind in ("riverbank", "floodplain"):
        j = p.habitats.index(kind)
        on = p.area[:, j] > 0
        print(
            kind,
            days[j],
            on.sum(),
            "area",
            p.area[:, j].mean(),
            "centre area height depth",
            p.area[220, j],
            p.height[220, j],
            depth[220, j],
            "drift",
            np.max(abs(prev[on, j] - depth[on, j])),
        )
    return p, depth, climate, m


def compare(root, place):
    a, x, c, m = tile(root, place, "hey")
    b, y, d, n = tile(root, place, "rhs")
    assert m["bounds"] == n["bounds"] and m["classes"] == n["classes"]
    for k in c:
        np.testing.assert_array_equal(c[k], d[k])
    for kind in ("riverbank", "floodplain"):
        j = a.habitats.index(kind)
        on = (a.area[:, j] > 0) & (b.area[:, j] > 0)
        print(
            kind,
            on.sum(),
            "paired height and depth",
            *[
                np.percentile(v[on, j], [10, 50, 90])
                for v in (b.height - a.height, y - x)
            ],
        )


if __name__ == "__main__":
    for name in ("upland", "pinewood_glen", "dry_riverbank"):
        compare(Path(sys.argv[1]), name)
