"""Is a small cell's valley dry because the slopes that fed it are now other cells? Each habitat of a 1 km square run by itself, against the square whole (cell_rivers.yaml).

uv run python experiments/cell_alone.py FOLDER NATION LINES NAMES     as cell_rivers.py"""

import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
from cell_rivers import run, years

from wold.engine import Record
from wold.engine.params import SQUARE_M
from wold.engine.site import read_cells
from wold.engine.stream import limits
from wold.sources import Raw
from wold.store import fetch, load_manifest


def alone(p, plain):
    """Every habitat of every place as a place of its own, whole; the plain keeps the width it had."""
    n, h = p.area.shape
    out = {f.name: np.repeat(v, h, 0) for f in fields(p) if isinstance(v := getattr(p, f.name), np.ndarray) and len(v) == n}
    return replace(p, names=[f"{i}_{k}" for i in range(n) for k in range(h)], **out | {"area": np.tile(np.eye(h), (n, 1)), "plain_m": np.repeat(plain, h)})


def main(folder, nation, lines, names):
    raw = Raw.default(download=False)
    for name in names.split(","):
        one, store = years(name, raw), Path(folder) / f"{name}-1000m"
        m = load_manifest(store, "open")
        f = fetch(m["bounds"], "open", store).fields
        share, soil = f["site_fraction[class]"], [not c["treeless"] for c in m["classes"]]
        r, c = np.nonzero((share[..., soil].sum(-1) > 0) & np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["pet"].sum(-1)))
        p, g = read_cells(store, m["bounds"], r, c)
        land, t = share[r, c][:, soil].sum(-1), limits(p, m["bounds"], 1000, r, c, Record.of([one]), Path(lines), Path(nation), raw)
        h = p.area.shape[1]
        q = alone(p, SQUARE_M * p.area[:, p.habitats.index("floodplain")])
        whole = run(p, g, land, t, one, "lent")[1]
        t.index, t.near = np.repeat(t.index, h), np.repeat(t.near, h)
        split = run(q, {k: np.repeat(v, h, 0) for k, v in g.items()}, (p.area * land[:, None]).ravel() + 1e-12, t, one, "lent")[1]
        for k in ("floodplain", "valley_floor"):
            j = p.habitats.index(k)
            w = p.area[:, j] * land
            if w.sum():
                a, b = (float((d.mean(0) * w).sum() / w.sum()) for d in (whole[:, :, j], split[:, j::h, j]))
                print(f"{name:10s} {k:12s} summer water {a:.2f} m down in the whole square, {b:.2f} by itself")


if __name__ == "__main__":
    main(*sys.argv[1:])
