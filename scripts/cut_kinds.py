"""`wold cut` in one or more bands, which also keeps the habitat of every 50 m pixel: KINDS.npy (north up, over the box), 255 where there is none.

uv run python scripts/cut_kinds.py KINDS.npy --bbox ... [the arguments of wold cut]"""

import sys
from importlib import import_module

import numpy as np

from wold import habitat
from wold.cli import main

cut = import_module("wold.cut")  # the package gives this name to a function


def keep(path: str, bbox) -> None:
    x0, y0, x1, y1 = (int(v) for v in bbox)
    out = np.lib.format.open_memmap(path, "w+", "uint8", ((y1 - y0) // 50, (x1 - x0) // 50))
    out[:] = 255
    at, on_pixels, summarise = {}, cut._on_pixels, habitat.summarise

    def where(up, grid, f, rows, cols):
        at["r"], at["c"] = round((y1 - grid.ymax) / 50) + rows.start * f, round((grid.xmin - x0) / 50) + cols.start * f
        return on_pixels(up, grid, f, rows, cols)

    def also(px, *a, **k):
        kind = np.select([px.water > 0.5, px.bank > 0.5], [habitat.WATER, habitat.BANK], px.kind).astype("uint8")
        out[at["r"] : at["r"] + kind.shape[0], at["c"] : at["c"] + kind.shape[1]] = kind
        return summarise(px, *a, **k)

    cut._on_pixels, habitat.summarise = where, also


if __name__ == "__main__":
    keep(sys.argv[1], sys.argv[sys.argv.index("--bbox") + 1 :][:4])
    sys.argv = ["wold", "cut", *sys.argv[2:]]
    main()
