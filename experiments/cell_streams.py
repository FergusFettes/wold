"""Which stream each cell of 50 m drains to, on palimpsest's four boxes (cell_streams.yaml).

uv run python experiments/cell_streams.py OUT LINES [BOX]     LINES is the national river lines, python -m wold.rivers; WOLD_RAW_PATH set. Half a minute"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
from fine_cuts import BOXES

from wold.cut import cut
from wold.engine.stream import ACROSS, NORTH, PIXEL_M, WEST
from wold.grid import Grid
from wold.sources import Raw
from wold.store import fetch


# what holds the whole basin of the rivers there, where 15 km about does not
WIDE = {"humber": (380000, 290000, 540000, 510000), "breckland": (560000, 260000, 625000, 310000)}


def largest(lines: Path, box: tuple) -> float:
    with np.load(lines) as z:
        r, c = np.divmod(z["cell"], ACROSS)
        x, y = WEST + c * PIXEL_M, NORTH - r * PIXEL_M  # north-west corners
        on = (x >= box[0]) & (x < box[2]) & (y > box[1]) & (y <= box[3])
        return float(z["flow"][on].mean(1).max())


def main(out: str, lines: str, only: str = "") -> None:
    raw = Raw.default(download=False)
    for name, (x, y) in BOXES.items():
        if only and name != only:
            continue
        about = WIDE.get(name, (x - 15000, y - 15000, x + 20000, y + 20000))
        t, box = time.time(), (x, y, x + 5000, y + 5000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cut(Grid("EPSG:27700", 50, *box), "open", f"{out}/{name}-50m", raw, habitat_preset="mosaic", terrain="os_terrain50_smooth", water="natural", more=("streams",),
                context=Grid("EPSG:27700", 50, *about), use={"climate": ["hadukgrid"]}, overwrite=True, margin=5000)
        f = fetch(box, "open", f"{out}/{name}-50m").fields
        east, south, flow, z = (f[k] for k in ("stream_east", "stream_south", "stream_flow", "elevation"))
        land, named = f["land_fraction"] > 0.5, np.isfinite(flow)
        r, c = np.nonzero(named)
        tr, tc = r + south[r, c].astype(int), c + east[r, c].astype(int)
        inside = (tr >= 0) & (tr < z.shape[0]) & (tc >= 0) & (tc < z.shape[1])
        r, c, tr, tc = (v[inside] for v in (r, c, tr, tc))
        way = 50 * np.hypot(east, south)[named]
        own = (east == 0) & (south == 0)
        true = largest(Path(lines), box)
        print(f"{name:10} {time.time() - t:4.0f} s | named {named[land].mean():.1%} of land | with its own stream {own[land].mean():.0%}, way to it middle {np.median(way):.0f} m, longest {way.max():.0f} | "
              f"named cells name themselves {own[tr, tc].mean():.1%}, share one flow {(flow[tr, tc] == flow[r, c]).mean():.1%} | stream no higher {(z[tr, tc] <= z[r, c]).mean():.1%} | "
              f"largest flow {np.nanmax(flow):.2f} m3/s, lines {true:.2f}: {np.nanmax(flow) / true:.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
