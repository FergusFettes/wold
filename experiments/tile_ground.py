"""The test tile's ground through time, joined up: climate by century, recorded years dealt on it, peat and sea that grow (wold.exchange).

uv run python experiments/tile_ground.py STORE IN-SEA.npz RUN.npz START YEARS     WOLD_RAW_PATH set. Bare crowns; prints cost and what each century's ground is like"""

import sys
import time

import numpy as np

from wold.exchange import Dealt, MapGround, aged
from wold.history.grown import Grown
from wold.sources import Raw

TILE = (320000, 540000, 370000, 590000)


def tile(store, inputs, run, start: int, years: int, block: int = 1, water_steps: int = 4, rivers=None, seed: int = 0, worked: int = 100, held: int = 1) -> MapGround:
    rows, columns = (g := MapGround(store, TILE)).at[0] + g.grid.y0, g.at[1] + g.grid.x0
    weather = Dealt(Raw.default(download=False), rows, columns, g.fields["dtr"], aged(store, TILE, g.at, start), years, seed)
    return MapGround(store, TILE, block, weather, water_steps, Grown.read(inputs, run, rows, columns, start), rivers, worked=worked, held=held)


def main(store, inputs, run, start: str, years: str) -> None:
    t = time.time()
    g = tile(store, inputs, run, int(start), int(years), 10)
    print(f"made in {time.time() - t:.0f} s")
    for y in range(0, int(years), 10):
        t = time.time()
        f = g.forcing(range(y, y + 10))
        g.accept(y + 9, {"crown_cover": np.full((*g.grid.shape, len(g.classes)), 0.5, "f4")})
        if y % 100 == 0:
            share = f["site_fraction"][-1]
            wet = (f["wetness"][-1] * share).sum(-1)[g.at].mean()
            print(f"{g.age:,} years ago: {(time.time() - t) / 10:.3f} s a year; {f['tas'].mean():.1f} degrees, {f['pr'].sum(-1).mean():.0f} mm; bog on {g.wet.mean():.0%} of squares, "
                  f"sea over {0 if g.head is None else g.drowned.mean():.1%} of floodplains; wetness {wet:.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
