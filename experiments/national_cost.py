"""What a year of water costs for all Britain at 1 km, by steps a month (month_steps.yaml).

uv run python experiments/national_cost.py STORE [CELLS]"""

import sys
import time

import numba
import numpy as np

from wold.engine import Engine
from wold.engine.core import STEPS
from wold.engine.site import read_cells
from wold.store import fetch, load_manifest


def main(store: str, cells: str = "20000") -> None:
    bounds = load_manifest(store, "open")["bounds"]
    f = fetch(bounds, "open", store).fields
    land = (f["site_fraction[class]"][..., 1:].sum(-1) > 0) & np.isfinite(f["pr"]).all(-1)
    n, some = int(land.sum()), np.random.default_rng(0).permutation(np.flatnonzero(land))[:int(cells)]
    at = time.process_time()
    p, g = read_cells(store, bounds, some // land.shape[1], some % land.shape[1])
    print(f"{n:,} squares of land; {len(some):,} read in {time.process_time() - at:.0f} s, {(p.area > 0).sum() / len(some):.1f} habitats each; {numba.get_num_threads()} threads")
    c = {"tas": g["tas"][None], "pr": g["pr"][None], "pet": g["pet"][None]}
    for steps in (1, 2, 4, 10, 20):
        e = Engine(p, ["simple"], ["simple"], ["off"], steps=STEPS | {"simple": steps}, level="mean")
        e.year(c)
        at = time.process_time()
        for _ in range(3):
            e.year(c)
        s = (time.process_time() - at) / 3 * n / len(some)
        print(f"{steps:2d} steps a month: {s:.2f} processor seconds a year for the country, {s * 10000 / 3600:.1f} core hours for 10,000 years")


if __name__ == "__main__":
    main(*sys.argv[1:])
