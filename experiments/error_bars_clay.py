"""The clay's share of error_bars.yaml: how far the unknowns spread wold's wet days at 57 undrained places, which of them does it, and what the wells leave. Building wells, in copyright: no single place's value is told.

PATHS = WELLS STORE UNITS LINES as wet_layer.py. WOLD_RAW_PATH set, NUMBA_NUM_THREADS=1.
uv run python experiments/error_bars_clay.py grow PATHS OUT.npz N CORES      no well's days read
uv run --with scikit-learn python experiments/error_bars_clay.py read PATHS OUT.npz"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent))
import wet_days as wd  # noqa: E402
import wet_layer as wl  # noqa: E402

INPUTS = {"leak": (0.05, 10.0, True), "depth": (0.25, 0.8, False), "ditch to ditch": (5.0, 500.0, True), "side": (0.09, 6.0, True), "thirst": (0.8, 1.2, False), "rain": (0.97, 1.08, False)}
SIDE = None


def values(u):
    return {k: lo * (hi / lo) ** x if ratio else lo + (hi - lo) * x for (k, (lo, hi, ratio)), x in zip(INPUTS.items(), np.asarray(u).T, strict=True)}


class Wells:
    def __init__(self, paths):
        wells, *rest = paths
        self.rows = [r for r in wd.wells(wells, True) if r["land_use"] != "wood" and r["kind"] != "wood"]
        self.s = wd.Side(self.rows, *rest)
        self.on = np.array([r["remark"] == "" for r in self.rows])
        self.at = np.array([self.s.at.index(r["place"]) for r in self.rows])
        self.here = np.unique(self.at[self.on])
        self.unit, self.square = wl.unit(self.s.drift, self.s.rock), self.s.square[self.here]
        self.layer = np.isin(self.unit[self.here], wl.TIGHT) & ~np.isin(self.s.land[self.here], ("riverbank", "floodplain"))

    def mean(self, v):
        return np.stack([v[self.on & (self.at == i)].mean(0) for i in self.here])

    def told(self, v):
        s, p, g = self.s, self.s.p, self.s.g
        try:
            q = wl.layered(p, self.unit, v["leak"], v["depth"])
            s.p = replace(q, slab_length=np.full(q.area.shape, v["ditch to ditch"]), slab_k=np.full(q.area.shape, v["side"]))
            s.g = g | {"pet": g["pet"] * v["thirst"], "pr": g["pr"] * v["rain"]}
            return self.mean(s.of(self.rows, s.days(**wl.HOW)[0]))
        finally:
            s.p, s.g = p, g


def start(paths):
    global SIDE
    SIDE = Wells(paths)


def one(u):
    return SIDE.told({k: float(x[0]) for k, x in values(u[None]).items()})


def grow(paths, out, n, cores):
    t, u = time.time(), qmc.Sobol(len(INPUTS), seed=21).random(int(n))
    with ProcessPoolExecutor(int(cores), initializer=start, initargs=(paths,)) as pool:
        y = np.stack(list(pool.map(one, u, chunksize=4)))
    np.savez_compressed(out, u=u, y=y)
    print(f"{n} draws in {time.time() - t:.0f} s; mean days within 40 and 70 cm, 5 to 95 %: {np.percentile(y.mean(1), [5, 50, 95], 0).round().T.tolist()}")


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "grow":
        grow(a[:4], *a[4:])
