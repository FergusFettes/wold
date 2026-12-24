"""The working set of bog rules on the five parts that a store holds (peat_early.yaml, "the set on mended hollows"): soils clog with age, each part drains to its own hollow and is tight or
loose by its own slope, and litter is one, or moss and other plants.

uv run python experiments/bog_set.py IN.npz STORE PARTS UNITS.npz OUT.npz PROCESSES SQUARES.npz [plants]     PARTS: a store with part_to_hollow, part_drain and part_slope"""

import functools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import peat_early
import peat_ground

from wold.history import peat
from wold.history.guard import BRITAIN, before
from wold.sources.ground import SUPERFICIAL
from wold.store import fetch

SIDE, CLOGS, PLAIN = "6", 5000.0, peat.bogs


def ground(path, parts, units, s):
    """Of each part of each square: the way to a hollow, m; the slope that with that way gives its drainage; whether it is tight; and whether there is any."""
    at, f = np.load(path)["at"][s], fetch(BRITAIN, "open", parts, groups=("parts",)).fields
    way, drain, slope = (f[k][at[:, 0], at[:, 1]].astype(float) for k in ("part_to_hollow", "part_drain", "part_slope"))
    there = np.isfinite(way) & np.isfinite(drain)
    way, drain, slope = (np.where(there, v, w) for v, w in ((way, 100.0), (drain, 0.0), (slope, 0.0)))
    return way, drain * way, peat_ground.tight(path, units, s, slope=slope), there


def one(args):
    if args[0]:
        peat.bogs = functools.partial(PLAIN, by_plant=True)
    return peat_early.one(args[1:])


def ready(path, store, parts, units, s):
    """All that the growing reads of the squares `s` beside the file `path`, by name, (squares, parts); clayey is (squares,)."""
    way, tan, tight, there = ground(path, parts, units, s)
    at = np.load(path)["at"][s]
    kinds = np.nan_to_num(before(store)["superficial_class"][at[:, 0], at[:, 1]]).astype(int)
    return {"way": way, "tan": tan, "tight": tight, "there": there, "clayey": np.isin(kinds, [SUPERFICIAL.index(k) for k in peat_early.CLAYEY])}


def grow(path, store, parts, units, s, processes, plants=False):
    """Peat, m, (centuries, squares, parts), and the parts' ways and slopes."""
    k = ready(path, store, parts, units, s)
    return grow_ready(path, k, s, processes, plants), k["way"], k["tan"]


def grow_ready(path, k, s, processes, plants=False):
    """`grow` from what `ready` gave, with no store."""
    way, tan, tight, there, many = k["way"], k["tan"], k["tight"], k["there"], k["way"].shape[1]
    clayey = np.repeat(k["clayey"], many)
    each, far, on = np.repeat(s, many), np.stack([way.ravel(), tan.ravel()], 1), np.flatnonzero(there.ravel())
    bits = np.array_split(np.random.default_rng(0).permutation(on), 4 * processes)
    bog = np.zeros((peat.START // 100, len(each)), "f4")
    with ProcessPoolExecutor(processes) as pool:
        for i, (_, b, lost) in zip(bits, pool.map(one, [(plants, path, each[i], None, SIDE, CLOGS, clayey[i], far[i], tight.ravel()[i]) for i in bits]), strict=True):
            assert lost < 1e-6 and np.isfinite(b).all()
            bog[:, i] = b
    return bog.reshape(len(bog), len(s), many)


def main(path, store, parts, units, out, processes, where, plants=""):
    t, w = time.time(), np.load(where)
    bog, way, tan = grow(path, store, parts, units, w["square"], int(processes), bool(plants))
    np.savez_compressed(out, square=w["square"], near=w["near"] if "near" in w.files else np.empty(0), bog=bog, way=way, tan=tan)
    print(f"{Path(out).stem}: {len(w['square']):,} squares, {(way > 0).shape[1]} parts, in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
