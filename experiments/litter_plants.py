"""Bog litter as moss and other plants, each rotting by its own warmth, beside one litter at one speed (peat_early.yaml, "litter by plant").

uv run python experiments/litter_plants.py grow IN.npz STORE UNITS.npz FIFTHS.npz OUT.npz PROCESSES [HOW_MANY]     the run `fifths` again, on HOW_MANY of its squares or on all"""

import functools
import sys
import time
from pathlib import Path

import numpy as np
import peat_early
import peat_ground
import peat_parts
import peat_streams

from wold.history import peat

ONE, PLAIN = peat_early.one, peat.bogs


def by_plant(args):
    peat.bogs = functools.partial(PLAIN, by_plant=True)
    return ONE(args)


def grow(path, store, units, was, out, processes, many="0"):
    t, d, z = time.time(), dict(np.load(was)), np.load(path)
    i = np.arange(len(d["square"]))
    if int(many):
        i = np.sort(np.random.default_rng(1).permutation(i)[: int(many)])
    s = d["square"][i]
    tight = peat_ground.tight(path, units, s, slope=peat_streams.parts(z["at"][s], peat_parts.MANY)[1])
    assert np.array_equal(peat_parts.grow(path, store, s[:10], int(processes), tight[:10]), d["bog"][:, i[:10]])  # the run held against is the one named
    peat_early.one = by_plant
    new = peat_parts.grow(path, store, s, int(processes), tight)
    np.savez_compressed(out, square=s, bog=new)
    np.savez_compressed(Path(out).with_name(Path(out).stem + "-before.npz"), square=s, bog=d["bog"][:, i])
    print(f"{Path(out).stem}: {len(s):,} squares in {time.time() - t:.0f} s")


if __name__ == "__main__":
    {"grow": grow}[sys.argv[1]](*sys.argv[2:])
