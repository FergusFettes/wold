"""Separate the change of floor from the change of leak in pan_nation.py leaks.

uv run python experiments/tight_floor.py [middle]
"""

import sys
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from peat_early import Sloping
from perched_bogs import both, hill
from perched_parts import grow

from wold.engine.held import PERCH_DEPTH_M
from wold.history import peat

# Thick clayey till bounds from hill_ground.yaml and their geometric middle.
LEAKS = (0.0, 1e-12, *np.geomspace(0.02, 0.2, 3))
SLOPES = (1, 6)
WAYS = (560, 280, 140, 70, 35)


def panel(rains):
    # First arm reproduces tight ground. Cross both depths with all five leaks.
    shape = (1 + 2 * len(LEAKS), len(rains), len(SLOPES), len(WAYS))
    arm, rain, slope, way = (v.ravel() for v in np.indices(shape))
    depth = np.where(arm <= len(LEAKS), peat.SOIL_M, PERCH_DEPTH_M)
    leak = np.take(LEAKS, (arm - 1) % len(LEAKS))
    p = hill(len(arm), 0.0)
    p = replace(
        p,
        soil_depth=p.area * peat.SOIL_M,
        tight=(arm == 0)[:, None],
        perch=depth[:, None],
        perch_leak=np.where(leak > 0, leak, 1.0)[:, None],
        slope=np.tan(np.radians(np.take(SLOPES, slope)))[:, None],
        to_channel=np.take(WAYS, way).astype(float),
    )
    climate = both(np.take(rains, rain))
    for k in ("tas", "pr"):
        climate[k] = climate[k][0]
    return p, climate, shape, leak


def main():
    rains = {(): (900, 1900), ("middle",): (1400,)}[tuple(sys.argv[1:])]
    p, climate, shape, leak = panel(rains)
    original = Sloping._perching

    def perching(self, ground):
        # The engine requires positive leaks. Close the selected sinks after
        # it lays the slab, on every reshape. Leave established bog alone.
        sink, places = original(self, ground)
        return np.where(leak[:, None] == 0, 0.0, sink), places

    with patch.object(Sloping, "_perching", perching):
        for seed in range(3):
            clay = np.ones(len(leak), bool)  # till in peat_early.CLAYEY
            bog = grow(p, climate, clay, seed).reshape(2, *shape)
            assert np.array_equal(bog[:, 0], bog[:, 1])
            for air, rows in zip(("warmth", "sun"), bog, strict=True):
                counts = rows[1:].reshape(2, len(LEAKS), len(rains), -1).sum(-1)
                print(seed, air, counts.tolist(), flush=True)


if __name__ == "__main__":
    main()
