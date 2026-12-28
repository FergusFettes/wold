"""How early would peat have to stop the leak? Synthetic sensitivity for #18.

uv run python experiments/first_peat.py
"""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
from bog_set import CLOGS
from peat_early import Sloping
from perched_bogs import PET, hill, year
from tight_floor import WAYS

from wold.engine.core import _look
from wold.engine.held import PERCH_DEPTH_M
from wold.history import peat
from wold.history.nation import month

RAIN = (1000, 1100, 1200, 1400)
SLOPE = (2, 4, 6)
# Depth above which the floor closes, m. Keep a positive sink so that
# sideways water takes the same route even at negligible leak (tight_leak.py).
CUT = (np.inf, peat.BOG_M, 0.05, 0.0, -np.inf)
SHAPE = (len(CUT), len(RAIN), len(SLOPE), len(WAYS))


def grow(seed):
    arm, rain, slope, way = (v.ravel() for v in np.indices(SHAPE))
    p = hill(len(arm), 0.0)
    p = replace(p, soil_depth=p.area * peat.SOIL_M, perch=p.area * PERCH_DEPTH_M, perch_leak=p.area * 0.2,
                slope=np.tan(np.radians(np.take(SLOPE, slope)))[:, None], to_channel=np.take(WAYS, way).astype(float))
    climate = {k: np.stack([year(r, PET[1])[k] for r in np.take(RAIN, rain)]) for k in ("pr", "tas", "pet")}
    cut = np.take(CUT, arm)[:, None]
    depth = np.zeros_like(cut)
    ground = peat.ground

    def remember(metres, bare, texture):
        depth[:] = metres[0, :, None]
        return ground(metres, bare, texture)

    class Closing(Sloping):
        clayey = np.zeros_like(cut, bool)
        clogs = CLOGS
        side = 810 / _look(p.texture, (2,))[..., 0]  # hill_side.yaml, mm/day

        def _perching(self, places):
            sink, new = super()._perching(places)
            return np.where((depth > cut) & (sink > 0), 1e-12, sink), new

    with patch.object(peat, "Engine", Closing), patch.object(peat, "ground", remember):
        bog, lost = peat.bogs(p, lambda age: climate, seed=seed, washes=peat.WASHED, **month(20))
    assert lost < 1e-7 and np.isfinite(bog).all(), lost
    history = bog.reshape(-1, *SHAPE)
    # Established bog already has its own floor.
    assert np.array_equal(history[:, 0], history[:, 1])
    return history


if __name__ == "__main__":
    for seed in range(3):
        h = grow(seed)
        deep = h[-1] >= 0.4
        print(seed, "ever positive", (h > 0).any(0).sum((2, 3)).tolist(), "deep", deep.sum((2, 3)).tolist(),
              "change", (deep.astype(int) - deep[0]).sum((2, 3)).tolist(), flush=True)
