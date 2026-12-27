"""Does the working bog's faster sideways drainage leave enough water over a pan?

uv run python experiments/perched_parts.py
"""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
from bog_set import CLOGS, SIDE
from peat_early import Sloping
from perched_bogs import PET, both, hill

from wold.engine.core import Engine, _look
from wold.engine.held import PERCH_DEPTH_M, PERCH_LEAKS, PERCH_MIDDLE, perch_shares
from wold.history import peat
from wold.history.nation import month
from wold.settings import PROFILES


def grow(p, climate, clayey, seed, working=True, *, texture=False, history=True):
    """Both evaporations together. With working=False the plain engine ignores both switches."""
    class Working(Sloping):
        side = 1.0 if texture else float(SIDE) * 1000 / _look(p.texture, (2,))[..., 0]
        clogs = CLOGS if history else None

    Working.clayey = clayey[:, None]
    with patch.object(peat, "Engine", Working if working else Engine):
        bog, lost = peat.bogs(p, lambda age: climate, len(PET), seed=seed, washes=peat.WASHED, **month(20))
    assert lost < 1e-7 and np.isfinite(bog).all(), lost
    return bog[-1] >= peat.BOG_M


def weighted(bog, slope, middle):
    """First row without a layer, then one per leak. Count bog before averaging over soils."""
    share = perch_shares(slope, middle)
    return (1 - share.sum(0)) * bog[0] + (share[:, None, :] * bog[1:]).sum(0)


def fifths():
    # Made-up fifths, from farthest to nearest hollow. Repeat at each slope.
    degrees = (3, 6, 11)
    ways = (560, 280, 140, 70, 35)
    tan = np.repeat(np.tan(np.radians(degrees)), len(ways))
    n = len(tan)
    p = replace(hill(n, 0.0), slope=tan[:, None], to_channel=np.tile(ways, len(degrees)).astype(float))
    climate = both([1900.0] * n)
    climate["tas"] = climate["tas"][0]
    climate["pr"] = climate["pr"][0]
    soils = [p] + [replace(p, perch=np.full_like(p.area, PERCH_DEPTH_M), perch_leak=np.full_like(p.area, leak)) for leak in PERCH_LEAKS]
    return degrees, ways, tan, soils, climate


def main():
    degrees, ways, tan, soils, climate = fifths()
    n = len(tan)
    middle = PROFILES["integration"].perched
    for seed in range(3):
        bog = np.stack([grow(q, climate, np.zeros(n, bool), seed) for q in soils])
        plain = np.stack([grow(q, climate, np.zeros(n, bool), seed, working=False) for q in soils])
        change = (weighted(bog, tan, middle) - weighted(plain, tan, middle)).reshape(2, len(degrees), -1)
        print(seed, "working less texture, mean and at 140 m", change.mean(-1).round(3).tolist(), change[..., 2].round(3).tolist())
        for leak in PERCH_MIDDLE:
            extra = (weighted(bog, tan, leak) - bog[0]).reshape(2, len(degrees), len(ways))
            print(seed, leak, "extra by warmth and sun", extra.mean(-1).round(3).tolist())
            if leak == middle:
                print("without", bog[0].reshape(2, len(degrees), -1).mean(-1).tolist(), "extra by fifth", extra.round(3).tolist())


if __name__ == "__main__":
    main()
