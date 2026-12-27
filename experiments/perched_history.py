"""Separate today's sideways drainage speed from faster drainage in the past.

NUMBA_NUM_THREADS=1 uv run python experiments/perched_history.py
"""

import numpy as np
from perched_parts import fifths, grow, weighted

from wold.settings import PROFILES


def main():
    degrees, ways, tan, soils, climate = fifths()
    middle = PROFILES["integration"].perched
    clayey = np.zeros(len(tan), bool)
    for seed in range(3):
        gains = {}
        for texture in (True, False):
            for history in (False, True):
                bog = np.stack([
                    grow(q, climate, clayey, seed, texture=texture, history=history)
                    for q in soils
                ])
                assert not bog[0].any(), "free ground grew bog"
                extra = weighted(bog, tan, middle) - bog[0]
                gains[texture, history] = extra.reshape(2, len(degrees), len(ways))
        slow, slow_past = gains[True, False], gains[True, True]
        fast, fast_past = gains[False, False], gains[False, True]
        for label, delta in (
            ("texture constant", slow),
            ("speed alone", fast - slow),
            ("history at texture", slow_past - slow),
            ("history at 6 m/day", fast_past - fast),
            ("interaction", (fast_past - fast) - (slow_past - slow)),
            ("both", fast_past - slow),
        ):
            print(seed, label, "warmth then sun, points over fifths",
                  (100 * delta.mean(-1)).round(1).tolist(),
                  "at 140 m", (100 * delta[..., ways.index(140)]).round(1).tolist(), flush=True)


if __name__ == "__main__":
    main()
