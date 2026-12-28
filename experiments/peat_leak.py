"""Can a gradual fall in leakage do what an abrupt stop did in first_peat?"""

import numpy as np
from first_peat import PET, RAIN, panel

# Reference, linear declines over 5 and 1 cm, immediate tenfold cut and near closure.
ARMS = ("unchanged", "5 cm", "1 cm", "tenth", "trace")


def leak(sink, depth, arm):
    fraction = np.choose(
        arm,
        [
            1.0,
            1 - depth / 0.05,
            1 - depth / 0.01,
            np.where(depth > 0, 0.1, 1.0),
            np.where(depth > 0, 0.0, 1.0),
        ],
    )
    # A zero sink would also redirect sideways water. Keep the mineral route
    # until the engine replaces it with the bog floor.
    return np.where(sink > 0, np.maximum(1e-12, sink * fraction), sink)


if __name__ == "__main__":
    print(ARMS, RAIN, flush=True)
    for seed in range(3):
        for demand in PET:
            h = panel(seed, demand, len(ARMS), leak)
            deep = (h[-1] >= 0.4).astype(int)
            print(
                seed,
                demand,
                "reference",
                deep[0].sum((1, 2)).tolist(),
                "change",
                (deep[1:] - deep[0]).sum((2, 3)).tolist(),
                flush=True,
            )
