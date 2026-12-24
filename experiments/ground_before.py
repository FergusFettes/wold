"""A national peat run on the ground as it was before peat and silt, beside the same run on today's (experiments/peat_nation.yaml, "the ground before").

uv run python experiments/ground_before.py STORE INPUTS BEFORE.npz TODAY.npz [ARM=0]"""

import sys

import numpy as np
from peat_nation import BRITAIN

from wold.store import fetch

ON = 10  # cm of peat, for a square to have any
FENS = (510, 570, 270, 340)  # km east and north


def main(store, inputs, *runs):
    arm = int(runs[2]) if len(runs) > 2 else 0
    z = np.load(inputs)
    a, b = (np.load(r) for r in runs[:2])
    if not (np.array_equal(z["at"], a["at"]) and np.array_equal(z["at"], b["at"])):
        raise ValueError("the runs are not of the same squares")
    rows, columns = z["at"].T
    high, rain, plain = np.nan_to_num(fetch(BRITAIN, "open", store).fields["elevation"])[rows, columns], z["k_pr"].sum(-1), z["floodplain"] > 0
    east, north = columns + 0.5, 1229.5 - rows
    fens = (east > FENS[0]) & (east < FENS[1]) & (north > FENS[2]) & (north < FENS[3])
    ages = a["age"]
    print("bogs alike above 20 m on", f"{((a['bog'][-1, arm] >= ON) == (b['bog'][-1, arm] >= ON))[high > 20].mean():.3%}")
    print(f"ground lower by, m, where it is: tenths {np.quantile(z['s_lower'][z['s_lower'] > 0], [0.1, 0.5, 0.9]).round(1)} on {(z['s_lower'] > 0).mean():.1%} of squares")
    where = {"above 20 m": plain & (high > 20), "dry, under 10 m": plain & (high < 10) & (rain < 800), "the Fens": plain & fens}
    for name, s in where.items():
        for run, k in (("ground as it was", a), ("today's ground", b)):
            f = k["fen"][:, arm, s]
            on = f[-1] >= ON
            first = ages[(f[:, on] >= ON).argmax(0)] if on.any() else np.array([np.nan])
            print(f"{name}, {run}: peat on {on.mean():.1%}, middle {np.median(f[-1][on]) / 100 if on.any() else 0:.2f} m, begun {np.quantile(first, [0.9, 0.5, 0.1])} years ago (tenths)")


if __name__ == "__main__":
    main(*sys.argv[1:])
