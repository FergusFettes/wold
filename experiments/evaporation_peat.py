"""A file that bogs and fens are grown from, with the evaporation of sun, wind and damp in the place of warmth's (evaporation_peat.yaml): the monthly averages, and
with them which ground is tight. Squares that the grids of sun and wind miss are lent the ratio of the two at the nearest square, month by month.

uv run python experiments/evaporation_peat.py STORE IN.npz OUT.npz"""

import sys

import numpy as np
from scipy.spatial import cKDTree

from wold.grid import YEAR_DAYS
from wold.history.guard import before
from wold.sources.ground import transmissivity


def main(store: str, path: str, out: str) -> None:
    z = dict(np.load(path))
    at, warmth, sun = z["at"], z["k_pet"].astype(float), z["k_sun"].astype(float)
    r, c = at.T
    f = before(store)
    flow = transmissivity({k: np.nan_to_num(f[k][r, c]).astype(int) for k in ("bedrock_class", "superficial_class")}) * z["p_slope"][:, 0] / (2 * z["p_to_channel"])
    tight = lambda pet: flow < (z["k_pr"].astype(float) - pet).sum(1) / YEAR_DAYS / 1000  # noqa: E731
    assert np.mean(tight(warmth) != z["p_tight"][:, 0]) < 1e-4, "the rule for tight ground is not the one the file was made by"
    lost = (sun == warmth).all(1)
    near = np.flatnonzero(~lost)[cKDTree(at[~lost]).query(at[lost])[1]]
    sun[lost] = warmth[lost] * sun[near] / np.maximum(warmth[near], 1e-6)
    now = tight(sun)
    print(f"{len(at):,} squares, {lost.sum():,} lent their neighbour's ratio; mm a year by warmth {warmth.sum(1).mean():.0f}, by sun {sun.sum(1).mean():.0f}; "
          f"{(now & ~z['p_tight'][:, 0]).sum():,} turn tight and {(~now & z['p_tight'][:, 0]).sum():,} loose")  # fmt: skip
    np.savez_compressed(out, **(z | {"k_pet": sun.astype("f4"), "p_tight": now[:, None], "evaporation": "sun"}))


if __name__ == "__main__":
    main(*sys.argv[1:])
