"""Which squares are tight when the rock below the drift is counted (peat_early.yaml), and how many dated peats have such ground near.

uv run python experiments/peat_ground.py IN.npz UNITS.npz     the check, for low, middle and high flows of the drift"""

import sys

import numpy as np
import peat_dates

from wold.history.guard import LAID
from wold.sources.ground import DRIFT_UNITS, LEVELS, SUPERFICIAL, flows


def tight(path, units, s, level="middle", slope=None):
    """True where drift and rock side by side carry less than the spare rain. Drift laid since the ice is left out.
    `slope`, rise over run of each part of each square, (squares, parts), judges the parts one by one."""
    z, u = np.load(path), np.load(units)
    r, c = z["at"][s].T
    rock, drift = (
        np.where(u[k][r, c] == 255, 0, u[k][r, c]).astype(int)
        for k in ("rock_unit", "drift_unit")
    )
    drift = np.where(np.isin(drift, [DRIFT_UNITS.index(v) for v in LAID]), 0, drift)
    own, below, down = flows(rock, drift, level)
    spare = (z["k_pr"][s] - z["k_pet"][s]).sum(1) / 365.25 / 1000
    if slope is not None:
        own, below, down, spare = (v[:, None] for v in (own, below, down, spare))
    fall = z["p_slope"][s, 0] / (2 * z["p_to_channel"][s]) if slope is None else slope / (2 * z["p_to_channel"][s][:, None])
    return own * fall + np.minimum(below * fall, down) < spare


if __name__ == "__main__":
    path, units = sys.argv[1:]
    z = np.load(path)
    assert tuple(DRIFT_UNITS[: len(SUPERFICIAL)]) == tuple(SUPERFICIAL)
    r = peat_dates.records()
    near, every = peat_dates.around(z["at"], r["x"], r["y"]), np.arange(len(z["at"]))
    for name, t in {
        "now": z["p_tight"][:, 0],
        **{v: tight(path, units, every, v) for v in LEVELS},
    }.items():
        has = np.append(t, False)[near].any(1)
        if name == "now":
            on = has
        print(
            f"{name}: tight {100 * t.mean():.0f} % of squares; dated peats with tight ground among nine {100 * has[(near >= 0).any(1)].mean():.0f} % of {(near >= 0).any(1).sum()}, {100 * has[on].mean():.0f} % of the {on.sum()} that have it now"
        )
