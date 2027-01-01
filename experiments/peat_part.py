"""Guard: peat of any kind, mapped or dug, is read on the building squares of checks/data/peat_map.npz and nowhere else. A store's "open" is a different split."""

from pathlib import Path

import numpy as np

CHECKS = Path(__file__).parents[1] / "checks/data"


def building(row, col):
    """True on building squares, less the 10 km squares whose depth probes are sealed."""
    row, col = np.asarray(row), np.asarray(col)
    with np.load(CHECKS / "peat_map.npz") as m, np.load(CHECKS / "peat_depth.npz") as d:
        part, kept = m["part"][row, col], np.unique(d["square"][d["part"] == 3])
    return (part == 1) & ~np.isin(
        [f"{c // 10}_{(1229 - r) // 10}" for r, c in zip(row, col, strict=True)], kept
    )


def only_building(row, col):
    bad = int((~building(row, col)).sum())
    if bad:
        raise PermissionError(
            f"peat asked for on {bad} squares outside the peat map's building part"
        )
