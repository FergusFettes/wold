"""Water a soil holds for plants, from measured values by texture. Not the engine's default, which is awc_mm_m.

Total available water, % by volume of the fine earth: Agricultural Land Classification of England and Wales (JP069, 2025),
table 14, from about 3,600 undisturbed cores in over 1,000 profiles (Hall et al. 1977 and later). It is what is held between
0.05 bar (0.10 in sands) and 15 bar. Stones take their own values, table 15. The table gives no scatter; `structure` spans it.
"""

from __future__ import annotations

import numpy as np

TOPSOIL_M = 0.3  # prior: depth given the topsoil value
# texture: (class read in the table, topsoil, subsoil of good, moderate and poor structure). Matching wold's American class names
# to British ones is a prior; "loam" has no British class.
TABLE = {
    "sand": ("medium sand", 12, 7, 7, 7),
    "loamy_sand": ("loamy medium sand", 13, 12, 9, 9),
    "sandy_loam": ("medium sandy loam", 17, 17, 15, 11),
    "loam": ("medium sandy silt loam", 19, 19, 17, 15),
    "silt_loam": ("silt loam", 23, 23, 22, 15),
    "clay_loam": ("clay loam", 18, 21, 16, 12),
    "silty_clay": ("silty clay", 17, 21, 15, 12),
    "clay": ("clay", 17, 21, 16, 13),
}
COARSE = {"sand", "loamy_sand"}  # their subsoils count for a fifth less (p. 52)
STRUCTURE = ("good", "moderate", "poor")
HARD_STONE, CHALK = 1.0, 10.0  # table 15, called tentative there


def available_water(texture: str, depth, structure: str = "moderate", stones: float = 0.0, on_chalk: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """mm held in the topsoil and below it, for a soil of `depth` m. `stones`: share of the volume that is hard stone.
    `on_chalk`: what lies under the topsoil is chalk."""
    _, top, *sub = TABLE[texture]
    sub = CHALK if on_chalk else sub[STRUCTURE.index(structure)] * (0.8 if texture in COARSE else 1.0)
    depth = np.asarray(depth, float)
    mm = lambda percent, m: 10 * (percent * (1 - stones) + HARD_STONE * stones) * m  # noqa: E731
    return mm(top, np.minimum(depth, TOPSOIL_M)), mm(sub, np.maximum(depth - TOPSOIL_M, 0))
