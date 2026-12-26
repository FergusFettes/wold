"""Does the mended rate down through marsh clay (d6eed7d) change which ground is tight? (marsh_clay.yaml). Needs no maps.

uv run python experiments/marsh_clay.py"""

import numpy as np

from wold.history.guard import LAID
from wold.sources import ground

CLAY, WAS = "marine_estuarine", (1.7e-6, 7e-6, 2.8e-5)  # m a day, as from 4ad120b to d6eed7d
new = dict(ground.DRIFT_DOWN)
old = new | {CLAY: WAS}
rock, drift = map(np.ravel, np.meshgrid(np.arange(len(ground.ROCK_UNITS)), np.arange(len(ground.DRIFT_UNITS)), indexing="ij"))
blanked = np.where(np.isin(drift, [ground.DRIFT_UNITS.index(v) for v in LAID]), 0, drift)  # as peat_ground.py and bog_by_cell.py have it
fall, spare = np.meshgrid(np.logspace(-6, -1, 400), np.linspace(-0.001, 0.008, 400))  # slope over twice the way; m a day


def tight(down, level, drift):
    ground.DRIFT_DOWN = down
    own, below, through = (v[:, None, None] for v in ground.flows(rock, drift, level))
    return own * fall + np.minimum(below * fall, through) < spare


for i, level in enumerate(ground.LEVELS):
    kinds = [ground.DRIFT_UNITS[k] for k in np.unique(drift[(tight(old, level, drift) != tight(new, level, drift)).any((1, 2))])]
    print(f"{level}: drift laid since the ice left out, {(tight(old, level, blanked) != tight(new, level, blanked)).sum()} of {rock.size * fall.size:,} cases change; "
          f"left in, only {kinds or 'none'}, where the spare rain is within {(new[CLAY][i] - WAS[i]) * 365250:.1f} mm a year of what is carried")
