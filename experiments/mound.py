"""Would a mound of ground water between drains, as landsim has it (R L2 / 2T), hold dry floodplains wetter than wold does? (peat_rules.yaml)

uv run python experiments/mound.py IN-SEA.npz     from peat_nation.py sea"""

import sys
from dataclasses import replace

import numpy as np
import peat_nation as pn

from wold.engine import Engine

z = dict(np.load(sys.argv[1]))
rain, thirst = z["k_pr"].sum(1), z["k_pet"].sum(1)
dry = np.flatnonzero((rain < 800) & (z["floodplain"] > 0.01))
s = np.sort(np.random.default_rng(0).permutation(dry)[:4000])
p, _ = pn.take(z, s)
p = replace(p, habitats=["floodplain"], area=np.asarray(z["floodplain"][s])[:, None], height=np.maximum(z["s_height"][s], 0.05)[:, None])
leaves = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", held_floodplain=True)._seep[:, 0] / 365.25
tenths = lambda v: np.quantile(v, [0.1, 0.5, 0.9]).round(2)  # noqa: E731
print(f"{len(s)} squares; years for water to leave sideways, tenths {tenths(leaves)}; rain over evaporation, mm a year {tenths((rain - thirst)[s])}; plain over river, m {tenths(z['s_height'][s])}")
