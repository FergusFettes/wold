"""Would a mound of ground water between drains, as landsim has it (R L2 / 2T), hold dry floodplains wetter than wold does? (peat_rules.yaml)

uv run python experiments/mound.py IN-SEA.npz     from peat_nation.py sea"""

import sys
import numpy as np
import peat_nation as pn
from dataclasses import replace

from wold.engine import Engine

z = dict(np.load(sys.argv[1]))
pr, pet = z["k_pr"].sum(1), z["k_pet"].sum(1)
n = len(pr)
high = z["p_height"][:, 0]
dry = (pr < 800) & (z["floodplain"] > 0.01)
s = np.flatnonzero(dry)
s = np.sort(np.random.default_rng(0).permutation(s)[:4000])
p, _ = pn.take(z, s)
q = replace(p, habitats=["floodplain"], area=np.asarray(z["floodplain"][s])[:, None], height=np.maximum(z["s_height"][s], 0.05)[:, None])
e = Engine(q, ["simple"], ["simple"], ["off"], cover="grass", held_floodplain=True)
seep = e._seep[:, 0] / 365.25
r = pr[s] - pet[s]
print("squares", len(s), "years for water to leave sideways, tenths", np.quantile(seep, [0.1, 0.5, 0.9]).round(2))
yields = 0.1
eq = np.maximum(r, 0) / 1000 * seep / yields
print(
    "spare rain mm/yr, tenths",
    np.quantile(r, [0.1, 0.5, 0.9]).round(0),
    "level it could hold over the drain, m",
    np.quantile(eq, [0.1, 0.5, 0.9]).round(2),
    "height of plain over river",
    np.quantile(z["s_height"][s], [0.1, 0.5, 0.9]).round(2),
)
