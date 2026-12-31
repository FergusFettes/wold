"""Does snow melt too slowly for the rivers? Winter over summer flow of the build gauges, with the engine's melt set from outside.

uv run python experiments/river_snow.py MELT     mm a degree-day; one value a run, as the engine compiles it in

The engine takes ForClim's 0.5. Measured values are mostly 2 to 6 (Hock 2003, as cited in The Cryosphere 17:211, 2023). Snow then lies into summer: the Findhorn
runs 2.7 times more in winter than in summer and the model gives 1.0.
Written before the run. At 4 the Findhorn comes to 2 to 3, the coldest fifth of basins from two times out to within 1.4, the lowland ones do not move, and the middle
error over all build gauges falls from 1.26 to about 1.2. Between 3 and 6 little changes, as nearly all snow then goes in the month after it falls.

What came out, 195 build gauges: how many times out the middle one is; the coldest tenth, and its model over seen; the Findhorn
melt 0.5: 1.260 | 1.40, 0.77 | 1.00     2: 1.241 | 1.35, 1.01 | 1.62     3: 1.247 | 1.29, 1.05 | 1.90     4: 1.240 | 1.29, 1.10 | 2.11     6: 1.237 | 1.27, 1.18 | 2.40
Right: the cold basins gain, the mild ones do not move, the Findhorn comes above 2 at 4. Wrong: over all gauges the gain is small, 1.26 to 1.24, not 1.2, and
the coldest tenth was 1.4 times out, not two. The Findhorn is still short of 2.73, so slow melt is a part of its trouble and not the whole.

wold then changed the engine: Engine(melt="degree_days") at a measured rate, counting thaws that a month's mean hides, brings the Findhorn to 2.39. This script sets
the old rule's number; it cannot be run on the present code."""

import csv
import os
import sys
import tempfile
from pathlib import Path

os.environ["NUMBA_CACHE_DIR"] = tempfile.mkdtemp()  # a kept compilation would hold another value

import numpy as np  # noqa: E402

from waited_twice import TWICE, TWICE_DAYS  # noqa: E402
from wold import rivers  # noqa: E402
from wold.engine import water  # noqa: E402

ROOT, MELT = Path(__file__).parents[1], float(sys.argv[1])
water.MELT = MELT  # nothing is compiled yet, so this is the value that goes in
melted = water._snow(100.0, 0.0, 1.0, 1.0, 5.5)
assert abs(melted[1] - min(MELT * 2 * 30.5, 100)) < 1e-6, melted  # a month at 1 C, 2 above where melt starts
flow = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/raw/nrfa/river_flows.csv"))}
rows = {r["id"]: r | flow[r["id"]] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
d = np.load(ROOT / "out/rivers/basins.npz")
k = np.array([str(int(i)) in rows for i in d["id"]])
km2, ids = d["km2"][k].astype(float), [str(int(i)) for i in d["id"][k]]
real = np.array([float(rows[i]["djf_q"]) / float(rows[i]["jja_q"]) for i in ids])
ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
tas, pr, pet = (np.nan_to_num(d[c].astype(float)) for c in ("tas", "pr", "pet"))
q = np.where(ok[:, None], rivers.monthly_runoff(tas, pr, pet, table="simple"), 25.0)
share = np.array(list(TWICE.values()))[rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])][:, None]
f = km2 @ ((1 - share) * q + share * rivers.wait(q, TWICE_DAYS))
model = f[:, [11, 0, 1]].mean(1) / f[:, 5:8].mean(1)
cold = km2 @ tas[:, [11, 0, 1]].mean(1) / km2.sum(1)
miss = np.exp(np.abs(np.log(model / real)))
line = f"melt {MELT}: all {len(ids)}: middle {np.median(miss):.3f}, within 1.5 {np.mean(miss <= 1.5):.0%}"
edge = np.quantile(cold, (0, .1, .2, .5, 1))
for a, b in zip(edge[:-1], edge[1:], strict=True):
    on = (cold >= a) & (cold <= b)
    line += f" | winter {a:.1f} to {b:.1f} C ({on.sum()}): {np.median(miss[on]):.2f}, model over seen {np.median((model / real)[on]):.2f}"
at = ids.index("7001")
print(line, f"| Findhorn {model[at]:.2f} (seen {real[at]:.2f})")
