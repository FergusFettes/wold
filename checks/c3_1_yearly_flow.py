"""3.1 Mean flow of rivers little changed by people."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rivers_data import LICENCE, factor, gauges, network  # noqa: E402

CHECK = dict(
    id="3.1", mark="95 % within a factor of 2", data=["checks/data/river_gauges.csv", "checks/data/network.txt"], licence=LICENCE,
    kind="split", parts=["build", "test", "sealed"], expected="92 to 97 %, on average 5 to 10 % too high; the same runoff everywhere gives about 75 %", levels=["full"], minutes=1,
)


def run(level, data):
    n = network()
    g, at, given = gauges(data, n, data.part)
    model = n.mean[at]
    miss = factor(model, g["mean_q"])
    flat = g["area_km2"] * 575.1 / 31_556.952  # Britain's mean runoff, mm, from the national cut
    ok = float((miss <= 2).mean())
    return dict(value=ok, unit="share within a factor of 2", better="higher", n=len(at), baseline=float((factor(flat, g["mean_q"]) <= 2).mean()), passed=ok >= 0.95,
                parts={"middle_model_over_seen": float(np.median(model / g["mean_q"])), "within_1.25": float((miss <= 1.25).mean()), "not_on_a_river": given - len(at)})
