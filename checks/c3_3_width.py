"""3.3 Width of the water in the month of survey, on little-modified English rivers."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rivers_data import SURVEY_LICENCE, by_area, factor, in_month, network, survey  # noqa: E402

from wold import rivers  # noqa: E402

CHECK = dict(
    id="3.3", mark="70 % within a factor of 1.5", data=["checks/data/river_survey*.csv", "checks/data/network.txt"],
    licence=SURVEY_LICENCE,
    kind="split", parts=["build", "test", "sealed"], expected="FAIL: 50 to 65 %, bankfull 60 to 70 %. The survey day's flow is not known, and summer flow comes out low. With the measured width rule: FAIL, 58 to 65 %", levels=["full"], minutes=1,
)


def run(level, data):
    n = network()
    s, at, given = survey(data, n, data.part)
    b, b_at, _ = survey(data, n, "build")
    flow, mean, _ = in_month(n, at, s["month"])
    model, full = rivers.width(flow, mean), n.width(5 * n.mean)[at]
    near = lambda m, seen: float((factor(m, seen) <= 1.5).mean())  # noqa: E731
    ok = near(model, s["width_m"])
    return dict(value=ok, unit="share within a factor of 1.5", better="higher", n=len(at), baseline=near(np.median(b["width_m"]), s["width_m"]), passed=ok >= 0.7,
                parts={"middle_model_over_seen": float(np.median(model / s["width_m"])), "line_in_area": near(by_area(n, b_at, b["width_m"], at), s["width_m"]),
                       "bankfull": near(full, s["bankfull_m"]), "bankfull_middle": float(np.median(full / s["bankfull_m"])), "left_out": given - len(at)})
