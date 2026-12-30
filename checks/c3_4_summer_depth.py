"""3.4 Depth of the water from May to September, on little-modified English rivers, by where it was measured.

The mark was 70 % until a first score of 32 % on test. At 27 build sites surveyed twice, the surveys agree within 1.5 on 63 % of depths,
which prompted the lower mark (widths agreed on 93 %, so the mark of 3.3 stayed).
Two visits can each lie within a factor of 1.5 of a prediction yet differ by up to 2.25.
Their agreement therefore gives no hard ceiling on this score."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rivers_data import SURVEY_LICENCE, by_area, factor, in_month, network, survey  # noqa: E402

from wold import rivers  # noqa: E402

CHECK = dict(
    id="3.4", mark="50 % within a factor of 1.5, and better than one line in drained area", data=["checks/data/river_survey*.csv", "checks/data/network.txt"],
    licence=SURVEY_LICENCE,
    kind="split", parts=["build", "test", "sealed"], expected="FAIL: 35 to 50 %. A pixel's depth is a stretch's, a riffle's is shallower and a pool's deeper. With riffles and runs apart: FAIL, 37 to 43 %", levels=["full"], minutes=1,
)


def run(level, data):
    n = network()
    s, at, given = survey(data, n, data.part)
    b, b_at, _ = survey(data, n, "build")
    keep = lambda v, a: ({k: x[(v["month"] >= 5) & (v["month"] <= 9)] for k, x in v.items()}, a[(v["month"] >= 5) & (v["month"] <= 9)])  # noqa: E731
    (s, at), (b, b_at) = keep(s, at), keep(b, b_at)
    now, seen = in_month(n, at, s["month"]), s["depth_m"]
    model = np.where(s["at"] == "riffle", rivers.depth(*now, "riffle"), rivers.depth(*now))
    near = lambda m, d: float((factor(m, d) <= 1.5).mean())  # noqa: E731
    ok = near(model, seen)
    parts = {"middle_model_over_seen": float(np.median(model / seen)), "line_in_area": near(by_area(n, b_at, b["depth_m"], at), seen)}
    for name in ("riffle", "run or glide"):
        k = s["at"] == name
        parts |= {f"{name}": near(model[k], seen[k]), f"{name}_middle": float(np.median(model[k] / seen[k])), f"{name}_n": int(k.sum())}
    return dict(value=ok, unit="share within a factor of 1.5", better="higher", n=len(at), baseline=near(np.median(b["depth_m"]), seen), passed=ok >= 0.5 and ok > parts["line_in_area"], parts=parts)
