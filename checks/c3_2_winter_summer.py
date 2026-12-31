"""3.2 December to February flow over June to August flow."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rivers_data import LICENCE, beside, factor, gauges, months, network  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

CHECK = dict(
    id="3.2", mark="the middle river within a factor of 1.3, and two in three within 1.5", data=["checks/data/river_gauges.csv", "checks/data/network.txt", "checks/data/below_towns.csv"], licence=LICENCE,
    kind="split", parts=["build", "test", "sealed"], expected="FAIL: about 2 to 3 times too large, worst on chalk. Written after seeing one box, where February was 14 times September. With water waiting in the rock: 1.25 to 1.35, on the edge", levels=["full"], minutes=1,
)


def run(level, data):
    n, seen, model = network(), {}, {}
    for part in dict.fromkeys(("build", data.part)):  # the part asked for comes last: g and at are read after the loop
        g, at, _ = gauges(data, n, part)
        seen[part] = g["djf_q"] / g["jja_q"]
        model[part] = n.flow[at][:, [11, 0, 1]].mean(1) / n.flow[at][:, 5:8].mean(1)
    miss = factor(model[data.part], seen[data.part])
    one = factor(np.median(seen["build"]), seen[data.part])  # the same ratio everywhere
    real, own = months(data.part, g["id"]), n.flow[at]
    month = None if real is None else np.abs(own / own.mean(1, keepdims=True) - real / real.mean(1, keepdims=True)).mean(1)
    out = None if month is None else float(np.nanmedian(month))
    again = beside(data, g["id"], lambda on: {"times_out": float(np.median(miss[on])), "within_1.5": float((miss[on] <= 1.5).mean()), "each_month_out_by_share_of_mean": None if month is None else float(np.nanmedian(month[on]))})
    middle, within = float(np.median(miss)), float((miss <= 1.5).mean())
    return dict(value=middle, unit="times out, middle river", n=len(miss), baseline=float(np.median(one)), passed=middle <= 1.3 and within >= 2 / 3,
                parts={"within_1.5": within, "each_month_out_by_share_of_mean": out, "middle_model_over_seen": float(np.median(model[data.part] / seen[data.part])), "rank_correlation": float(spearmanr(model[data.part], seen[data.part])[0])} | again)
