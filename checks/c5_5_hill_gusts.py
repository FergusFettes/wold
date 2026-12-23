"""5.5 Highest gust of the winter on 14 German hills over that at their lowland neighbours, and on the 13 the rule was chosen on."""

import csv

import numpy as np

from wold.engine import storm
from wold.engine.params import VALUE

CHECK = dict(
    id="5.5", mark="typical error under 12 %, mean within 5 %", data=["checks/data/german_*.csv"],
    licence="CC BY 4.0, Deutscher Wetterdienst (gusts) and Copernicus GLO-90 (land)",
    kind="split", parts=["build", "test"], expected="typical error 12 to 14 %, mean within 5 % (experiments/hill_pairs.yaml, 3fb00a7)", levels=["full"], minutes=1,
)


def run(level, data):
    at = {r["id"]: r for r in csv.DictReader(open(data.file("german_gust_stations.csv")))}
    gust = {i: {} for i in at}
    for r in csv.DictReader(open(data.file("german_winter_gusts.csv"))):
        gust[r["id"]][r["winter"]] = float(r["gust_10m"])
    rules = {"shape": lambda r: storm.on_hill(float(r["lift"])), "altitude": lambda r: 1 + VALUE["gust_height"] * float(r["height_m"])}
    miss = {k: [] for k in rules}
    for i, r in at.items():
        if r["kind"] == "hill" and r["half"] == data.part:
            near = r["neighbours"].split()
            seen = np.mean([np.median([np.log(gust[i][w] / gust[q][w]) for w in gust[i].keys() & gust[q].keys()]) for q in near])
            for k, f in rules.items():
                miss[k].append(np.log(f(r)) - np.mean([np.log(f(at[q])) for q in near]) - seen)
    rms, mean = ({k: float(f(v)) for k, v in miss.items()} for f in (lambda v: np.sqrt(np.mean(np.square(v))), np.mean))
    return dict(value=rms["shape"], unit="log error", n=len(miss["shape"]), baseline=rms["altitude"], passed=rms["shape"] < 0.12 and abs(mean["shape"]) < 0.05,
                parts={"mean": mean["shape"], "worst": float(np.max(np.abs(miss["shape"])))},
                note="the rule by the hill's shape, which is not wold's default yet; the altitude rule is. No British hill tried")
