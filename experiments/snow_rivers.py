"""Snow by drawn days against snow by a month's mean: winter over summer flow at the build gauges (snow_days.yaml).

uv run python experiments/snow_rivers.py BASINS.npz RIVER_FLOWS.csv     under a minute; BASINS.npz by gauge_basins.py"""

import csv
import sys
from pathlib import Path

import numpy as np

from waited_twice import TWICE, TWICE_DAYS
from wold import rivers

ROOT = Path(__file__).parents[1]


def main(basins: str, flows: str) -> None:
    flow = {r["id"]: r for r in csv.DictReader(open(flows))}
    rows = {r["id"]: r | flow[r["id"]] for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    d = np.load(basins)
    k = np.array([str(int(i)) in rows for i in d["id"]])
    km2, ids = d["km2"][k].astype(float), [str(int(i)) for i in d["id"][k]]
    real = np.array([float(rows[i]["djf_q"]) / float(rows[i]["jja_q"]) for i in ids])
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1)
    tas, pr, pet = (np.nan_to_num(d[c].astype(float)) for c in ("tas", "pr", "pet"))
    share = np.array(list(TWICE.values()))[rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])][:, None]
    cold = km2 @ tas[:, [11, 0, 1]].mean(1) / km2.sum(1)
    edge = np.quantile(cold, (0, 0.1, 0.2, 0.5, 1))
    for rule in ("month_mean", "drawn_days"):
        q = np.where(ok[:, None], rivers.monthly_runoff(tas, pr, pet, table="simple", snow=rule), 25.0)
        f = km2 @ ((1 - share) * q + share * rivers.wait(q, TWICE_DAYS))
        model = f[:, [11, 0, 1]].mean(1) / f[:, 5:8].mean(1)
        miss = np.exp(np.abs(np.log(model / real)))
        print(f"{rule}: {len(ids)} basins, middle {np.median(miss):.3f} times out, within 1.5 {np.mean(miss <= 1.5):.0%}; Findhorn {model[ids.index('7001')]:.2f} (seen {real[ids.index('7001')]:.2f})")
        for a, b in zip(edge[:-1], edge[1:], strict=True):
            on = (cold >= a) & (cold <= b)
            print(f"  winters of {a:.1f} to {b:.1f} degC, {on.sum()} basins: {np.median(miss[on]):.3f} times out, model over seen {np.median((model / real)[on]):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
