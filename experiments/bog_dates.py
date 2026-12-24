"""When bogs began, by place, over several draws of weather and two depths of the top layer: how firm bog_history.py's figures on dates are.

uv run python experiments/bog_dates.py STORE LINES BASES.csv TOP_M SEED [SEED ...]     build part only"""

import csv
import sys
from dataclasses import replace

import numpy as np
from bog_history import BOG_M, SOIL, TREES, begun, grow, soils
from bog_start import places
from wold.history.climate import Past
from scipy.stats import spearmanr
from wet_ground import ROOT

from wold.store import fetch


def main(store: str, lines: str, bases: str, top: str, *seeds: str) -> None:
    f = fetch([0, 0, 660_000, 1_230_000], "open", store).fields
    part = {(r["lon"], r["lat"]): r for r in csv.DictReader(open(ROOT / "checks/data/peat_bases_split.csv"))}
    rows = [(1229 - int(float(q["y"])) // 1000, int(float(q["x"])) // 1000, int(q["place"]), float(r["age_cal_bp"]))
            for r in csv.DictReader(open(bases)) if (q := part.get((r["lon"], r["lat"]))) and q["part"] == "build"]
    rows = [r for r in rows if np.isfinite(f["pr"][r[0], r[1]].sum())]
    at = np.unique([r[:2] for r in rows], axis=0)
    square = {tuple(v): i for i, v in enumerate(at)}
    p, k = places(store, at[:, 0], at[:, 1], lines)
    past = Past(k, at[:, 1] * 1000 + 500.0, (1229 - at[:, 0]) * 1000 + 500.0)
    names = sorted({r[2] for r in rows})
    old = np.array([max(r[3] for r in rows if r[2] == n) for n in names])
    mine = [[square[r[:2]] for r in rows if r[2] == n] for n in names]
    runs = TREES | SOIL if float(top) == 0.2 else {"open ground": TREES["open ground"]}
    runs = {n: v for n, v in runs.items() if n not in ("closed wood", "moss from the first year")}
    for seed in map(int, seeds):
        peat, _ = grow(p, past.at, runs, soils(store, at, replace(p, bog=None, tight=None), k["tas"].mean(-1)), float(top), seed=seed)
        for c, name in enumerate(runs):
            first = begun(peat[:, c])
            start = np.array([np.nanmax(first[i]) if np.isfinite(first[i]).any() else np.nan for i in mine])
            ok = np.isfinite(start)
            lead = (start - old)[ok]
            print(f"top {top} seed {seed} {name:32s}: {ok.sum()} of {len(old)} places, {(peat[-1, c] >= BOG_M).sum()} of {len(at)} squares; lead {np.median(lead):5.0f}"
                  f" (quarters {np.percentile(lead, [25, 75]).round(-2)}), miss {np.abs(lead).mean():.0f}, one age for all {np.abs(old - np.median(old))[ok].mean():.0f}, rank {spearmanr(start[ok], old[ok]).statistic:+.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
