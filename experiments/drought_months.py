"""Which months of shortage name a tree's bad years: a look at the building places after they were scored (drought_months.yaml).

uv run --with-editable WEALD python experiments/drought_months.py RINGS.csv"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from drought_judges import BEFORE, DRIEST, LEAST_TREES, index, ours_to_read

from wold.sources import Raw, records
from wold.sources.climate import thornthwaite

STORE, LEAST_YEARS = 170.0, 12
MONTHS = {"whole season": None, "April to July": range(3, 7), "August to October": range(7, 10), "August to October, the year before": range(7, 10)}


def main(path):
    half = {r["place"]: r["half"] for r in csv.DictReader(open(Path(__file__).with_name("drought_line_deal.csv")))}
    rows, where = defaultdict(dict), {}
    for r in ours_to_read(path):
        if r["kind"] in ("oak", "beech", "pine", "birch") and int(r["trees"]) >= LEAST_TREES:
            rows[r["kind"], r["place"]][int(r["year"])] = float(r["grew"])
            where[r["place"]] = float(r["lat"]), float(r["lon"])
    raw, r_of, loss_of = Raw.default(), defaultdict(list), defaultdict(list)
    for (kind, place), count in rows.items():
        if half[place] == "fresh":
            del count[max(count)]
        lat, lon = where[place]
        c = records.terraclimate(raw, lon, lat)
        at = {int(y): n for n, y in enumerate(c["years"]) if n > 1}
        ys = [y for y in count if y in at and all(b in count for b in range(y - BEFORE, y))]
        if len(ys) < LEAST_YEARS:
            continue
        lost = 1 - np.array([count[y] / np.mean([count[b] for b in range(y - BEFORE, y)]) for y in ys])
        k, pet = np.array([at[y] for y in ys]), thornthwaite(c["tas"], np.full(len(c["tas"]), lat))[None]
        rs, ls = [], []
        for name, m in MONTHS.items():
            short = 1 - index(c["pr"][None], pet, c["tas"][None], STORE, kind != "pine", None if m is None else [j in m for j in range(12)])[0]
            s = short[k - ("before" in name)]
            rs.append(np.corrcoef(s, lost)[0, 1] if s.std() > 1e-6 else 0.0)
            ls.append(lost[np.argsort(-s, kind="stable")[: max(1, round(DRIEST * len(ys)))]].mean())
        r_of[kind].append(rs)
        loss_of[kind].append(ls)
    rng = np.random.default_rng(0)
    for kind, rs in r_of.items():
        rs, ls = np.array(rs), np.array(loss_of[kind])
        draw = rng.integers(len(rs), size=(4000, len(rs)))
        print(f"{kind}, {len(rs)} places")
        for j, name in enumerate(MONTHS):
            d = (rs[:, j] - rs[:, 0])[draw].mean(1)
            more = "" if not j else f"; over the whole season {rs[:, j].mean() - rs[:, 0].mean():+.2f} ({np.quantile(d, 0.05):+.2f} to {np.quantile(d, 0.95):+.2f}), better at {(rs[:, j] > rs[:, 0]).mean():.0%}"
            print(f"  {name}: r {rs[:, j].mean():.2f}{more}; lost in the tenth it calls driest {np.median(ls[:, j]):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
