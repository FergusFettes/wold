"""2.2 Which square kilometres are peat, against England's, Scotland's and Wales's peat maps (experiments/peat_map.yaml)."""

import os
from pathlib import Path

import numpy as np

from wold.store import fetch, load_manifest

STORE = Path(os.environ.get("WOLD_GB_STORE", Path(__file__).parents[1] / "out/gb-68f4a91/natural"))
CHECK = dict(
    id="2.2", mark="finds 80 % of mapped peat squares, and 70 % of those it names are mapped", data=["checks/data/peat_map.npz", "a 1 km cut of Britain"],
    licence="Open Government Licence v3: Natural England 2025 (England Peat Map), NatureScot (Carbon and Peatland 2016, James Hutton Institute). Peatlands of Wales, Welsh Government 2022. © Crown copyright. Mapping derived from soils data © Cranfield University (NSRI) and for the Controller of HMSO 2020 © Crown copyright 2020. Contains OS data © Crown copyright and database right 2020. Contains Natural Resources Wales information © Natural Resources Wales and Database Right. Contains data from BGS © UKRI. All rights Reserved. Licensed under the Open Government Licence v3.0. Changed: share of each 1 km square with an evidence score of 2 or more",
    kind="split", parts=["build", "test"], expected="fails: finds about half, 75 % right (experiments/peat_map.yaml)", levels=["full"], minutes=1,
)
PARTS = {"build": 1, "test": 2}
HILL_MM, HILL_SLOPE = 1000, 12  # hill peat: rain over evaporation, mm a year, and the slope it stays on; chosen on build (experiments/peat_map.yaml)


def run(level, data):
    d = np.load(data.file("peat_map.npz"))
    m = load_manifest(STORE, "open")
    f = fetch([0, 0, 660_000, 1_230_000], "open", STORE).fields
    cover = f["superficial_class"]
    named = np.nan_to_num(cover) == m["fields"]["superficial_class"]["enum"].index("peat")
    spare = f["pr"].sum(-1) - f["pet"].sum(-1)
    on = (d["part"] == PARTS[data.part]) & np.isfinite(spare)
    hill = (named | ((spare > HILL_MM) & (f["slope"] < HILL_SLOPE)))[on]
    mapped, named, spare = d["percent"][on] >= 50, named[on], spare[on]
    score = lambda a: (float((a & mapped).sum() / mapped.sum()), float((a & mapped).sum() / max(a.sum(), 1)))  # noqa: E731
    wettest = np.zeros(on.sum(), bool)
    wettest[np.argsort(-spare)[: named.sum()]] = True
    (found, right), (easy, easy_right) = score(named), score(wettest)
    hill_found, hill_right = score(hill)
    north = np.nonzero(on)[0] < 1230 - 540  # over Scotland and the far north of England
    part = lambda q: float((named & mapped & q).sum() / max((mapped & q).sum(), 1))  # noqa: E731
    return dict(value=found, unit="share of mapped peat found", better="higher", n=int(mapped.sum()), baseline=easy, passed=found >= 0.8 and right >= 0.7,
                parts={"right": right, "right_simplest_rule": easy_right, "found_north_of_540_km": part(north), "found_south": part(~north),
                       "found_by_chance": float(named.mean()), "right_by_chance": float(mapped.mean()),  # as many squares, drawn anywhere
                       "hill_rule_found": hill_found, "hill_rule_right": hill_right, "land_hill_rule": float(hill.mean()), "land_mapped_peat": float(mapped.mean()), "land_named_peat": float(named.mean())},
                note=f"{right:.0%} of the squares it names are mapped (simplest rule {easy_right:.0%}, by chance {mapped.mean():.0%}); bog and fen are not told apart by the maps")
