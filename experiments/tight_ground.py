"""National rock and drift units, and which squares are tight at measured flows (tight_ground.yaml). Never opens a map of peat.

uv run python experiments/tight_ground.py units OUT.npz          rock_unit and drift_unit of each 1 km square; WOLD_RAW_PATH set
uv run python experiments/tight_ground.py count OUT.npz BLIND.npz     wold-engine's blind squares"""

import sys

import numpy as np

from wold.cut import _mode
from wold.grid import YEAR_DAYS, Grid
from wold.sources import Raw
from wold.sources.ground import BEDROCK, DRIFT_UNITS, LEVELS, ROCK_UNITS, bgs625k, bgs625k_units, bgs_spmm, flows, part_till

BRITAIN, F = Grid("EPSG:27700", 1000, 0, 0, 660_000, 1_230_000), 5


def units(to: str) -> None:
    raw, fine = Raw.default(download=False), BRITAIN.refine(F)
    old, new = bgs625k(raw, fine), bgs625k_units(raw, fine)
    out = {k: np.nan_to_num(_mode(v, F), nan=255).astype("uint8") for k, v in new.items()}
    coarsest = bgs_spmm(raw, BRITAIN)["texture_coarsest"]
    out["drift_unit"] = part_till(out["drift_unit"], np.nan_to_num(coarsest)).astype("uint8")
    np.savez_compressed(to, **out, rock_names=np.array(ROCK_UNITS), drift_names=np.array(DRIFT_UNITS), bounds=np.array(BRITAIN.bounds))
    land = out["rock_unit"] < 255
    was = np.nan_to_num(_mode(old["bedrock_class"], F)).astype(int)
    for u in range(len(BEDROCK), len(ROCK_UNITS)):
        n = np.bincount(was[land & (out["rock_unit"] == u)], minlength=len(BEDROCK))
        print(f"{ROCK_UNITS[u]:26}{n.sum():7d} km2, was", {BEDROCK[i]: int(n[i]) for i in np.argsort(-n)[:3] if n[i]})


def count(kinds: str, blind: str) -> None:
    z, b = np.load(kinds), np.load(blind)
    at = b["row"], b["col"]
    rock, drift = z["rock_unit"][at].astype(int), z["drift_unit"][at].astype(int)
    print(f"{(rock == 255).sum()} squares lie off the bedrock map and count as unknown, as in the store")
    rock, drift = np.where(rock == 255, 0, rock), np.where(drift == 255, 0, drift)
    fall, spare = b["slope_tan"] / (2 * b["to_channel_m"]), b["spare_mm"] / YEAR_DAYS / 1000
    arms = {"now": b["tight"]}
    for level in LEVELS:
        t_drift, t_rock, down = flows(rock, drift, level)
        arms[level] = t_drift * fall + np.minimum(t_rock * fall, down) < spare
    rows = [("all", np.ones(len(rock), bool))] + [(DRIFT_UNITS[i], drift == i) for i in np.unique(drift[drift > 0])] + [("clayey till, north of 540 km", (drift == DRIFT_UNITS.index("clayey_till")) & (b["row"] < 690))] + [("bare " + ROCK_UNITS[i], (drift == 0) & (rock == i)) for i in np.unique(rock)]
    print("% of squares tight".ljust(38), "    n", *[f"{a:>8}" for a in arms])
    for n, m in rows:
        if m.sum() >= 15:
            print(f"{n:38}{m.sum():6d}", *[f"{100 * t[m].mean():8.0f}" for t in arms.values()])


{"units": units, "count": count}[sys.argv[1]](*sys.argv[2:])
