"""Do three mends tell how wet 11 wells on one hillside are, from where they stand? Bruntland Burn, Blumstock et al. 2016 (slope_wells.yaml).

uv run python experiments/slope_wells.py forecast            reads no level
uv run python experiments/slope_wells.py score LEVELS.csv    LEVELS: well, mean_cm; table II of the paper, negative below ground"""

import csv
import sys

import numpy as np
from hill_leak import PET, PR, SOIL_M, TAS, WAY_M
from slope_feeds import RATIO, SPLIT_M, TOP_M

from wold.engine import Engine, Places
from wold.engine.core import STEPS

WELLS = {  # table II: soil, metres to the stream, slope in degrees
    "P1": ("peat", 21, 0.0), "P2": ("peat", 9, 2.0), "P3": ("peat", 92, 5.3), "P4": ("peat", 30, 1.3), "P5": ("peat", 1, 1.6), "P6": ("peat", 3, 4.7),
    "PG3": ("peaty gley", 41, 2.7), "PG4": ("peaty gley", 14, 2.9), "PG5": ("peaty gley", 48, 10.8), "PP2": ("peaty podzol", 230, 7.8), "PP3": ("peaty podzol", 544, 12.6)}
TEXTURE = {"peat": "clay_loam", "peaty gley": "clay_loam", "peaty podzol": "sandy_loam"}
UPPER = (14.2, "sandy_loam", 30.0)  # the ground that feeds the lower part: slope, texture, height, as well III in hill_leak.py
MEASURED, DEEPEST_M, LEAKS = 461 / 582, 0.9, (0.45, 0.2, 1.0)  # of wold's evaporation; no well is told deeper than the middle of the holes; mm a day, the first is scored
ARMS = {"all three": (1, 1, 1), "no water from above": (0, 1, 1), "no quick top": (1, 0, 1), "wold's evaporation": (1, 1, 0), "none of them": (0, 0, 0)}


def run(degrees, texture, height, leak, quick, wants, extra=0.0):
    one = np.ones((1, 1))
    lower = height < UPPER[2]
    top = dict(loose=(SPLIT_M / 2 if lower else (SPLIT_M + TOP_M) / 2) * one) if quick else {}
    p = Places(["at"], ["steep"], one, SOIL_M * one, height * one, 0 * one, np.full((1, 1), texture), slope=np.tan(np.radians(degrees)) * one, to_channel=np.array([WAY_M]), perch=SOIL_M * one, perch_leak=leak * one, **top)
    e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 20})
    for _ in range(8):
        y = e.year({k: np.array(v, float)[None, None] for k, v in (("tas", TAS), ("pr", np.add(PR, extra)), ("pet", np.multiply(PET, wants)))})
    assert np.abs(e.residual()).max() < 1e-6
    return np.minimum(y["water_depth"][0, 0, 0], DEEPEST_M).mean(), e.sent[0, 0].copy()


def told(arm, leak) -> np.ndarray:
    feeds, quick, dry = arm
    wants = MEASURED if dry else 1.0
    extra = RATIO * run(*UPPER, leak, quick, wants)[1] if feeds else 0.0
    return np.array([run(deg, TEXTURE[soil], 5.0 if way < SPLIT_M else UPPER[2], leak, quick, wants, extra if way < SPLIT_M else 0.0)[0] for soil, way, deg in WELLS.values()])


def main(path: str | None) -> None:
    print("mean depth to water, m".ljust(34), " ".join(f"{w:>5}" for w in WELLS))
    seen = None
    if path:
        got = {r["well"]: -float(r["mean_cm"]) / 100 for r in csv.DictReader(open(path))}
        seen = np.array([got[w] for w in WELLS])
        print("seen".ljust(34), " ".join(f"{v:5.2f}" for v in seen))
    rivals = {"every well as II was, 0.27": np.full(len(WELLS), 0.27), "podzol as III, 0.45, others as II": np.array([0.45 if s == "peaty podzol" else 0.27 for s, *_ in WELLS.values()])}
    for name, v in [*rivals.items(), *((f"{a}, leak {k}", told(x, k)) for a, x in ARMS.items() for k in LEAKS)]:
        print(name.ljust(34), " ".join(f"{x:5.2f}" for x in v), "" if seen is None else f"  mean miss {np.abs(v - seen).mean():.3f}")


if __name__ == "__main__":
    main(sys.argv[2] if sys.argv[1] == "score" else None)
