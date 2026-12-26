"""Does the leak under a hill soil decide how wet it is, or its slope? Two wells on one hillside, Bruntland Burn (hill_leak.yaml).

uv run python experiments/hill_leak.py forecast            reads no water level
uv run python experiments/hill_leak.py score LEVELS.csv    LEVELS: well (II or III), month (1 to 12), depth_m; read off Scheliga et al. 2018, figure 3c"""

import csv
import sys

import numpy as np

from wold.engine import Engine, Places
from wold.engine.core import STEPS

# the square 331000 794000 of wold-gb, average year
TAS = [1.8, 2.0, 3.8, 5.9, 8.8, 11.6, 13.8, 13.3, 10.8, 7.5, 4.2, 1.7]
PR = [95.2, 71.1, 64.5, 61.1, 58.6, 59.3, 69.4, 74.0, 79.7, 114.6, 97.8, 83.9]
PET = [7.7, 10.0, 24.5, 42.3, 71.5, 95.5, 110.6, 94.5, 63.4, 38.0, 17.0, 6.7]
SOIL_M, WAY_M = 0.6, 275.0  # soil over drift by the paper's sketch; half of a slope some 550 m long
WELLS = {"II": dict(degrees=1.2, height=5.0, hole=0.672, texture="clay_loam"), "III": dict(degrees=14.2, height=30.0, hole=0.63, texture="sandy_loam")}  # peaty gley; peaty podzol
LEAKS = {"0.2": 0.2, "1": 1.0, "8, wold's till subsoil": 8.0, "27, wold's till": 27.0}  # mm a day: the ends in hill_speed.yaml; engine.held.SUBSOIL; sources.ground.DRIFT_FLOW
FLAT_M = 0.30  # the foot of the peat at II, all year
MONTHS = "J F M A M J J A S O N D".split()


def depths(well: str, leak: float | None) -> np.ndarray:
    """Depth to water by month, m, no deeper than the hole; without `leak`, ground with no layer."""
    w, one = WELLS[well], np.ones((1, 1))
    layer = {} if leak is None else dict(perch=SOIL_M * one, perch_leak=leak * one)
    p = Places([well], ["steep"], one, SOIL_M * one, w["height"] * one, 0 * one, np.full((1, 1), w["texture"]), slope=np.tan(np.radians(w["degrees"])) * one, to_channel=np.array([WAY_M]), **layer)
    e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 20})
    for _ in range(8):
        y = e.year({k: np.array(v)[None, None] for k, v in (("tas", TAS), ("pr", PR), ("pet", PET))})
    assert np.abs(e.residual()).max() < 1e-6
    return np.minimum(y["water_depth"][0, 0, 0], w["hole"])


def arms(well: str) -> dict:
    return {f"leak {k}": depths(well, v) for k, v in LEAKS.items()} | {"no layer": depths(well, None)}


def told(v) -> str:
    return " ".join(f"{x:5.2f}" for x in v)


def main(path: str | None) -> None:
    seen = {}
    if path:
        rows = list(csv.DictReader(open(path)))
        seen = {w: np.array([np.mean([float(r["depth_m"]) for r in rows if r["well"] == w and int(r["month"]) == m] or [np.nan]) for m in range(1, 13)]) for w in WELLS}
    print("depth to water, m".ljust(34), " ".join(f"{m:>5}" for m in MONTHS))
    for w in WELLS:
        if path:
            print(f"{w}: seen".ljust(34), told(seen[w]))
        for k, v in arms(w).items():
            miss = f"  mean miss {np.nanmean(np.abs(v - seen[w])):.2f}" if path else ""
            print(f"{w}: {k}".ljust(34), told(v) + miss)
    if path:
        print(f"II: flat {FLAT_M} m, mean miss {np.nanmean(np.abs(FLAT_M - seen['II'])):.2f}")
        more = seen["III"] - seen["II"]
        winter = more[[10, 11, 0, 1, 2, 3]]
        print("III deeper than II by".ljust(34), told(more), f"  November to April: 0.2 m or more in {np.sum(winter >= 0.2)} of 6 months, under 0.1 in {np.sum(winter < 0.1)}")


if __name__ == "__main__":
    main(sys.argv[2] if sys.argv[1] == "score" else None)
