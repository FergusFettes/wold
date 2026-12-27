"""Does the ground at a slope's foot stay wet if it is given what the slope above sheds? Built on Bruntland Burn, whose levels are read (slope_feeds.yaml).

uv run python experiments/slope_feeds.py LEVELS.csv      LEVELS as for hill_leak.py"""

import csv
import sys

import numpy as np
from hill_leak import MONTHS, PET, PR, SOIL_M, TAS, WAY_M, WELLS, told

from wold.engine import Engine, Places
from wold.engine.core import STEPS

TOP_M, SPLIT_M = 550.0, (117 + 337) / 2  # the slope's length, and the middle between the wells: upper ground above it, lower below
RATIO = (TOP_M - SPLIT_M) / SPLIT_M
WANTS = {"wold's, 582 mm": 1.0, "461 mm, Tetzlaff 2014 for 2011-12": 461 / 582, "400 mm, Birkel 2011": 400 / 582}  # the year's evaporation asked for


def run(well: str, leak: float | None, extra=0.0, loose=None, wants=1.0):
    """Depth to water by month, m, uncut by the hole, and what the ground gives its stream, mm a month. `extra`: mm a month from above; `loose`: m the water runs in a quick top layer."""
    w, one = WELLS[well], np.ones((1, 1))
    layer = {} if leak is None else dict(perch=SOIL_M * one, perch_leak=leak * one)
    top = {} if loose is None else dict(loose=loose * one)
    p = Places([well], ["steep"], one, SOIL_M * one, w["height"] * one, 0 * one, np.full((1, 1), w["texture"]), slope=np.tan(np.radians(w["degrees"])) * one, to_channel=np.array([WAY_M]), **layer, **top)
    e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 20})
    for _ in range(8):
        y = e.year({k: np.array(v, float)[None, None] for k, v in (("tas", TAS), ("pr", np.add(PR, extra)), ("pet", np.multiply(PET, wants)))})
    assert np.abs(e.residual()).max() < 1e-6
    return y["water_depth"][0, 0, 0], e.sent[0, 0].copy()


def main(path: str) -> None:
    rows = list(csv.DictReader(open(path)))
    seen = np.array([np.mean([float(r["depth_m"]) for r in rows if r["well"] == "II" and int(r["month"]) == m]) for m in range(1, 13)])
    hole = WELLS["II"]["hole"]
    print(f"upper ground over lower {RATIO:.2f}\n" + "II, depth to water, m".ljust(44), " ".join(f"{m:>5}" for m in MONTHS))
    print("seen".ljust(44), told(seen))
    for want, share in WANTS.items():
        print(want)
        for leak in (0.02, 0.2, 1.0, None):
            _, sent = run("III", leak, wants=share)
            print(f" leak {leak}: from the upper ground, mm".ljust(44), " ".join(f"{v:5.0f}" for v in sent))
            for name, extra, loose in (("alone", 0, None), ("fed", RATIO * sent, None), ("alone, quick top", 0, 117.0), ("fed, quick top", RATIO * sent, 117.0)):
                if leak is None and loose:
                    continue
                d = np.minimum(run("II", leak, extra, loose, share)[0], hole)
                print(f"   {name}".ljust(44), told(d), f"  mean miss {np.abs(d - seen).mean():.2f}")
    print("0.30 m all year".ljust(44), f"mean miss {np.abs(0.3 - seen).mean():.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
