"""Hill peat by region, by a step and by soft edges, on the build squares of check 2.2 (peat_map.yaml).

uv run python experiments/peat_hill.py STORE"""

import sys
from pathlib import Path

import numpy as np

from wold.store import fetch, load_manifest

# boxes on the National Grid, km: west, south, east, north
REGIONS = {"Dartmoor": (243, 55, 285, 100), "Wales": (200, 165, 330, 395), "Lakes": (290, 480, 355, 545), "Pennines": (360, 350, 440, 590),
           "Southern Uplands": (200, 545, 400, 660), "Highlands, west of 250": (100, 700, 250, 980), "Highlands, east": (250, 700, 420, 980), "Lewis and Harris": (60, 880, 160, 970)}


def soft(x, low, high):
    return np.clip((x - low) / (high - low), 0, 1)


def main(store: str) -> None:
    d, m = np.load(Path(__file__).parents[1] / "checks/data/peat_map.npz"), load_manifest(store, "open")
    f = fetch([0, 0, 660_000, 1_230_000], "open", store).fields
    spare, slope = f["pr"].sum(-1) - f["pet"].sum(-1), f["slope"]
    on = (d["part"] == 1) & np.isfinite(spare) & np.isfinite(slope)
    ground = np.nan_to_num(f["superficial_class"]) == m["fields"]["superficial_class"]["enum"].index("peat")
    share = d["percent"] / 100
    rules = {"geology": ground * 1.0, "step": (ground | ((spare > 1000) & (slope < 12))) * 1.0,
             "soft": np.maximum(ground, soft(spare, 800, 1200) * (1 - soft(slope, 8, 16)))}
    rows, columns = np.indices(on.shape)
    where = {"all": on} | {k: on & (columns >= w) & (columns < e) & (1229 - rows >= s) & (1229 - rows < n) for k, (w, s, e, n) in REGIONS.items()}
    print(f"{'':24s}{'squares':>8s}{'mapped':>7s}" + "".join(f" | {k}: found right  land  miss" for k in rules) + " | best step, mm")
    for k, at in where.items():
        o = share[at] >= 0.5
        line = f"{k:24s}{at.sum():8d}{share[at].mean():7.0%}"
        for a in rules.values():
            a, b = a[at], a[at] >= 0.5
            line += f" | {(b & o).sum() / max(o.sum(), 1):9.0%}{(b & o).sum() / max(b.sum(), 1):6.0%}{a.mean():6.0%}{np.abs(a - share[at]).mean():6.2f}"
        steps = np.arange(200, 2001, 100)
        both = [2 * (b & o).sum() / (b.sum() + o.sum()) for b in (ground[at] | ((spare[at] > t) & (slope[at] < 12)) for t in steps)]
        print(line + f" | {steps[int(np.argmax(both))]}")


if __name__ == "__main__":
    main(sys.argv[1])
