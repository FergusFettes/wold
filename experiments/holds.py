"""What each place's soil would hold under measured values, against the engine's 150 mm a metre.

uv run python experiments/holds.py --stores out/e1"""

import argparse
import csv
from pathlib import Path

import numpy as np

from wold.engine.params import VALUE
from wold.engine.site import read
from wold.engine.storage import available_water

HERE = Path(__file__).parent
STONY = 0.3


def places() -> list[tuple]:
    return [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader(open(HERE / "places.csv"))]


def sourced(places, fields, j: int, chalk: bool = True, deepest: float = np.inf, **how) -> tuple[np.ndarray, np.ndarray]:
    """mm in the topsoil and below it, by habitat. `chalk`: on chalk, what lies under the topsoil is chalk, not silt loam.
    `deepest`: no water is counted below this, m."""
    chalk = chalk and fields["rock"][j] == "chalk"
    out = []
    for h in range(len(places.habitats)):
        t = places.texture[j][h]
        bare = chalk and t == "silt_loam" and places.habitats[h] not in ("riverbank", "floodplain")
        out.append(available_water(t, min(places.soil_depth[j, h], deepest), on_chalk=bare, **how))
    return tuple(np.array(v) for v in zip(*out, strict=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", type=Path, required=True)
    a = ap.parse_args()
    points = places()
    p, f = read([a.stores / q[0] for q in points], points)
    print("place           soil m  now mm  sourced (poor to good structure)  mm a metre  with 30 % stones  without chalk below  main soils")
    for j, name in enumerate(p.names):
        w = p.area[j]
        mean = lambda **how: float(sum(sourced(p, f, j, **how)) @ w)  # noqa: E731
        d, mid = float(p.soil_depth[j] @ w), mean()
        soils = {}
        for h in range(len(w)):
            soils[p.texture[j][h]] = soils.get(p.texture[j][h], 0) + w[h]
        main_ = ", ".join(f"{t} {s:.0%}" for t, s in sorted(soils.items(), key=lambda q: -q[1])[:2])
        print(f"{name:14s} {d:6.2f} {VALUE['awc_mm_m'] * d:7.0f} {mid:8.0f} ({mean(structure='poor'):.0f} to {mean(structure='good'):.0f})"
              f" {mid / d:18.0f} {mean(stones=STONY):13.0f} {mean(chalk=False):19.0f}        {main_}; {f['rock'][j]}, {f['cover'][j]}")


if __name__ == "__main__":
    main()
