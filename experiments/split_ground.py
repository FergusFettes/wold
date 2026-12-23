"""Which ground is used to look at wold's heights and slopes, and which to test them, fixed before any lidar is read (ground.yaml).

By 10 km squares of the National Grid, 45 / 45 / 10. Squares whose lidar had been read before go to the build half. In each part, 1 km squares are
drawn by kind of ground, as wold sees it, in a fixed order; lidar_squares.py takes the first EACH of a kind that have lidar. Wales and Scotland have
none in this map and drop out there. Sealed 10 km squares are listed, and none of their 1 km squares is drawn.

uv run python experiments/split_ground.py STORE LINES"""

import csv
import sys
from pathlib import Path

import numpy as np

from wold.sources.terrain import _os_letters
from wold.store import fetch, load_manifest

SEEN = "NY20 NY21 NY30 NY31 SE71 SE72 SE81 SE82 SE91 SE92 SU06 SU07 SU16 SU17 SU26 SU27 TL18 TL19 TL28 TL29".split()
NORTH = 660_000  # m; England ends south of this
LOW_M, STEEP_DEG, RIVER_KM2, SPARE = 10.0, 8.0, 20.0, 120
OUT = Path(__file__).resolve().parents[1] / "checks/data"


def main(store: str, lines: str) -> None:
    f = fetch(load_manifest(store, "open")["bounds"], "open", store).fields
    e, slope, land = f["elevation"], f["slope"], f["land_fraction"]
    with np.load(lines) as z:
        big = z["cell"][z["area_km2"] >= RIVER_KM2]
    river = np.zeros(e.shape, bool)
    river[big // 13_200 // 20, big % 13_200 // 20] = True
    chalk = f["bedrock_class"] == load_manifest(store, "open")["fields"]["bedrock_class"]["enum"].index("chalk")
    low = e < LOW_M
    steep = slope > STEEP_DEG
    kinds = {"low": low, "chalk river": river & chalk & ~low, "river": river & ~chalk & ~low & ~steep, "hill": steep & ~low, "other": ~river & ~low & ~steep}
    ok = (land > 0.95) & np.isfinite(e)
    ok[: (1_230_000 - NORTH) // 1000] = False
    rng = np.random.default_rng(20261223)
    tens = sorted({(int(c) // 10, (1229 - int(r)) // 10) for r, c in np.argwhere(ok)})
    name = {t: f"{_os_letters(t[0] * 10_000, t[1] * 10_000)}{t[0] % 10}{t[1] % 10}" for t in tens}
    free = [t for t in tens if name[t] not in SEEN]
    order = rng.permutation(len(free))
    n = len(tens)
    sealed, test = round(0.1 * n), round(0.45 * n)
    part = {t: "build" for t in tens} | {free[i]: "sealed" for i in order[:sealed]} | {free[i]: "test" for i in order[sealed : sealed + test]}
    with (OUT / "ground_split.csv").open("w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["square", "part"])
        w.writerows((name[t], part[t]) for t in tens)
    rows = []
    of = np.array([[part.get((c // 10, (1229 - r) // 10), "") for c in range(e.shape[1])] for r in range(e.shape[0])])
    for p in ("build", "test"):
        for kind, on in kinds.items():
            at = np.argwhere(on & ok & (of == p))
            for rank, i in enumerate(rng.permutation(len(at))[:SPARE]):
                r, c = at[i]
                rows.append((p, kind, rank, c * 1000, (1229 - r) * 1000))
            print(p, kind, len(at))
    with (OUT / "ground_squares.csv").open("w", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(["part", "kind", "rank", "x", "y"])
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:3])
