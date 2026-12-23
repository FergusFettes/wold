"""What drains to each flood gauge: area, rock, slope and the modelled river's months. No measured flow is read (floods.yaml).

uv run --with scipy python experiments/floods_basins.py RIVERS STORE      RIVERS wights' network of Britain; STORE a national store"""

import csv
import sys
from pathlib import Path

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from wold.store import fetch, load_manifest

ROOT = Path(__file__).parents[1]
NX, TOP, RES = 13200, 1_230_000, 50.0
GROUPS = {"chalk": (1,), "limestone": (2,), "sand": (3, 6, 15)}


@nb.njit(cache=True)
def gather(down, local):
    """Each pixel's own share added all the way down. Pixels come before the ones below them."""
    out = local.copy()
    for i in range(down.size):
        if down[i] >= 0:
            out[down[i]] += out[i]
    return out


def main(rivers, store):
    n = np.load(rivers)
    cell, down, km2 = n["cell"], n["down"], n["area_km2"].astype(float)
    assert np.all((down < 0) | (down > np.arange(len(down)))), "not in order"
    row, col = cell // NX, cell % NX
    x, y = col * RES + RES / 2, TOP - row * RES - RES / 2
    above = np.zeros(len(cell))
    np.add.at(above, down[down >= 0], km2[down >= 0])
    own = np.maximum(km2 - above, 0.0)
    m = load_manifest(store, "open")
    box = [0, 0, 660_000, TOP]
    f = fetch(box, "open", store).fields
    names = m["fields"]["bedrock_class"]["enum"]
    bed = np.nan_to_num(f["bedrock_class"]).astype(int)
    r, c = np.clip(((TOP - y) // 1000).astype(int), 0, bed.shape[0] - 1), np.clip((x // 1000).astype(int), 0, bed.shape[1] - 1)
    rock = bed[r, c]
    share = {k: gather(down, own * np.isin(rock, v)) / km2 for k, v in GROUPS.items()}
    want = {q["id"]: float(q["catchment-area"]) for q in csv.DictReader(open(ROOT / "data/raw/nrfa/bankfull.csv")) if q["catchment-area"]}
    tree, rows, lost = cKDTree(np.c_[x, y]), [], 0
    for g in csv.DictReader(open(ROOT / "checks/data/flood_gauges.csv")):
        if g["part"] == "sealed" or g["id"] not in want:
            continue
        near = np.array(tree.query_ball_point([float(g["easting"]), float(g["northing"])], 1000), int)
        off = np.abs(np.log(km2[near] / want[g["id"]])) if near.size else np.array([9.0])
        if off.min() > np.log(1.3):
            lost += 1
            continue
        i = near[off.argmin()]
        q = n["flow"][i]
        rows.append({"id": g["id"], "part": g["part"], "km2": f"{km2[i]:.1f}", **{k: f"{v[i]:.3f}" for k, v in share.items()}, "slope": f"{n['slope'][i]:.5f}",
                     "mean_flow": f"{q.mean():.4g}", **{f"m{k + 1}": f"{q[k] / q.mean():.3f}" for k in range(12)}})
    with open(ROOT / "checks/data/flood_basins.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "gauges on the network;", lost, "not found within 1 km at their size;", [names[k] for k in (1, 2, 3, 6, 15)])


if __name__ == "__main__":
    main(*sys.argv[1:])
