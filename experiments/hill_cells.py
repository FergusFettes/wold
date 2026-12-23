"""What the chosen hill rule loses when the land is averaged first, and how it does on the 50-year gust. Both halves, after both were opened.

uv run python experiments/hill_cells.py FOLDER"""

import csv
import json
import sys
from pathlib import Path

import hill_pairs as H
import numpy as np
from hill_terrain import SPEC, STEP, coarse, lift


def main(folder: Path):
    at = {r["id"]: r for r in csv.DictReader(open(folder / "stations.csv"))}
    H.MASTS.update({s["id"]: s["mast"] for s in json.loads((folder / "usable.json").read_text())})
    pack = np.load(folder / "dem.npz")
    dem = dict(zip(pack["id"], pack["z"].astype(float), strict=True))
    g = {i: H.gusts(folder, i) for i in at}
    m = pack["z"].shape[1] // 2
    up = {(i, c): lift(coarse(dem[i], c), STEP, SPEC["winds_from"])[m, m] for i in at for c in (1, 3, 5, 10, 20)}
    kinds = {"hills": lambda r: r["kind"] == "hill", "above 700 m": lambda r: r["kind"] == "hill" and float(r["z"]) > 700, "upland": lambda r: r["kind"] == "upland",
             "valley": lambda r: r["kind"] == "valley"}
    print("cell, m   " + "".join(f"{k + ': mean, rms':>26s}" for k in kinds))
    for c in (1, 3, 5, 10, 20):
        line = f"{c * 100:7d}   "
        for want in kinds.values():
            miss = []
            for i, r in at.items():
                if want(r):
                    q = r["mates"].split()
                    said = np.log(H.shape(up[i, c], top=1.2)) - np.mean([np.log(H.shape(up[j, c], top=1.2)) for j in q])
                    both = [sorted(g[i].keys() & g[j].keys()) for j in q]
                    miss.append((said - np.mean([np.median([np.log(g[i][w] / g[j][w]) for w in b]) for j, b in zip(q, both, strict=True)]),
                                 said - np.mean([np.log(H.fifty([g[i][w] for w in b])[0] / H.fifty([g[j][w] for w in b])[0]) for j, b in zip(q, both, strict=True)])))
            e = np.array(miss)
            line += f"{e[:, 0].mean():+9.3f} {np.sqrt((e[:, 0] ** 2).mean()):.3f} ({e[:, 1].mean():+.3f})"
        print(line)
    print("in brackets: mean against the 50-year gust")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
