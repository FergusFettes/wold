"""Which map of deep peat do the soil survey's pits side with in the wet hills? (pennine.yaml, told after the looks). Building pits on building squares of the peat map; shares only.

Run as pennine.py, with pits for STEP. The first peat map counts shallow peat in England, so it is told for its size alone."""

import sys

import numpy as np
import peat_part
import rock_leak

from wold.history.guard import BRITAIN
from wold.store import fetch


def main(_, store, countries, landis):
    f = fetch(BRITAIN, "open", store).fields
    thick = {}
    for r in rock_leak.table(landis, "NSIprofile"):
        if "peat" in (r["TEXTURE"] or "").lower():
            thick[r["NSI_ID"]] = (
                thick.get(r["NSI_ID"], 0) + r["LOWERDEPTH"] - r["UPPERDEPTH"]
            )
    site = rock_leak.table(landis, "NSIsite")
    x, y = (np.array([float(r[k]) for r in site]) for k in ("EAST_NSI", "NORTH_NSI"))
    row, col = (1229 - y // 1000).astype(int), (x // 1000).astype(int)
    on = peat_part.building(row, col)
    row, col, nation = row[on], col[on], rock_leak.nations(countries, x, y)[on]
    dug = np.array(
        [thick.get(r["NSI_ID"], 0) >= 40 for r, k in zip(site, on, strict=True) if k]
    )
    spare, block = (f["pr"] - f["pet"])[row, col].sum(1), row // 20 * 1000 + col // 20
    soil = rock_leak.soil_peat(landis, row, col)
    for a, b in ((400, 1000), (1000, 9000), (400, 9000)):
        for c in ("England", "Wales"):
            q, rng = (
                (nation == c) & (spare >= a) & (spare < b),
                np.random.default_rng(1204),
            )
            print(
                f"  {a} to {b} mm, {c}: {q.sum()} pits; 40 cm of peat or more {rock_leak.share(q, dug, block, rng)}; soil map on the same squares {rock_leak.share(q, soil, block, rng)}"
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
