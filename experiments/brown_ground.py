"""How much of unfarmed ground is brown soil and not podzolic, by the water that has drained through it (acid_ground.yaml).

uv run python experiments/brown_ground.py STORE LANDIS_FOLDER      building half; seconds"""

import sys
from pathlib import Path

import numpy as np
from acid_ground import WILD
from pits_gley import table
from sweet_ground import curve, drained, share

from wold.history.guard import BRITAIN
from wold.store import fetch

FROZEN = np.array([0.137, 1.486, -1.736])  # open ground, wood, slope: acid_ground.yaml


def main(store: str, folder: str) -> None:
    f = fetch(BRITAIN, "open", store).fields
    rows = [(str(s["SUBGROUP"]).split(".")[0], s) for s in table(Path(folder) / "NSIsite.build.jsonl") if s["LANDUSE"] in WILD]
    rows = [(g, s) for g, s in rows if g in ("5", "6")]  # brown soils, calcareous among them; podzolic soils, brown podzolic among them
    r, c = np.array([(1229 - int(s["NORTHING"] // 1000), int(s["EASTING"] // 1000)) for _, s in rows]).T
    ok = np.isfinite(f["pr"][r, c]).all(1) & np.isfinite(f["pet"][r, c]).all(1)
    brown, wood = (np.array(v)[ok] for v in ([g == "5" for g, _ in rows], [s["LANDUSE"] == "deciduous" for _, s in rows]))
    r, c = r[ok], c[ok]
    water, block = drained(f["pr"][r, c], f["pet"][r, c]), r // 100 * 100 + c // 100
    told, flat = np.empty(len(r)), np.empty(len(r))
    for b in np.unique(block):
        q = block != b
        told[~q] = share(curve(water[q], wood[q], brown[q]), water[~q], wood[~q])
        flat[~q] = np.where(wood[~q], brown[q & wood].mean(), brown[q & ~wood].mean())
    print(f"{len(r)} pits in {len(np.unique(block))} squares of 100 km, {wood.sum()} of them broadleaved wood")
    cut, worst = np.quantile(water, [0, 0.25, 0.5, 0.75, 1]), 0
    for lo, hi in zip(cut, cut[1:], strict=False):
        q = (water >= lo) & (water <= hi)
        worst = max(worst, abs(brown[q].mean() - told[q].mean()))
        print(f"  {lo:.0f} to {hi:.0f} mm a year: {q.sum()} pits, brown {brown[q].mean():.2f}, foretold {told[q].mean():.2f}; wood {(q & wood).sum()}")
    gain, of, rng = (flat - brown) ** 2 - (told - brown) ** 2, [np.flatnonzero(block == b) for b in np.unique(block)], np.random.default_rng(0)
    better = np.mean([gain[np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))])].mean() > 0 for _ in range(1000)])
    under = abs(brown[wood].mean() - told[wood].mean())
    print(f"quarters: worst miss {worst:.2f}, {'PASS' if worst <= 0.10 else 'FAIL'}")
    print(f"Brier {((told - brown) ** 2).mean():.3f}, one share {((flat - brown) ** 2).mean():.3f}; better in {better:.0%} of draws of squares, {'PASS' if better >= 0.95 else 'FAIL'}")
    print(f"under wood: brown {brown[wood].mean():.2f}, foretold {told[wood].mean():.2f}, {'PASS' if under <= 0.07 else 'FAIL'}")
    print("curve: open {:.3f}, wood {:+.3f}, slope {:.3f}".format(*curve(water, wood, brown)))


if __name__ == "__main__":
    main(*sys.argv[1:3])
