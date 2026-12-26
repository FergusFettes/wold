"""Today's plant cover of 11 km about Rannoch as shares of each 100 m cell (cover_rannoch.yaml).

uv run python experiments/cover_rannoch.py mask       # may the box be opened; opens no map
uv run python experiments/cover_rannoch.py take OUT BEFORE   # fetch the box, check it against the cut of 250 m cells, write OUT"""

import json
import sys
from pathlib import Path

import cover_today as before
import numpy as np
import yaml

SAID = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
BOX, CELL, KINDS = SAID["box"], SAID["cell_m"], SAID["kinds"]
OLD = {"wood": ["broadleaf", "native_pine", "native_planted", "plantation"], "felled": ["felled"], "heather": ["heather"], "grass": ["grass"], "bog": ["bog"], "water": ["water"]}


def clear():
    """Km from the box to the nearest kept wood; stops if any cell is masked or any square is kept."""
    x0, y0, x1, y1 = BOX
    near = {w: float(np.hypot(max(x0 - e, 0, e - x1), max(y0 - n, 0, n - y1))) for w, (e, n) in before.SAID["kept_woods"].items()}
    part = np.load(before.ROOT / "checks/data/peat_map.npz")["part"][1230 - y1 // 1000 : 1230 - y0 // 1000, x0 // 1000 : x1 // 1000]
    if min(near.values()) <= before.SAID["kept_radius_m"] or (part != 1).any():
        raise SystemExit("not clear")
    return min((d / 1000, w) for w, d in near.items())


def blocks(a, n):
    return a.reshape(a.shape[0] // n, n, a.shape[1] // n, n).mean((1, 3))


def take(out, cut):
    clear()
    if Path(out).exists():
        raise FileExistsError(out)
    fine = before.scotland(BOX, "HLCM_2024_EUNIS_LEVEL2")
    if odd := set(np.unique(fine)) - {0} - {c for k in KINDS.values() for c in k}:
        raise ValueError(f"classes not named: {odd}")
    got = {k: blocks(np.isin(fine, c).astype("f4"), CELL // before.FINE) for k, c in KINDS.items()}
    total = sum(got.values())
    old, inner = np.load(cut), (slice(10, 105), slice(5, 100))  # 253500 749500 to 263000 759000, whole blocks of 500 m in both
    off = {k: float(np.abs(blocks(sum(got[i] for i in ks)[inner], 5) - blocks(old[k][1:39, 1:39], 2)).max()) for k, ks in OLD.items()}
    print("least sum of a cell", round(float(total.min()), 3), "; off from the cut before, at most", {k: round(v, 4) for k, v in off.items()})
    if max(off.values()) > 1e-4:
        raise SystemExit("not the same as the cut before; nothing written")
    head = dict(box=BOX, cell_m=CELL, crs="EPSG:27700", row_0="north", unit="share of the cell", kinds=list(KINDS), open_hill=SAID["open_hill"], source=SAID["source"], licence="Open Government Licence v3.0", credit=before.SAID["credit"]["scotland"], use="starts a run; judges nothing")
    np.savez_compressed(out, head=json.dumps(head), **got)
    Path(out).chmod(0o444)
    for k, v in got.items():
        print(f"  {k:15s} {100 * v.mean():5.1f} % of the box, in {(v > 0).sum():5d} of {v.size} cells")


if __name__ == "__main__":
    if sys.argv[1] == "mask":
        print("clear; nearest kept wood {1}, {0:.0f} km from the box".format(*clear()))
    else:
        take(*sys.argv[2:])
