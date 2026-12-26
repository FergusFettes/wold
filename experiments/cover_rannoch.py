"""Today's plant cover of 11 km about Rannoch as shares of each 100 m cell (cover_rannoch.yaml).

uv run python experiments/cover_rannoch.py mask       # may the box be opened; opens no map
uv run python experiments/cover_rannoch.py take OUT BEFORE   # fetch the box, check it against the cut of 250 m cells, write OUT
uv run python experiments/cover_rannoch.py mask wider | take OUT BEFORE wider   # 3 km more on every side, checked against the cut of 100 m cells"""

import json
import sys
from pathlib import Path

import cover_today as before
import numpy as np
import yaml

SAID = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
WIDER = sys.argv[-1] == "wider"
ASK = SAID["wider_ask"] if WIDER else [SAID["box"]]
BOX, CELL, KINDS = SAID["wider" if WIDER else "box"], SAID["cell_m"], SAID["kinds"]
OLD = {"wood": ["broadleaf", "native_pine", "native_planted", "plantation"], "felled": ["felled"], "heather": ["heather"], "grass": ["grass"], "bog": ["bog"], "water": ["water"]}


def clear():
    """Km from the box to the nearest kept wood; stops if a kept wood is near or a kept square would be asked for."""
    x0, y0, x1, y1 = BOX
    near = {w: float(np.hypot(max(x0 - e, 0, e - x1), max(y0 - n, 0, n - y1))) for w, (e, n) in before.SAID["kept_woods"].items()}
    part = np.load(before.ROOT / "checks/data/peat_map.npz")["part"][1230 - y1 // 1000 : 1230 - y0 // 1000, x0 // 1000 : x1 // 1000]
    asked = np.zeros(part.shape, int)
    for a, b, c, d in ASK:
        asked[(y1 - d) // 1000 : (y1 - b) // 1000, (a - x0) // 1000 : (c - x0) // 1000] += 1
    if min(near.values()) <= before.SAID["kept_radius_m"] or not np.array_equal(asked, part == 1):
        raise SystemExit("not clear")
    return min((d / 1000, w) for w, d in near.items()), asked > 0


def blocks(a, n):
    return a.reshape(a.shape[0] // n, n, a.shape[1] // n, n).mean((1, 3))


def take(out, cut):
    ok = np.kron(clear()[1], np.ones((1000 // CELL,) * 2, bool))
    if Path(out).exists():
        raise FileExistsError(out)
    x0, y0, x1, y1 = BOX
    fine = np.zeros(((y1 - y0) // before.FINE, (x1 - x0) // before.FINE), "uint8")
    for a, b, c, d in ASK:
        fine[(y1 - d) // before.FINE : (y1 - b) // before.FINE, (a - x0) // before.FINE : (c - x0) // before.FINE] = before.scotland((a, b, c, d), "HLCM_2024_EUNIS_LEVEL2")
    if odd := set(np.unique(fine)) - {0} - {c for k in KINDS.values() for c in k}:
        raise ValueError(f"classes not named: {odd}")
    got = {k: np.where(ok, blocks(np.isin(fine, c).astype("f4"), CELL // before.FINE), np.float32(np.nan)) for k, c in KINDS.items()}
    total = sum(got.values())
    old, inner = np.load(cut), (slice(10, 105), slice(5, 100))  # 253500 749500 to 263000 759000, whole blocks of 500 m in both
    off = {k: float(np.abs(v[30:-30, 30:-30] - old[k]).max()) for k, v in got.items()} if WIDER else {k: float(np.abs(blocks(sum(got[i] for i in ks)[inner], 5) - blocks(old[k][1:39, 1:39], 2)).max()) for k, ks in OLD.items()}
    print("least sum of a cell", round(float(np.nanmin(total)), 3), "; off from the cut before, at most", {k: round(v, 4) for k, v in off.items()})
    if max(off.values()) > 1e-4:
        raise SystemExit("not the same as the cut before; nothing written")
    head = dict(box=BOX, asked=ASK, blank="nan: kept squares, never asked for", cell_m=CELL, crs="EPSG:27700", row_0="north", unit="share of the cell", kinds=list(KINDS), open_hill=SAID["open_hill"], source=SAID["source"], licence="Open Government Licence v3.0", credit=before.SAID["credit"]["scotland"], use="starts a run; judges nothing")
    np.savez_compressed(out, head=json.dumps(head), **got)
    Path(out).chmod(0o444)
    for k, v in got.items():
        print(f"  {k:15s} {100 * np.nanmean(v):5.1f} % of the open ground, in {(v > 0).sum():5d} of {v.size} cells")


if __name__ == "__main__":
    if sys.argv[1] == "mask":
        print("clear; nearest kept wood {1}, {0:.0f} km from the box; asks for {2:.0f} % of it".format(*clear()[0], 100 * clear()[1].mean()))
    else:
        take(*sys.argv[2:4])
