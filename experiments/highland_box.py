"""Ground and today's cover at 100 m for a box in the Highlands, off all kept places (highland_box.yaml). X Y: the south-west corner in whole km.

uv run python experiments/highland_box.py check X,Y[,SIDE] ...      # clear, partly blank or refused; opens no map
uv run python experiments/highland_box.py open [SIDE]               # every corner whose box is clear and holds no kept square
uv run python experiments/highland_box.py cover X,Y[,SIDE] OUT.npz
uv run python experiments/highland_box.py peat X,Y[,SIDE] OUT.npz    # only for a box on the written list; notes the opening in the register
uv run python experiments/highland_box.py ground X,Y[,SIDE] FOLDER"""

import json
import sys
from datetime import date
from pathlib import Path

import cover_today
import mapped_peat
import numpy as np
import yaml

HERE = Path(__file__).parent
KINDS = yaml.safe_load((HERE / "cover_rannoch.yaml").read_text())["kinds"]
OPENED = mapped_peat.SAID["boxes"]
SAID = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
SHUT = SAID["kept"]["islands"]
LIST, REGISTER = (Path(SAID["peat"][k]).expanduser() for k in ("list", "register"))
CELL, FINE, KM = 100, 10, 1000


def box(text):
    x, y, side = (*(int(v) for v in text.split(",")), 11)[:3]
    return x * KM, y * KM, (x + side) * KM, (y + side) * KM


def free():
    """Britain by km, row 0 north: whether the cover map may be asked for."""
    part = np.load(HERE.parent / "checks/data/peat_map.npz")["part"]
    ok = part == 1
    for x0, y0, x1, y1 in OPENED.values():
        s = slice(1230 - y1 // KM, 1230 - y0 // KM), slice(x0 // KM, x1 // KM)
        ok[s] |= part[s] == 2
    return ok


def nearest(b):
    """Km from the box to the nearest kept wood, and its name."""
    return min((float(np.hypot(max(b[0] - e, 0, e - b[2]), max(b[1] - n, 0, n - b[3]))) / KM, w) for w, (e, n) in cover_today.SAID["kept_woods"].items())


def refused(b):
    """Why the box may not be cut, or nothing."""
    d, wood = nearest(b)
    if d * KM <= cover_today.SAID["kept_radius_m"]:
        return f"refused: {wood} is {d:.0f} km off"
    for island, (x0, y0, x1, y1) in SHUT.items():
        if b[0] < x1 * KM and b[2] > x0 * KM and b[1] < y1 * KM and b[3] > y0 * KM:
            return f"refused: {island}"
    return ""


def mask(b):
    if why := refused(b):
        raise SystemExit(why)
    return free()[1230 - b[3] // KM : 1230 - b[1] // KM, b[0] // KM : b[2] // KM]


def cover(b, out):
    if Path(out).exists():
        raise FileExistsError(out)
    ok, k = mask(b), CELL // FINE
    fine = np.zeros(((b[3] - b[1]) // FINE, (b[2] - b[0]) // FINE), "uint8")
    n = KM // FINE
    for r, c, r1, c1 in mapped_peat.rectangles(ok):
        fine[r * n : r1 * n, c * n : c1 * n] = cover_today.scotland((b[0] + int(c) * KM, b[3] - int(r1) * KM, b[0] + int(c1) * KM, b[3] - int(r) * KM), "HLCM_2024_EUNIS_LEVEL2")
    if odd := set(np.unique(fine)) - {0} - {c for v in KINDS.values() for c in v}:
        raise ValueError(f"classes not named: {odd}")
    on = np.kron(ok, np.ones((KM // CELL,) * 2, bool))
    got = {q: np.where(on, np.isin(fine, v).reshape(on.shape[0], k, on.shape[1], k).mean((1, 3)), np.nan).astype("f4") for q, v in KINDS.items()}
    head = dict(box=b, cell_m=CELL, crs="EPSG:27700", row_0="north", unit="share of the cell", kinds=list(KINDS), open_hill=["heather", "grass", "bare"], blank="nan: kept squares, never asked for", source="Scotland Habitat and Land Cover Map 2024, EUNIS level 2",
                licence="Open Government Licence v3.0", credit=cover_today.SAID["credit"]["scotland"], use="starts a run; judges nothing")
    np.savez_compressed(out, head=json.dumps(head), **got)
    Path(out).chmod(0o444)
    print(f"{out}: {ok.mean():.0%} of the box; its cells add to {np.nanmin(sum(got.values())):.3f} or more")


def listed(b):
    """Whether the peat map is dealt for this box."""
    named = [line.split("#")[0].strip() for line in LIST.read_text().splitlines()] if LIST.exists() else []
    return b in [box(n) for n in named if n]


def peat(b, out):
    """Scotland's mapped peat, off unless the box is on the written list or inside one that was opened before."""
    ok = mask(b)
    if not any(b[0] >= x0 and b[1] >= y0 and b[2] <= x1 and b[3] <= y1 for x0, y0, x1, y1 in OPENED.values()):
        if not listed(b):
            raise SystemExit(f"refused: the box is not on {LIST}")
        if Path(out).exists():
            raise FileExistsError(out)
        line = f"SCOTTISH PEAT MAP OPENED by orch 5fdc3d43 for wights' box {b[0]} {b[1]} {b[2]} {b[3]}"
        if line not in REGISTER.read_text():
            with REGISTER.open("a") as f:
                f.write(f"- {date.today():%d %b %Y}: {line}: {ok.sum()} squares of 1 km, SPENT for judging wold's bog; {(~ok).sum()} kept squares in it not asked for. (wold experiments/highland_box.py)\n")
    mapped_peat.cut(b, ok, out)


def ground(b, out):
    from wold.cut import cut
    from wold.grid import Grid
    from wold.sources import Raw

    mask(b)
    m = cut(Grid("EPSG:27700", CELL, b[0] - KM, b[1] - KM, b[2] + KM, b[3] + KM), "open", out, Raw.default(), region="britain", habitat_preset="mosaic", water="wild", more=("parts", "units", "streams"), margin=5000)
    print(out, m["shape"], m["licence"]["name"])


def clear(side=11):
    ok, n = free(), int(side)
    total = np.pad(ok.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    whole = total[n:, n:] - total[:-n, n:] - total[n:, :-n] + total[:-n, :-n] == n * n
    for r, c in np.argwhere(whole):
        x, y = int(c), 1230 - int(r) - n
        if y >= 660 and not refused(box(f"{x},{y},{n}")):
            yield x, y


if __name__ == "__main__":
    do, *rest = sys.argv[1:]
    if do == "check":
        for t in rest:
            b = box(t)
            print(t, refused(b) or f"cover on {mask(b).mean():.1%}; nearest kept wood {nearest(b)[1]}, {nearest(b)[0]:.0f} km")
    elif do == "open":
        for x, y in clear(*rest):
            print(f"{x},{y}")
    else:
        {"cover": cover, "peat": peat, "ground": ground}[do](box(rest[0]), rest[1])
