"""Britain's basal peat dates from two open world tables, dealt by place before any date is read (bog_history.yaml).

uv run python experiments/peat_starts.py STORE FOLDER     reads where they lie and nothing else; writes checks/data/peat_starts_split.csv

Treat 2016 and 2017, PANGAEA 864101 (CC BY 3.0) and 873065 (CC BY 4.0). A place that lies by one dealt before (peat_bases.py) keeps its part."""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from peat_bases import OUT as BEFORE
from peat_bases import PLACE_M, ROOT, irish
from pyproj import Transformer
from scipy.cluster.hierarchy import fcluster, linkage

from wold.store import fetch

OUT, SEA_M = ROOT / "checks/data/peat_starts_split.csv", 10.0  # under 10 m a base may be one of the closed sea-level points
FILES = ("pangaea_864101.tab", "pangaea_873065.tab")


def table(path: Path) -> list[dict]:
    rows = path.read_text(encoding="utf8", errors="replace").split("*/\n", 1)[1].splitlines()
    return list(csv.DictReader(rows, delimiter="\t", quoting=csv.QUOTE_NONE))


def main(store: str, folder: str) -> None:
    f = fetch([0, 0, 660_000, 1_230_000], "open", store).fields
    land, high = np.isfinite(f["pr"].sum(-1)), f["elevation"]
    to, seen, lost = Transformer.from_crs(4326, 27700, always_xy=True), {}, dict(sea=0, ireland=0)
    for name in FILES:
        for r in table(Path(folder) / name):
            try:
                lon, lat = float(r["Longitude"]), float(r["Latitude"])
            except (ValueError, TypeError):
                continue
            if not (-8.7 < lon < 2 and 49.8 < lat < 61):
                continue
            if irish(lon, lat):
                lost["ireland"] += 1
                continue
            x, y = to.transform(lon, lat)
            row, col = 1229 - int(y // 1000), int(x // 1000)
            if not (0 <= row < 1230 and 0 <= col < 660 and land[row, col]):
                continue
            if high[row, col] < SEA_M:
                lost["sea"] += 1
                continue
            v = seen.setdefault((round(lon, 4), round(lat, 4)), [x, y, 0])
            v[2] += 1
    at = sorted(seen)
    xy = np.array([seen[a][:2] for a in at])
    place = fcluster(linkage(xy, "complete"), PLACE_M, "distance")
    old = [(float(r["x"]), float(r["y"]), r["part"]) for r in csv.DictReader(open(BEFORE))]
    part, free = {}, {}
    for p in np.unique(place):
        mine = xy[place == p]
        close = [k for x, y, k in old if np.hypot(mine[:, 0] - x, mine[:, 1] - y).min() < PLACE_M]
        if close:
            part[p] = next(k for k in ("sealed", "test", "build") if k in close)  # never a shut place opened
        else:
            free[p] = min(f"{a[0]},{a[1]}" for a, q in zip(at, place, strict=True) if q == p)
    order = sorted(free, key=lambda p: hashlib.sha256(f"wold peat starts {free[p]}".encode()).hexdigest())
    cut = round(0.45 * len(order)), round(0.9 * len(order))
    part |= {p: "build" if i < cut[0] else "test" if i < cut[1] else "sealed" for i, p in enumerate(order)}
    with open(OUT, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow("lon lat x y place part before".split())
        w.writerows([*a, round(q[0]), round(q[1]), int(p), part[p], int(p not in free)] for a, q, p in zip(at, xy, place, strict=True))
    count = lambda ps: {k: sum(part[p] == k for p in ps) for k in ("build", "test", "sealed")}  # noqa: E731
    print(f"{len(at)} points, {sum(v[2] for v in seen.values())} rows, {len(part)} places; dealt before {count([p for p in part if p not in free])}, new {count(free)}; left out {lost}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
