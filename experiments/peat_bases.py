"""The dated blanket-peat bases of Britain, dealt by place before any date is read (bog_history.yaml).

uv run python experiments/peat_bases.py STORE BASES.csv     reads only where they lie; writes checks/data/peat_bases_split.csv"""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.cluster.hierarchy import fcluster, linkage

from wold.store import fetch

ROOT, PLACE_M = Path(__file__).parents[1], 10_000
OUT = ROOT / "checks/data/peat_bases_split.csv"


def irish(lon: float, lat: float) -> bool:
    """Irish peat is closed, and the store has climate there. Dealt with the rest and then left out, so that the British places kept their parts."""
    return lon < -5.42 and lat < 55.27


def main(store: str, bases: str) -> None:
    at = sorted({(r["lon"], r["lat"]) for r in csv.DictReader(open(bases))})
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(*np.array(at, float).T)
    land = np.isfinite(fetch([0, 0, 660_000, 1_230_000], "open", store).fields["pr"].sum(-1))
    r, c = 1229 - (y // 1000).astype(int), (x // 1000).astype(int)
    on = (r >= 0) & (r < 1230) & (c >= 0) & (c < 660)
    on[on] = land[r[on], c[on]]
    at, x, y = [a for a, k in zip(at, on, strict=True) if k], x[on], y[on]
    place = fcluster(linkage(np.c_[x, y], "complete"), PLACE_M, "distance")
    name = {p: min(f"{a[0]},{a[1]}" for a, q in zip(at, place, strict=True) if q == p) for p in np.unique(place)}
    order = sorted(name.values(), key=lambda v: hashlib.sha256(f"wold peat bases {v}".encode()).hexdigest())
    cut = round(0.45 * len(order)), round(0.9 * len(order))
    part = {v: "build" if i < cut[0] else "test" if i < cut[1] else "sealed" for i, v in enumerate(order)}
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("lon lat x y place part".split())
        rows = [[*a, round(e), round(n), int(p), part[name[p]]] for a, e, n, p in zip(at, x, y, place, strict=True) if not irish(*map(float, a))]
        w.writerows(rows)
    print(f"{len(rows)} points in Britain, {len({r[4] for r in rows})} places;", {k: sum(r[5] == k for r in rows) for k in ("build", "test", "sealed")})


if __name__ == "__main__":
    main(*sys.argv[1:3])
