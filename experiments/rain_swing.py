"""The spread of wold's rain from year to year over Met Office districts, against the districts' own figures (rain_swing.yaml).

uv run python experiments/rain_swing.py DISTRICTS build|test [GRID]       GRID where the source's rain is kept, npz"""

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from old_years import against_round
from old_years_district import district
from pyproj import Transformer

from wold.sources.records import _ask, _axes, _packing

STRIDE = 6  # nodes, 25 km
# Boxes inside each district, km on the National Grid: west, south, east, north
BOX = {"East_Anglia": (540, 210, 650, 345), "Scotland_E": (310, 650, 420, 860), "Scotland_W": (160, 560, 300, 740), "Midlands": (330, 215, 480, 365),
       "Northern_Ireland": (30, 480, 160, 600), "England_NW_and_N_Wales": (230, 300, 390, 590), "England_E_and_NE": (400, 380, 520, 600),
       "Scotland_N": (90, 780, 330, 980), "England_SE_and_Central_S": (400, 100, 640, 200), "England_SW_and_S_Wales": (180, 40, 380, 250)}
PARTS = {"build": list(BOX)[:5], "test": list(BOX)[5:]}
SEASONS = {"summer half": slice(3, 9), "winter": [0, 1, 11], "year": slice(0, 12)}


def grid(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        lats, lons, n = _axes()
        n -= n % 12
        i, j = (np.where((a > lo) & (a < hi))[0] for a, lo, hi in ((lats, 49.9, 59.0), (lons, -8.2, 1.8)))
        i, j = i[::STRIDE], j[::STRIDE]

        def part(t):
            text = _ask("ppt", f"ppt.ppt[{t}:1:{min(t + 151, n - 1)}][{i[0]}:{STRIDE}:{i[-1]}][{j[0]}:{STRIDE}:{j[-1]}]")
            rows = re.findall(r"^\[\d+\]\[\d+\], (.+)$", text, re.M)
            return np.array([[float(v) for v in r.split(",")] for r in rows]).reshape(-1, len(i), len(j))

        with ThreadPoolExecutor(3) as ex:
            v = np.concatenate(list(ex.map(part, range(0, n, 152))))
        scale, offset, fill = _packing("ppt")
        np.savez_compressed(path, rain=np.where(v == fill, np.nan, v * scale + offset).astype("float32"), lat=lats[i], lon=lons[j], first=1950)
    return dict(np.load(path))


def main(districts: str, part: str, path: str) -> None:
    g = grid(Path(path))
    lon, lat = np.meshgrid(g["lon"], g["lat"])
    x, y = (v / 1000 for v in Transformer.from_crs(4326, 27700, always_xy=True).transform(lon, lat))
    rain = g["rain"].reshape(-1, 12, *lon.shape)
    land = np.isfinite(rain).all((0, 1))
    print("spread of the source over the district's own; how well it follows; then the middle single node's spread over the district's")
    rows = []
    for name in PARTS[part]:
        w, s, e, n = BOX[name]
        on = land & (x >= w) & (x < e) & (y >= s) & (y < n)
        years, area = district(Path(districts), name)
        now = [k for k in range(len(years)) if years[k] >= 1950 and years[k] < 1950 + len(rain)]
        mean = against_round({1950 + k: rain[k][:, on].mean(1) for k in range(len(rain))}, True)
        each = [against_round({1950 + k: rain[k][:, a, b] for k in range(len(rain))}, True) for a, b in zip(*np.nonzero(on), strict=True)]
        line, r = f"{name:26s}{on.sum():3d} nodes", []
        for title, m in SEASONS.items():
            own = np.array([area[k, m, 0].mean() for k in now])
            a = np.array([mean[years[k]][m].mean() for k in now])
            one = np.median([np.std([q[years[k]][m].mean() for k in now]) for q in each])
            r += [a.std() / own.std(), np.corrcoef(a, own)[0, 1], one / own.std()]
            line += f" | {title} {r[-3]:.2f}, {r[-2]:.2f}; {r[-1]:.2f}"
        rows.append(r)
        print(line)
    print("middle", np.round(np.median(rows, 0), 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
