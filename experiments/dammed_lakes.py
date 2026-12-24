"""The loch survey of 1910 against today's map, on lochs no dam changed (dammed_lakes.yaml).

uv run python experiments/dammed_lakes.py LOCHS.csv [HAND.csv]     a minute; WOLD_RAW_PATH set. LOCHS.csv is the librarian's table"""

import csv
import re
import sys
import unicodedata

import numpy as np
import shapely

from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import _hydrolakes, _vmd, _water_names
from wold.sources.terrain import LETTERS

NEAR_M, ACRE_KM2 = 5000.0, 0.0040468564


def corner(square: str) -> tuple[int, int]:
    """South-west corner, m, of a square such as NN 4309."""
    a, b = (LETTERS.index(c) for c in square[:2])
    digits = re.sub(r"\D", "", square)
    half = len(digits) // 2
    e, n = ((a - 2) % 5) * 5 + b % 5, 19 - a // 5 * 5 - b // 5
    return int((e * 100 + int(digits[:half])) * 1000), int((n * 100 + int(digits[half:])) * 1000)


def plain(name: str) -> str:
    """'Awe, Loch' and 'Loch Awe' as one: letters only, no accents, the word after the comma put first."""
    a, _, b = name.partition(",")
    text = unicodedata.normalize("NFKD", f"{b} {a}" if b else a).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", text)


def main(table: str, hand: str = "") -> None:
    raw = Raw.default(download=False)
    rows = [r for r in csv.DictReader(open(table)) if r["usable"] == "yes"]
    at = np.array([corner(r["grid_1km"]) for r in rows], float) + 500
    area, found, dam = np.array([float(r["area_km2"]) for r in rows]), np.full(len(rows), np.nan), np.zeros(len(rows), bool)
    alone = np.zeros(len(rows), bool)  # the map writes no other name on that water
    for e, n in sorted({(int(x // 1e5), int(y // 1e5)) for x, y in at}):
        g = Grid("EPSG:27700", 1000.0, e * 100_000 - 10_000, n * 100_000 - 10_000, e * 100_000 + 110_000, n * 100_000 + 110_000)
        water = np.asarray(_vmd(raw, g, "SurfaceWater_Area").geometry.values)
        tree, names, lakes = shapely.STRtree(water), _water_names(raw, g.bounds), _hydrolakes(raw, g)
        called, spot = np.array([plain(str(v)) for v in names["name"]]), np.asarray(names.geometry.values)
        changed = np.asarray(lakes.geometry.values)[lakes["Lake_type"].to_numpy(int) > 1]
        for i in np.flatnonzero((at // 1e5 == [e, n]).all(1)):
            here = spot[(called == plain(rows[i]["name"])) & (shapely.distance(spot, shapely.Point(at[i])) <= NEAR_M)]
            if len(here) != 1:
                continue
            mine, new = set(), set(tree.query(here[0], predicate="intersects").tolist())
            while new:  # one lake may be cut at a map edge
                mine |= new
                new = set(tree.query(water[list(new)], predicate="intersects")[1].tolist()) - mine
            if mine:
                best = shapely.union_all(water[list(mine)])
                found[i], dam[i] = best.area / 1e6, len(changed) > 0 and shapely.intersects(changed, best).any()
                alone[i] = len(set(called[shapely.intersects(best, spot)])) == 1
    ratio = found / area
    ok = np.isfinite(ratio) & ~dam
    q = np.quantile(ratio[ok], [0.05, 0.25, 0.5, 0.75, 0.95]).round(3)
    if hand:
        read = {r["grid_1km"]: r for r in csv.DictReader(open(hand)) if not r["level_changed_since_1904"].lower().startswith("yes")}
        off = []
        for i, row in enumerate(rows):
            if h := read.get(row["grid_1km"]):
                own = float(re.match(r"[0-9.]+", h["area_acres"])[0]) * ACRE_KM2
                off.append(found[i] / own)
                print(f"  {row['name'][:28]:29} read {own:5.2f}  mapped {found[i]:5.2f} km2  {off[-1]:.3f}")
        off = np.array(off)
        print(f"by hand, {len(off)}: middle {np.median(off):.3f}; within 5 % {np.sum(np.abs(off - 1) < 0.05)}, within 15 % {np.sum(np.abs(off - 1) < 0.15)}")
        return
    print(f"{len(rows)} lochs marked usable; no single water of that name within {NEAR_M:.0f} m {np.isnan(ratio).sum()}, with a dam {dam.sum()}, left {ok.sum()}")
    print(f"mapped over surveyed area: {q}; within 5 % {np.mean(np.abs(ratio[ok] - 1) < 0.05):.0%}, within 15 % {np.mean(np.abs(ratio[ok] - 1) < 0.15):.0%}")
    one = ok & alone
    print(f"of these, water with one name on it, {one.sum()}: middle {np.median(ratio[one]):.3f}; within 5 % {np.mean(np.abs(ratio[one] - 1) < 0.05):.0%}, within 15 % {np.mean(np.abs(ratio[one] - 1) < 0.15):.0%}")
    lot = np.sort(np.random.default_rng(1910).choice(np.flatnonzero(one & (area >= 0.3)), 15, replace=False))
    print("by lot, 0.3 km2 or more, to be read by hand:", "; ".join(f"{rows[i]['name']} ({rows[i]['grid_1km']}, {rows[i]['basin']})" for i in lot))
    for i in np.flatnonzero(ok & (np.abs(ratio - 1) >= 0.15)):
        print(f"  {rows[i]['name'][:30]:31}{rows[i]['grid_1km']}  surveyed {area[i]:6.2f}  mapped {found[i]:6.2f} km2")


if __name__ == "__main__":
    main(*sys.argv[1:])
