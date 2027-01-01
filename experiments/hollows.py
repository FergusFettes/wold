"""Does ground fed from above, by one rule on open heights, explain why Wales has less deep peat than Scotland? (hollows.yaml). Building squares of the peat maps alone, through peat_part.py; sums only.

uv run --with scikit-learn --with shapely --with pyproj --with geopandas python experiments/hollows.py STEP KEPT STORE COUNTRIES LANDIS    WOLD_RAW_PATH set
land     from OS Terrain 50, each building square's 400 cells of 50 m: fed, shut, slope. Writes KEPT; reads no peat
count    how much fed ground each nation has, at like water and slope; reads no peat
peat     the two soil maps at 100 points a square, written beside KEPT
inside   deep peat on fed ground and off it, inside squares
between  Wales's deep peat as a share of what Scotland would have in its place, without and with hollows
Soil data (c) Cranfield University (LandIS), Open Licence, and James Hutton Institute, Open Government Licence; only for looking. Heights: OS Terrain 50, OGL."""

import heapq
import json
import sys

import numpy as np
import peat_part
import rock_leak
from numba import njit
from pennine import drawn, taught, told
from scipy.ndimage import uniform_filter

from wold.grid import Grid
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.terrain import os_terrain50
from wold.store import fetch

FLAT, LEAST, MOST, SHUT, PAD = (
    3.0,
    1.5,
    200.0,
    1.0,
    4000,
)  # degrees; ha from above, at least and at most; m below the lip; m
DRAWS = 300
NATIONS = ("Scotland", "Wales", "England")
WET, STEEP = (400, 700, 1000, 1500, 2000, 9000), (0, 4, 8, 90)


@njit(cache=False)
def drained(z):
    """Heights with every pit filled to its lip, and ha of ground above each cell, water going the steepest way down."""
    ny, nx = z.shape
    full, seen, to = z.copy(), np.zeros((ny, nx), np.bool_), np.full(ny * nx, -1)
    order, n = np.empty(ny * nx, np.int64), 0
    heap = [(z[0, 0], 0)]
    seen[0, 0] = True
    for r in range(ny):
        for c in range(nx):
            if (r in (0, ny - 1) or c in (0, nx - 1)) and not seen[r, c]:
                seen[r, c] = True
                heapq.heappush(heap, (z[r, c], r * nx + c))
    while heap:
        h, k = heapq.heappop(heap)
        order[n] = k
        n += 1
        r, c = k // nx, k % nx
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                a, b = r + dr, c + dc
                if 0 <= a < ny and 0 <= b < nx and not seen[a, b]:
                    seen[a, b] = True
                    full[a, b] = max(z[a, b], h)
                    to[a * nx + b] = k
                    heapq.heappush(heap, (full[a, b], a * nx + b))
    area = np.full(ny * nx, 0.25)
    for i in range(n - 1, -1, -1):
        k = order[i]
        r, c = k // nx, k % nx
        best, way = 0.0, to[k]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                a, b = r + dr, c + dc
                if (dr or dc) and 0 <= a < ny and 0 <= b < nx:
                    fall = (full[r, c] - full[a, b]) / np.hypot(dr, dc)
                    if fall > best:
                        best, way = fall, a * nx + b
        if way >= 0:
            area[way] += area[k]
    return full, area.reshape(ny, nx)


def setting(store, countries):
    f = fetch(BRITAIN, "open", store).fields
    spare, warm = (f["pr"] - f["pet"]).sum(2), f["tas"].max(2)
    row, col = np.nonzero(np.isfinite(f["rock_unit"]) & (spare >= 400) & (warm <= 15))
    on = peat_part.building(row, col)
    row, col = row[on], col[on]
    nation = rock_leak.nations(
        countries, col * 1000.0 + 500, (1229 - row) * 1000.0 + 500
    )
    on = np.isin(nation, NATIONS)
    row, col, nation = row[on], col[on], nation[on]
    net = (f["pr"] - f["pet"])[row, col]
    return {
        "row": row,
        "col": col,
        "nation": nation,
        "spare": spare[row, col],
        "summer": net[:, 4:8].sum(1),
        "warm": warm[row, col],
        "slope": f["slope"][row, col],
        "water": np.nan_to_num(f["open_water_fraction"][row, col]),
        "block": row // 20 * 1000 + col // 20,
    }


def land(kept, store, countries, _):
    g, raw = setting(store, countries), Raw.default(download=False)
    fed, shut, still = (np.zeros((len(g["row"]), 400), bool) for _ in range(3))
    size, edge = 100, PAD // 50
    for top in range(0, 1230, size):
        for left in range(0, 660, size):
            on = np.flatnonzero(
                (g["row"] // size == top // size) & (g["col"] // size == left // size)
            )
            if not len(on):
                continue
            box = Grid(
                "EPSG:27700",
                50,
                left * 1000 - PAD,
                (1230 - top - size) * 1000 - PAD,
                (left + size) * 1000 + PAD,
                (1230 - top) * 1000 + PAD,
            )
            z = np.nan_to_num(os_terrain50(raw, box))
            full, area = drained(z)
            dy, dx = np.gradient(uniform_filter(z, 3), 50)
            flat = np.hypot(dx, dy) <= np.tan(np.radians(FLAT))
            lake = (np.abs(uniform_filter(z, 3) - z) < 1e-6) & (
                uniform_filter(z * z, 3) - uniform_filter(z, 3) ** 2 < 1e-6
            )  # the map draws lakes dead level
            for out, v in (
                (shut, (full - z >= SHUT) & ~lake),
                (fed, flat & (area >= LEAST) & (area <= MOST) & ~lake),
                (still, lake),
            ):
                cells = (
                    v[edge:-edge, edge:-edge]
                    .reshape(size, 20, size, 20)
                    .swapaxes(1, 2)
                    .reshape(size, size, 400)
                )
                out[on] = cells[g["row"][on] - top, g["col"][on] - left]
    np.savez_compressed(
        kept,
        **{k: v for k, v in g.items() if k != "nation"},
        nation=g["nation"].astype(str),
        fed=fed,
        shut=shut,
        lake=still,
    )
    print(
        f"{len(g['row'])} building squares:",
        {n: int((g["nation"] == n).sum()) for n in NATIONS},
    )


def hollow(z):
    dry = np.maximum((~z["lake"]).sum(1), 1)
    return {
        "hollow": 100 * (z["fed"] | z["shut"]).sum(1) / dry,
        "fed": 100 * z["fed"].sum(1) / dry,
        "shut": 100 * z["shut"].sum(1) / dry,
    }


def count(kept, *_):
    z = dict(np.load(kept))
    h = hollow(z)
    cell = np.digitize(z["spare"], WET) * 10 + np.digitize(z["slope"], STEEP)

    def alike(
        q, v
    ):  # England and Wales in Scotland's place: each cell of water and slope weighted as Scotland has it, where all three are there
        by = {
            n: {
                c: v[q[(z["nation"][q] == n) & (cell[q] == c)]]
                for c in np.unique(cell[q])
            }
            for n in NATIONS
        }
        both = [c for c in by["Scotland"] if all(len(by[n][c]) >= 5 for n in NATIONS)]
        w = np.array([len(by["Scotland"][c]) for c in both], float)
        return [
            float((w * [by[n][c].mean() for c in both]).sum() / w.sum())
            for n in NATIONS
        ] + [w.sum() / sum(len(v) for v in by["Scotland"].values())]

    for name, v in h.items():
        rng, every = np.random.default_rng(1301), np.ones(len(v), bool)
        got = np.array(
            [
                alike(np.arange(len(v)) if not i else drawn(z["block"], every, rng), v)
                for i in range(DRAWS + 1)
            ]
        ).T
        raw = ", ".join(f"{n} {v[z['nation'] == n].mean():.1f}" for n in NATIONS)
        print(
            f"  {name}, % of ground as it is: {raw}; at like water and slope: "
            + ", ".join(f"{n} {told1(a)}" for n, a in zip(NATIONS, got, strict=False))
            + f"; Wales over Scotland {told2(got[1] / got[0])}; {100 * got[3][0]:.0f} % of Scotland's squares have likes in both"
        )
    for a, b in zip(WET[:-1], WET[1:], strict=True):
        print(
            f"  {a} to {b} mm: "
            + "; ".join(
                f"{n} "
                + ", ".join(
                    f"{h['hollow'][q].mean():.0f} ({q.sum()})"
                    for s, t in zip(STEEP[:-1], STEEP[1:], strict=True)
                    if (
                        q := (z["nation"] == n)
                        & (z["spare"] >= a)
                        & (z["spare"] < b)
                        & (z["slope"] >= s)
                        & (z["slope"] < t)
                    ).sum()
                    >= 20
                )
                for n in NATIONS
            )
        )


def told1(v):
    return f"{v[0]:.1f} ({np.nanquantile(v[1:], 0.05):.1f} to {np.nanquantile(v[1:], 0.95):.1f})"


def told2(v):
    return f"{v[0]:.2f} ({np.nanquantile(v[1:], 0.05):.2f} to {np.nanquantile(v[1:], 0.95):.2f})"


LIKE = ("spare", "summer", "warm", "slope")


def lattice(landis, row, col, scots):
    """Share of deep peat in the soil map at 100 points a square, 100 m apart, on building squares only; and the middle size of the map's pieces there, ha."""
    import geopandas as gpd
    import shapely

    peat_part.only_building(row, col)
    step = np.arange(1, 20, 2) * 50.0 + 25  # the middle of every other 50 m cell
    north, east = (v.ravel() for v in np.meshgrid(1000 - step, step, indexing="ij"))
    x, y = (
        (col[:, None] * 1000.0 + east).ravel(),
        ((1229 - row)[:, None] * 1000.0 + north).ravel(),
    )
    points, got, size = shapely.points(x, y), np.zeros(len(x), "f4"), {}
    tree = shapely.STRtree(points)
    south = ~np.repeat(scots, 100)

    def put(shape, v, keep, sizes):
        near = tree.query(shape, predicate="intersects")
        near = near[keep[near]]
        if len(near):
            got[near] = v
            sizes.append((shape.area / 1e4, len(near)))

    bog = {
        r["SERIES"]
        for r in rock_leak.whole(landis, "SOILSERIES")
        if 10 <= float(r["SUBGROUP"] or 0) < 11
    }
    every, wet = {}, {}
    for r in rock_leak.whole(landis, "NATMAPassociations"):
        every[r["MUSID"]] = every.get(r["MUSID"], 0) + r["SERIES_PC"]
        wet[r["MUSID"]] = wet.get(r["MUSID"], 0) + r["SERIES_PC"] * (r["SERIES"] in bog)
    size["LandIS"] = []
    with open(f"{landis}/NationalSoilMap.all.jsonl") as h:
        next(h)
        for line in h:
            r = json.loads(line)
            rings = [
                np.array(v)[:, :2]
                for v in (r.get("g") or {}).get("rings") or []
                if len(v) >= 4
            ]
            if not rings or not len(
                tree.query(
                    shapely.box(
                        *np.min([v.min(0) for v in rings], 0),
                        *np.max([v.max(0) for v in rings], 0),
                    )
                )
            ):
                continue
            shape = None
            for v in rings:
                one = shapely.make_valid(shapely.Polygon(v))
                shape = (
                    one if shape is None else shapely.symmetric_difference(shape, one)
                )
            u = r["a"]["MUSID"]
            put(
                shape, wet[u] / every[u] if every.get(u) else 0.0, south, size["LandIS"]
            )
    path = Raw.default(download=False).find("hutton/soils250k_v1_4.zip")
    s = gpd.read_file(
        f"/vsizip/{path.resolve()}/Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp",
        columns=[f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_")],
    )
    v = (
        sum(
            s[f"PCENT{i}"].astype(float).fillna(0)
            * s[f"MSG13_{i}"].fillna("").str.endswith("peats")
            for i in range(1, 9)
        )
        / 100
    )
    size["Hutton"] = []
    for shape, share in zip(s.geometry, v, strict=True):
        put(shape, share, ~south, size["Hutton"])
    return got.reshape(len(row), 100), size


def peat(kept, store, countries, landis):
    """Reads the soil maps once and keeps the points beside KEPT, out of git."""
    z = np.load(kept)
    got, size = lattice(landis, z["row"], z["col"], z["nation"] == "Scotland")
    np.savez_compressed(kept.replace("land", "peat"), peat=got)
    for k, v in size.items():
        a, n = np.array(v).T
        print(
            f"  {k}: {len(a)} pieces; half the points lie in pieces over {np.sort(a)[::-1][np.searchsorted(np.cumsum(n[np.argsort(-a)]), n.sum() / 2)]:.0f} ha; half the pieces are over {np.median(a):.0f} ha"
        )


def fine(kept):
    from scipy.ndimage import maximum_filter

    z, p = (
        dict(np.load(kept)),
        100 * np.load(kept.replace("land", "peat"))["peat"].astype(float),
    )
    low = (z["fed"] | z["shut"]).reshape(-1, 20, 20)
    near = maximum_filter(low, size=(1, 7, 7))  # 150 m on every side, inside the square
    pick = lambda v: v[:, 1::2, 1::2].reshape(len(v), 100)  # noqa: E731
    return z, p, pick(low), pick(near), pick(z["lake"].reshape(-1, 20, 20))


def mean(p, on):
    """Of each square, the mean of p where on; nan where none is."""
    n = on.sum(1)
    return np.where(n > 0, (p * on).sum(1) / np.maximum(n, 1), np.nan)


def inside(kept, *_):
    z, p, low, near, lake = fine(kept)
    rng = np.random.default_rng(1302)
    both = ((low & ~lake).sum(1) >= 5) & ((~low & ~lake).sum(1) >= 5)
    at, off = mean(p, low & ~lake), mean(p, ~low & ~lake)
    for n in NATIONS:
        q = both & (z["nation"] == n)
        rows = [np.flatnonzero(q), *(drawn(z["block"], q, rng) for _ in range(DRAWS))]
        print(
            f"  {n}: {q.sum()} squares; deep peat on hollows {told([at[r].mean() for r in rows])}, off them {told([off[r].mean() for r in rows])}; times {told2(np.array([at[r].mean() / off[r].mean() for r in rows]))}; of all its deep peat on hollow ground {100 * (p * (low & ~lake))[z['nation'] == n].sum() / (p * ~lake)[z['nation'] == n].sum():.0f} %"
        )


def between(kept, *_):
    z, p, low, near, lake = fine(kept)
    g = {**{k: z[k].astype(float) for k in LIKE}, **hollow(z)}
    whole, off, away = mean(p, ~lake), mean(p, ~low & ~lake), mean(p, ~near & ~lake)
    rng = np.random.default_rng(1303)
    print(
        f"  Scotland's soil map and wold's water, July and slope; {DRAWS} draws of 20 km blocks"
    )
    for asked, by in (("Wales", "Scotland"), ("England", "Scotland")):
        a, b = z["nation"] == asked, z["nation"] == by
        arms = {
            "like water, July and slope": (whole, LIKE),
            "and hollows alike": (whole, (*LIKE, "hollow")),
            "and fed and shut alike, each": (whole, (*LIKE, "fed", "shut")),
            "peat off the hollows only": (off, LIKE),
            "peat 150 m and more from them": (away, LIKE),
        }
        got = {k: [] for k in arms}
        for i in range(DRAWS + 1):
            q, t = (
                np.flatnonzero(v) if not i else drawn(z["block"], v, rng)
                for v in (a, b)
            )
            for k, (v, use) in arms.items():
                e, f = q[np.isfinite(v[q])], t[np.isfinite(v[t])]
                got[k].append(v[e].mean() / max(taught(g, v, f, e, use).mean(), 0.1))
        first = np.log(got["like water, July and slope"])
        for k, v in got.items():
            print(
                f"  {asked} over {by}, {k}: {told2(np.array(v))}; of the gap gone {told(100 * (1 - np.log(v) / first))} %"
            )


if __name__ == "__main__":
    step, *rest = sys.argv[1:]
    {"land": land, "count": count, "peat": peat, "inside": inside, "between": between}[
        step
    ](*rest)
