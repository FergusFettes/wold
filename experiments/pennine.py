"""What do the Pennines have that no other hills have, and which of it could make their deep peat? (pennine.yaml). Building squares of the peat maps alone; sums by place, never a square.

uv run --with scikit-learn --with shapely --with pyproj python experiments/pennine.py STEP STORE COUNTRIES LANDIS    WOLD_RAW_PATH set
sizes    what each part of the country has of each thing; reads no peat
places   hills outside the Pennines beside what the Pennines, and what Wales, have at like water and warmth
shelves  do broad flat shelves and high tops, seen on the 50 m map, close the gap?
Soil data (c) Cranfield University (LandIS), Open Licence; only for looking. Heights: OS Terrain 50, OGL. Climate: HadUK-Grid, OGL."""

import sys

import numpy as np
import peat_part
import rock_leak
from scipy.ndimage import label, maximum_filter, minimum_filter, uniform_filter

from wold.grid import Grid
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.terrain import os_terrain50
from wold.store import fetch, load_manifest

DRAWS = 300
# km east and north; the first that holds a square has it
BOXES = {"Bowland": (345, 378, 440, 470), "Pennines": (370, 435, 345, 575), "Lake hills": (305, 370, 480, 545), "Cheviot": (370, 410, 600, 632), "Northumberland fells": (360, 420, 575, 610), "North York Moors": (440, 510, 475, 515), "Glamorgan uplands": (270, 328, 180, 212), "Exmoor": (265, 305, 125, 152), "Dartmoor": (250, 282, 55, 98), "Bodmin Moor": (208, 232, 65, 90)}  # fmt: skip
BANDED = ("Northumberland fells", "North York Moors", "Glamorgan uplands")
UNBANDED = ("Cheviot", "Dartmoor", "Bodmin Moor", "Lake hills")
CLIMATE, LAND = ("spare", "summer", "warm"), ("broad", "stepped", "lift")


def terrain(row, col):
    """Of each square: ground at 3 degrees or less; the part of it in flats of 10 ha or more; flat ground with 20 m of fall within 500 m; and its height over the mean within 10 km."""
    out, raw, mean = (
        {k: np.full(len(row), np.nan) for k in ("flat", "broad", "stepped")},
        Raw.default(download=False),
        np.full((700, 660), np.nan),
    )
    for top in range(0, 700, 100):  # rows from 700 km north
        for left in range(0, 660, 110):
            g = Grid(
                "EPSG:27700",
                50,
                left * 1000 - 1000,
                (600 - top) * 1000 - 1000,
                (left + 110) * 1000 + 1000,
                (700 - top) * 1000 + 1000,
            )
            z = os_terrain50(raw, g)
            if not np.isfinite(z).any():
                continue
            z = np.nan_to_num(z)
            mean[top : top + 100, left : left + 110] = (
                z[20:-20, 20:-20].reshape(100, 20, 110, 20).mean((1, 3))
            )
            dy, dx = np.gradient(uniform_filter(z, 3), 50)
            flat = np.hypot(dx, dy) <= np.tan(np.radians(3))
            name, n = label(flat)
            broad = flat & (np.bincount(name.ravel(), minlength=n + 1)[name] >= 40)
            step = flat & (
                np.maximum(maximum_filter(z, 21) - z, z - minimum_filter(z, 21)) >= 20
            )
            r, c = row - 530 - top, col - left
            on = (r >= 0) & (r < 100) & (c >= 0) & (c < 110)
            for k, v in (("flat", flat), ("broad", broad), ("stepped", step)):
                out[k][on] = (
                    v[20:-20, 20:-20]
                    .reshape(100, 20, 110, 20)
                    .mean((1, 3))[r[on], c[on]]
                )
    out["lift"] = (mean - uniform_filter(np.nan_to_num(mean), 21))[row - 530, col]
    return out


def ground(store, countries):
    import xarray as xr

    f, units, raw = (
        fetch(BRITAIN, "open", store).fields,
        load_manifest(store, "open")["fields"],
        Raw.default(download=False),
    )
    net = f["pr"] - f["pet"]
    spare, warm = net.sum(2), f["tas"].max(2)
    row, col = np.nonzero(np.isfinite(f["rock_unit"]) & (spare >= 400) & (warm <= 15))
    nation = rock_leak.nations(
        countries, col * 1000.0 + 500, (1229 - row) * 1000.0 + 500
    )
    on = np.isin(nation, ("England", "Wales")) & peat_part.building(row, col)
    row, col, nation = row[on], col[on], nation[on]
    north = 1229 - row
    place = np.where(nation == "Wales", "Wales", "other").astype(object)
    for k, (w, e, s, n) in reversed(BOXES.items()):
        place[
            (col >= w)
            & (col < e)
            & (north >= s)
            & (north < n)
            & ((nation == "England") | (k == "Glamorgan uplands"))
        ] = k
    path = next(
        p for d in raw.dirs for p in d.glob("hadukgrid/sun_hadukgrid_uk_1km_*.nc")
    )
    with xr.open_dataset(path) as d:
        sun = d["sun"].values[5:8].sum(0)[north + 200, col + 200]
    named = {
        k: np.array(units[k]["enum"], object)[np.nan_to_num(f[k][row, col]).astype(int)]
        for k in ("rock_unit", "drift_unit")
    }
    return {"row": row, "col": col, "nation": nation, "place": place, "block": row // 10 * 1000 + col // 10, "spare": spare[row, col], "summer": net[row, col, 4:8].sum(1), "warm": warm[row, col], "sun": sun,
            "rock": named["rock_unit"], "drift": named["drift_unit"], "high": f["elevation"][row, col], **terrain(row, col)}  # fmt: skip


def sizes(g, _):
    cool = (g["spare"] >= 600) & (g["spare"] < 1500) & (g["warm"] <= 14.5)
    groups = {
        "Pennines, grit": (g["place"] == "Pennines") & (g["rock"] == "millstone_grit"),
        "Pennines, other rock": (g["place"] == "Pennines")
        & (g["rock"] != "millstone_grit"),
        **{
            k: g["place"] == k
            for k in (*(k for k in BOXES if k != "Pennines"), "Wales")
        },
    }
    for head, band in (
        ("600 to 1,500 mm to spare, warmest month to 14.5", cool),
        ("400 mm and over, to 15", np.ones(len(cool), bool)),
    ):
        print(head)
        for k, on in groups.items():
            q = on & band
            if q.sum() < 10:
                print(f"  {k}: {q.sum()} squares, too few")
                continue
            mid = {
                v: np.median(g[v][q])
                for v in ("spare", "summer", "warm", "sun", "high", "lift")
            }
            part = {v: 100 * np.nanmean(g[v][q]) for v in ("flat", "broad", "stepped")}
            drift = {
                v: 100 * np.isin(g["drift"][q], n).mean()
                for v, n in (
                    ("till", ("till", "clayey_till")),
                    ("head", ("head_colluvium",)),
                )
            }
            print(
                f"  {k}: {q.sum()} squares, {len(np.unique(g['block'][q]))} blocks | "
                + ", ".join(
                    f"{a} {v:.0f}" if a != "warm" else f"{a} {v:.1f}"
                    for a, v in {**mid, **part, **drift}.items()
                )
            )


def taught(g, deep, teach, ask, by):
    """Deep peat that the squares asked would have, had they what the squares taught have at like `by`."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    x = np.column_stack([g[k] for k in by])
    return (
        HistGradientBoostingRegressor(
            max_iter=80,
            learning_rate=0.08,
            max_leaf_nodes=8,
            min_samples_leaf=30,
            random_state=0,
        )
        .fit(x[teach], deep[teach])
        .predict(x[ask])
    )


def drawn(block, on, rng):
    """Rows of `on`, its 10 km blocks drawn again."""
    q = np.flatnonzero(on)
    u, w = np.unique(block[q], return_inverse=True)
    return np.repeat(
        q, np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[w]
    )


def told(v):
    return f"{v[0]:.0f} ({np.nanquantile(v[1:], 0.05):.0f} to {np.nanquantile(v[1:], 0.95):.0f})"


def places(g, landis):
    deep = 100 * rock_leak.soil_peat(landis, g["row"], g["col"])
    rng, kind = (
        np.random.default_rng(1201),
        {**dict.fromkeys(BANDED, "bands"), **dict.fromkeys(UNBANDED, "no bands")},
    )
    pennine, wales = g["place"] == "Pennines", g["place"] == "Wales"
    for k in (*(k for k in BOXES if k != "Pennines"), "Wales"):
        on = g["place"] == k
        n = len(np.unique(g["block"][on]))
        if on.sum() < 20 or n < 3:
            print(f"  {k}: {on.sum()} squares in {n} blocks, too few")
            continue
        got = []
        for i in range(DRAWS + 1):
            p, w, q = (
                np.flatnonzero(v) if not i else drawn(g["block"], v, rng)
                for v in (pennine, wales, on)
            )
            got.append(
                (
                    deep[q].mean(),
                    taught(g, deep, p, q, CLIMATE).mean(),
                    taught(g, deep, w, q, CLIMATE).mean(),
                )
            )
        a = np.array(got).T
        inside = np.mean(
            [
                (g[v][on] >= g[v][pennine].min()) & (g[v][on] <= g[v][pennine].max())
                for v in CLIMATE
            ]
        )
        print(
            f"  {k} ({kind.get(k, 'not in the verdict')}): {on.sum()} squares in {n} blocks; has {told(a[0])}; as the Pennines {told(a[1])}; as Wales {told(a[2])}; of the Pennines' share {told(100 * a[0] / np.maximum(a[1], 1))} %; climate within theirs {100 * inside:.0f} %"
        )


def shelves(g, landis):
    deep = 100 * rock_leak.soil_peat(landis, g["row"], g["col"])
    rng = np.random.default_rng(1202)
    ask = (g["place"] == "Pennines") & (g["rock"] == "millstone_grit")
    teach = ~np.isin(g["place"], ("Pennines", "Bowland"))
    arms = {
        "climate": CLIMATE,
        "and slope of the square": (*CLIMATE, "flat"),
        "and shelves": (*CLIMATE, "broad", "stepped"),
        "and lift": (*CLIMATE, "lift"),
        "and shelves and lift": (*CLIMATE, *LAND),
    }
    got = []
    for i in range(DRAWS + 1):
        t, q = (
            np.flatnonzero(v) if not i else drawn(g["block"], v, rng)
            for v in (teach, ask)
        )
        got.append(
            [
                deep[q].mean(),
                *(taught(g, deep, t, q, by).mean() for by in arms.values()),
            ]
        )
    a = np.array(got).T
    print(
        f"{ask.sum()} grit squares, {teach.sum()} elsewhere; the grit has {told(a[0])}"
    )
    for k, v in zip(arms, a[1:], strict=True):
        print(
            f"  {k}: others would have {told(v)}; gap closed beside climate alone {told(100 * (v - a[1]) / (a[0] - a[1]))} %"
        )


if __name__ == "__main__":
    step, store, countries, landis = sys.argv[1:]
    {"sizes": sizes, "places": places, "shelves": shelves}[step](
        ground(store, countries), landis
    )
