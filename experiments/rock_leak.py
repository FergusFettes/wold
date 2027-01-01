"""What the soil survey's own pits say lies under wet hills of old Welsh shale and of Millstone Grit (rock_leak.yaml). Building pits alone; counts and shares, never a pit.

Run with pits or map, then STORE COUNTRIES LANDIS. map: deep peat by the soil map on every cool wet building square of the peat map (peat_part.py). Soil data (c) Cranfield University (LandIS), Open Licence; only for looking, never an input to peat through time."""

import json
import sys
from pathlib import Path

import numpy as np
import peat_part

from wold.history.guard import BRITAIN
from wold.store import fetch, load_manifest

ROCKS = ("older_hard_rock", "old_red_wales", "millstone_grit")
BANDS = ((400, 9000, 30), (600, 1500, 14.5), (600, 9000, 30))


def table(landis, name):
    with open(Path(landis) / f"{name}.build.jsonl") as f:
        next(f)
        return [json.loads(v) for v in f]


def nations(countries, x, y):
    import shapely
    from pyproj import Transformer

    at, out = (
        shapely.points(
            *Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
        ),
        np.full(len(x), "", object),
    )
    for v in json.loads(Path(countries).read_text())["features"]:
        name = v["properties"]["CTRY23NM"]
        out[shapely.contains(shapely.from_geojson(json.dumps(v["geometry"])), at)] = (
            name
        )
    return out


def share(on, v, block, rng):
    """Share, %, and its 5 to 95 % range by drawing 20 km blocks again."""
    u, w = np.unique(block[on], return_inverse=True)
    yes, n = np.bincount(w, v[on].astype(float)), np.bincount(w).astype(float)
    k = rng.integers(0, len(u), (4000, len(u)))
    lo, hi = np.quantile(yes[k].sum(1) / n[k].sum(1), (0.05, 0.95))
    return f"{100 * yes.sum() / n.sum():.0f} ({100 * lo:.0f} to {100 * hi:.0f})"


def pits_by_rock(store, countries, landis):
    made = {}
    with open(Path(landis) / "SOILSERIES.all.jsonl") as h:
        next(h)
        for v in map(json.loads, h):
            made[v["SERIESNAME"]] = v["MODDEFN"] or ""
    f, units = (
        fetch(BRITAIN, "open", store).fields,
        load_manifest(store, "open")["fields"],
    )
    site = {r["NSI_ID"]: r for r in table(landis, "NSIsite")}
    pits = [r for r in table(landis, "NSIfeatures") if r["NSI_ID"] in site]
    x, y = (np.array([float(r[k]) for r in pits]) for k in ("EAST_NSI", "NORTH_NSI"))
    row, col = (1229 - y // 1000).astype(int), (x // 1000).astype(int)
    kept = peat_part.building(row, col)
    print(
        f"{len(pits)} pits of the librarian's LandIS building half; {kept.sum()} of them on building squares of the peat map, and only those are read"
    )
    pits = [r for r, k in zip(pits, kept, strict=True) if k]
    x, y, row, col = (v[kept] for v in (x, y, row, col))
    rock = np.array(units["rock_unit"]["enum"], object)[
        np.nan_to_num(f["rock_unit"][row, col]).astype(int)
    ]
    drift = np.array(units["drift_unit"]["enum"], object)[
        np.nan_to_num(f["drift_unit"][row, col]).astype(int)
    ]
    seen = np.isfinite(f["rock_unit"][row, col])
    spare, warm = (f["pr"] - f["pet"])[row, col].sum(1), f["tas"][row, col].max(1)
    nation, block = nations(countries, x, y), row // 20 * 1000 + col // 20
    sub = np.array([float(site[r["NSI_ID"]]["SUBGROUP"] or 0) for r in pits])
    tight, grey = (
        np.array([float(r[k] if r[k] is not None else 999) for r in pits])
        for k in ("DSPL", "DGLEY")
    )
    steep = np.array([float(site[r["NSI_ID"]]["SLOPE"] or 0) for r in pits])
    under = np.array(
        [made.get(site[r["NSI_ID"]]["SERIESNAME"], "") for r in pits], object
    )
    rubble, laid, soft = (
        np.array([any(w in v for w in k) for v in under])
        for k in (
            ("lithoskeletal", "bedrock"),
            ("drift",),
            ("passing to clay", "soft mudstone", "soft shale"),
        )
    )
    peat = (sub >= 10) & (sub < 11)
    for lo, hi, top in BANDS:
        print(f"\nwater to spare {lo} to {hi} mm, warmest month to {top}")
        for k in ROCKS:
            for c in ("England", "Wales"):
                rng = np.random.default_rng(1101)
                on = (
                    seen
                    & (rock == k)
                    & (nation == c)
                    & (spare >= lo)
                    & (spare < hi)
                    & (warm <= top)
                )
                if on.sum() < 5:
                    print(f"  {c}, {k}: {on.sum()} pits, too few")
                    continue
                own = on & ~peat
                print(
                    f"  {c}, {k}: {on.sum()} pits in {len(np.unique(block[on]))} blocks; slope {np.median(steep[on]):.0f} deg, to spare {np.median(spare[on]):.0f}; peat soil {share(on, peat, block, rng)}"
                )
                if own.sum() < 5:
                    continue
                print(
                    f"    the {own.sum()} not peat: slowly permeable layer seen {share(own, tight < 900, block, rng)}; grey within 40 cm {share(own, grey <= 40, block, rng)}"
                )
                print(
                    f"    by the series named: over broken rock {share(own, rubble, block, rng)}; in drift {share(own, laid, block, rng)}; over clay or soft mudstone {share(own, soft, block, rng)}; other {100 * (own & ~rubble & ~laid & ~soft).sum() / own.sum():.0f}"
                )
                gentle = own & (steep <= 6)
                if gentle.sum() >= 5:
                    print(
                        f"    of them at 6 deg or less, {gentle.sum()}: tight {share(gentle, tight < 900, block, rng)}; over broken rock {share(gentle, rubble, block, rng)}"
                    )
                names, n = np.unique(drift[on], return_counts=True)
                print(
                    "    drift mapped:",
                    ", ".join(
                        f"{a} {b}"
                        for a, b in sorted(
                            zip(names, n, strict=True), key=lambda v: -v[1]
                        )
                    ),
                )


def whole(landis, name):
    with open(Path(landis) / f"{name}.all.jsonl") as f:
        next(f)
        return [json.loads(v) for v in f]


def soil_peat(landis, row, col):
    """Share of deep peat soils in the soil map unit at each square's middle; building squares of the peat map only."""
    peat_part.only_building(row, col)
    import shapely

    x, y = col * 1000.0 + 500, (1229 - row) * 1000.0 + 500

    points, unit = shapely.points(x, y), np.zeros(len(x), int)
    tree = shapely.STRtree(points)
    with open(Path(landis) / "NationalSoilMap.all.jsonl") as h:
        next(h)
        for line in h:
            r = json.loads(line)
            rings = [
                np.array(v)[:, :2]
                for v in (r.get("g") or {}).get("rings") or []
                if len(v) >= 4
            ]
            if not rings:
                continue
            near = tree.query(
                shapely.box(
                    *np.min([v.min(0) for v in rings], 0),
                    *np.max([v.max(0) for v in rings], 0),
                )
            )
            odd = np.zeros(len(near), int)
            for v in rings if len(near) else ():
                odd += shapely.contains(
                    shapely.make_valid(shapely.Polygon(v)), points[near]
                )
            unit[near[odd % 2 == 1]] = r["a"]["MUSID"]
    bog = {
        r["SERIES"]
        for r in whole(landis, "SOILSERIES")
        if 10 <= float(r["SUBGROUP"] or 0) < 11
    }
    every, wet = {}, {}
    for r in whole(landis, "NATMAPassociations"):
        every[r["MUSID"]] = every.get(r["MUSID"], 0) + r["SERIES_PC"]
        wet[r["MUSID"]] = wet.get(r["MUSID"], 0) + r["SERIES_PC"] * (r["SERIES"] in bog)
    return np.array([wet[u] / every[u] if u in every else 0.0 for u in unit])


def mapped(store, countries, landis):
    f, units = (
        fetch(BRITAIN, "open", store).fields,
        load_manifest(store, "open")["fields"],
    )
    spare, warm = (f["pr"] - f["pet"]).sum(2), f["tas"].max(2)
    row, col = np.nonzero(
        np.isfinite(f["rock_unit"]) & (spare >= 600) & (spare < 1500) & (warm <= 14.5)
    )
    x, y = col * 1000.0 + 500, (1229 - row) * 1000.0 + 500
    nation = nations(countries, x, y)
    on = np.isin(nation, ("England", "Wales")) & peat_part.building(row, col)
    row, col, nation = (v[on] for v in (row, col, nation))
    deep = soil_peat(landis, row, col)
    rock = np.array(units["rock_unit"]["enum"], object)[
        f["rock_unit"][row, col].astype(int)
    ]
    till = np.isin(
        np.array(units["drift_unit"]["enum"], object)[
            np.nan_to_num(f["drift_unit"][row, col]).astype(int)
        ],
        ("till", "clayey_till"),
    )
    slope, block = f["slope"][row, col], row // 20 * 1000 + col // 20
    print(
        "water to spare 600 to 1,500 mm, warmest month to 14.5: deep peat, % of ground, by the soil map at each square's middle"
    )
    for c, k in (
        ("England", "millstone_grit"),
        ("England", "older_hard_rock"),
        ("Wales", "older_hard_rock"),
        ("Wales", "old_red_wales"),
        ("Wales", "millstone_grit"),
    ):
        q, rng = (nation == c) & (rock == k), np.random.default_rng(1102)
        told = [
            f"{a} to {b} deg {share(q & (slope >= a) & (slope < b), deep, block, rng)}, {(q & (slope >= a) & (slope < b)).sum()}"
            for a, b in ((0, 4), (4, 8), (8, 90))
        ]
        print(
            f"  {c}, {k}: {q.sum()} squares in {len(np.unique(block[q]))} blocks: {share(q, deep, block, rng)}; "
            + "; ".join(told)
            + f"; till mapped on {100 * till[q].mean():.0f}"
        )


if __name__ == "__main__":
    {"pits": pits_by_rock, "map": mapped}[sys.argv[1]](*sys.argv[2:])
