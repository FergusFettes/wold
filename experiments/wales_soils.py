"""Which soils lie where wold grows bog and the soil map has none, and is Welsh hill ground less acid than English? (wales_soils.yaml). Grows nothing; building squares alone, through peat_part.py; sums only.

soils  KEPT     the soil map's classes at 100 points a square, by survey, one scheme for both. Written out of git
under  (by hollows_grown.py's way) where leak/3's saved loam runs put deep peat, what lies there, beside like Scottish ground
know   could open data on rock, drift and shape tell Wales's peaty soils that drain below from those that do not?
acid   topsoil pH of the survey's building pits on hills not farmed, Wales beside England
lidar  the Welsh Government's tile index against Welsh building squares
Soil data (c) Cranfield University (LandIS), Open Licence, and James Hutton Institute, Open Government Licence; only for looking."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import peat_part
import rock_leak
from hollows import told1
from pennine import drawn, taught, told

CLASSES = (
    "peat",
    "peaty top, iron pan",
    "peaty top, podzol or thin soil on rock",
    "peaty gley",
    "mineral gley",
    "brown or podzol, drained",
    "other",
)
DRAINED = (1, 2)  # a peaty top over ground that drains
UNFARMED = (
    "rough grazing",
    "upland grass",
    "upland heath",
    "bog",
    "lowland heath",
    "scrub",
)


def landis_class(sub):
    s = round(float(sub or 0), 2)
    if 10 <= s < 11:
        return 0
    if s in (6.51, 6.52):
        return 1
    if 6.5 <= s < 6.6 or s == 3.11:
        return 2
    if 7.2 <= s < 7.3 or 8.5 <= s < 8.8:
        return 3
    if 7.1 <= s < 7.2 or 8 <= s < 8.5 or 6.4 <= s < 6.5:
        return 4
    return 5 if 5 <= s < 6.4 or 3 < s < 5 else 6


def hutton_class(big, small):
    big, small = str(big or "").lower(), str(small or "").lower()
    if big.endswith("peats"):
        return 0
    if small.startswith(
        "peaty"
    ):  # Scotland's map does not say which of its peaty gleyed podzols have a pan
        return 2 if "podzol" in small or "ranker" in small else 3
    if "humic gley" in small:
        return 3
    if "gley" in small or "alluvial" in small:
        return 4
    return 5 if re.search("brown|podzol|ranker|regosol|lithosol", small) else 6


def soils(kept, landis, hutton):
    import geopandas as gpd
    import shapely

    z = np.load(kept)
    row, col, south = z["row"], z["col"], np.repeat(z["nation"] != "Scotland", 100)
    peat_part.only_building(row, col)
    step = np.arange(1, 20, 2) * 50.0 + 25
    north, east = (v.ravel() for v in np.meshgrid(1000 - step, step, indexing="ij"))
    points = shapely.points(
        (col[:, None] * 1000.0 + east).ravel(),
        ((1229 - row)[:, None] * 1000.0 + north).ravel(),
    )
    tree, got = shapely.STRtree(points), np.zeros((len(points), len(CLASSES)), "f4")

    def put(shape, v, side):
        near = tree.query(shape, predicate="intersects")
        got[near[side[near]]] = v

    of = {
        r["SERIES"]: landis_class(r["SUBGROUP"])
        for r in rock_leak.whole(landis, "SOILSERIES")
    }
    unit = {}
    for r in rock_leak.whole(landis, "NATMAPassociations"):
        unit.setdefault(r["MUSID"], np.zeros(len(CLASSES)))[of.get(r["SERIES"], 6)] += (
            r["SERIES_PC"]
        )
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
            v = unit.get(r["a"]["MUSID"])
            put(
                shape,
                v / v.sum() if v is not None and v.sum() else np.eye(len(CLASSES))[6],
                south,
            )
    cols = [f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_", "MSSG13_")]
    s = gpd.read_file(
        f"/vsizip/{Path(hutton).resolve()}/Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp",
        columns=cols,
    )
    share = np.zeros((len(s), len(CLASSES)))
    for i in range(1, 9):
        pc = s[f"PCENT{i}"].astype(float).fillna(0).to_numpy()
        kind = np.array(
            [
                hutton_class(a, b)
                for a, b in zip(
                    s[f"MSG13_{i}"].fillna(""), s[f"MSSG13_{i}"].fillna(""), strict=True
                )
            ]
        )
        share[np.arange(len(s)), kind] += pc
    share /= np.maximum(share.sum(1), 1)[:, None]
    for shape, v in zip(s.geometry, share, strict=True):
        put(shape, v, ~south)
    square = got.reshape(len(row), 100, -1).mean(1)
    np.savez_compressed(kept.replace("land", "soils"), share=square.astype("f4"))
    old = np.load(kept.replace("land", "peat"))["peat"].mean(1)
    print(
        f"deep peat as read in round 13, largest difference {np.abs(square[:, 0] - old).max():.3f}; ground with no soil named {100 * (square.sum(1) < 0.5).mean():.1f} %"
    )


def under(ranged, prepared, rivals, out, store, countries, tenths, kept, land):
    sys.path.insert(0, ranged)
    import whole_sample as ws

    s, g, n = ws.setting(prepared, rivals, out, store, countries, tenths)[1:4]
    z = dict(np.load(land))
    where = {v: i for i, v in enumerate(zip(z["row"], z["col"], strict=True))}
    at = np.array([where.get(tuple(v), -1) for v in s.g.at])
    on = s.known & (at >= 0)
    peat_part.only_building(*s.g.at[on].T)
    share, block = (
        100 * np.load(land.replace("land", "soils"))["share"][at].astype(float),
        z["block"][at],
    )
    like = {k: z[k][at].astype(float) for k in ("spare", "summer", "warm", "slope")}
    cut = np.where(s.scots, 0.5, 0.4)[:, None]
    bare = np.maximum(100 - share[:, 0], 1)
    for draw in ("d0031", "d0083"):
        grown = (
            100
            * np.mean(
                [
                    (
                        np.load(Path(kept) / f"full-{draw}.loam-{i}.npz")["deep"][n]
                        >= cut
                    ).mean(1)
                    for i in range(3)
                ],
                0,
            )
            * s.free
        )
        over = np.maximum(
            grown - share[:, 0], 0
        )  # points of ground with bog in wold and none on the map, at the least
        on_ = over[:, None] * share[:, 1:] / bare[:, None]
        dry = share[:, list(DRAINED)].sum(1)
        ends = np.column_stack(
            [np.maximum(over - (bare - dry), 0), np.minimum(over, dry)]
        )
        for least in (400, 1000):
            print(
                f"{draw}, {least} mm or more to spare: points of ground with wold's bog and no peat on the map, by the soil there; share of them; like Scottish ground's share; share of all ground with no peat"
            )
            for name, nation in (
                ("Wales", s.wales),
                ("England", s.england),
                ("Scotland", s.scots),
            ):
                q, t, rng = (
                    on & nation & (like["spare"] >= least),
                    on & s.scots & (like["spare"] >= least),
                    np.random.default_rng(1401),
                )
                rows = [np.flatnonzero(q), *(drawn(block, q, rng) for _ in range(300))]
                scots = [np.flatnonzero(t), *(drawn(block, t, rng) for _ in range(300))]
                print(
                    f"  {name}: {q.sum()} squares; bog {grown[q].mean():.0f}, on the map {share[q, 0].mean():.0f}, over by {told([over[r].mean() for r in rows])}"
                )
                print(
                    "    on peaty tops that drain below, if bog shuns them inside squares or seeks them: {:.1f} and {:.1f} points".format(
                        *ends[q].mean(0)
                    )
                )
                for k, label in [
                    *enumerate(CLASSES[1:]),
                    (None, "peaty top that drains below, both kinds"),
                ]:
                    pick = [v - 1 for v in DRAINED] if k is None else [k]
                    v = on_[:, pick].sum(1)
                    line = f"    {label}: {told1([v[r].mean() for r in rows])} points; {told([100 * v[r].sum() / over[r].sum() for r in rows])} %"
                    if k is None or name == "Scotland":
                        part = 100 * share[:, [p + 1 for p in pick]].sum(1) / bare
                        if name != "Scotland":
                            w = [
                                np.average(
                                    taught(like, part, b, a, tuple(like)),
                                    weights=over[a] + 1e-9,
                                )
                                for a, b in zip(rows, scots, strict=True)
                            ]
                            line += f"; like Scottish ground {told(w)} %"
                    line += f"; of all bare ground {100 * share[q][:, [p + 1 for p in pick]].sum() / bare[q].sum():.0f} %"
                    print(line)


def know(kept, store, *_):
    """Of Wales's peaty-topped ground (peat left out), the share that drains below: how much of it do open maps foretell on blocks left out?"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    from wold.history.guard import BRITAIN
    from wold.store import fetch

    z, share = (
        dict(np.load(kept)),
        np.load(kept.replace("land", "soils"))["share"].astype(float),
    )
    f = fetch(BRITAIN, "open", store).fields
    r, c = z["row"], z["col"]
    top = share[:, 1:4].sum(1)
    q = (z["nation"] == "Wales") & (top >= 0.1)
    drains = share[q][:, list(DRAINED)].sum(1) / top[q]
    hollow = (z["fed"] | z["shut"]).mean(1)
    sets = {
        "water and warmth": [z["spare"], z["summer"], z["warm"]],
        "and slope": [z["slope"]],
        "and hollows": [hollow],
        "and height": [f["elevation"][r, c]],
        "and rock and drift by name": [
            np.nan_to_num(f[k][r, c])
            for k in ("rock_unit", "drift_unit", "bedrock_class")
        ],
    }
    print(
        f"{q.sum()} Welsh squares with a tenth or more of peaty-topped soil; of that soil {100 * np.average(drains, weights=top[q]):.0f} % drains below"
    )
    use = []
    for name, more in sets.items():
        use += more
        x = np.column_stack(use)[q].astype(float)
        guess = np.zeros(len(x))
        for a, b in GroupKFold(8).split(x, groups=z["block"][q]):
            guess[b] = (
                HistGradientBoostingRegressor(
                    max_iter=80,
                    learning_rate=0.08,
                    max_leaf_nodes=8,
                    min_samples_leaf=20,
                    random_state=0,
                )
                .fit(x[a], drains[a])
                .predict(x[b])
            )
        print(
            f"  {name}: {100 * (1 - ((guess - drains) ** 2).sum() / ((drains - drains.mean()) ** 2).sum()):.0f} % of its spread foretold"
        )


def acid(store, countries, landis, looking="no"):
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    f = fetch(BRITAIN, "open", store).fields
    site = {r["NSI_ID"]: r for r in rock_leak.table(landis, "NSIsite")}
    top = {
        r["NSI_ID"]: r["PH"] for r in rock_leak.table(landis, "NSItopsoil1") if r["PH"]
    }
    rows = [r for k, r in site.items() if k in top and r["LANDUSE"] in UNFARMED]
    x, y = (np.array([float(r[k]) for r in rows]) for k in ("EAST_NSI", "NORTH_NSI"))
    row, col = (1229 - y // 1000).astype(int), (x // 1000).astype(int)
    spare, warm = (f["pr"] - f["pet"])[row, col].sum(1), f["tas"][row, col].max(1)
    on = peat_part.building(row, col) & (spare >= 400)
    nation, block = rock_leak.nations(countries, x, y), row // 20 * 1000 + col // 20
    for c in ("Wales", "England"):
        print(
            f"  {c}: {(on & (nation == c)).sum()} pits with topsoil pH, {(on & (nation == c) & (spare >= 1000)).sum()} of them over 1,000 mm"
        )
    if looking != "look":
        return
    ph = np.array([float(top[r["NSI_ID"]]) for r in rows])
    deep = {}
    for r in rock_leak.whole(landis, "HORIZONfundamentals"):
        if (
            r["PH"]
            and r["LU_GROUP"] in ("OT", "PG")
            and r["UPPERDEPTH"] <= 60 < r["LOWERDEPTH"]
        ):
            deep.setdefault(r["SERIESNAME"], r["PH"])
    low = np.array([deep.get(r["SERIESNAME"], np.nan) or np.nan for r in rows], float)
    peat = np.array([10 <= float(r["SUBGROUP"] or 0) < 11 for r in rows])
    for name, v, keep in (
        ("topsoil, measured", ph, np.ones(len(ph), bool)),
        ("topsoil, measured, peat soils left out", ph, ~peat),
        ("at 60 cm, the survey's figure for the soil named", low, ~peat),
    ):
        for a in (400, 1000):
            q, rng = (
                on & keep & np.isfinite(v) & (spare >= a),
                np.random.default_rng(1402),
            )

            def gap(r, v=v):
                w = (nation[r] == "Wales").astype(float)
                m = np.column_stack([w, np.ones(len(r)), spare[r] / 1000, warm[r]])
                return [
                    v[r][w == 1].mean(),
                    v[r][w == 0].mean(),
                    np.linalg.lstsq(m, v[r], rcond=None)[0][0],
                ]

            got = np.array(
                [
                    gap(np.flatnonzero(q) if not i else drawn(block, q, rng))
                    for i in range(2001)
                ]
            ).T
            n = [int((q & (nation == c)).sum()) for c in ("Wales", "England")]
            print(
                f"  {name}, {a} mm or more: Wales {got[0][0]:.2f} ({n[0]}), England {got[1][0]:.2f} ({n[1]}); Wales less England at like water and July {got[2][0]:+.2f} ({np.nanquantile(got[2][1:], 0.05):+.2f} to {np.nanquantile(got[2][1:], 0.95):+.2f})"
            )


def lidar(store, countries, index):
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    f = fetch(BRITAIN, "open", store).fields
    have = {
        (int(m[1]), int(m[2]))
        for m in re.finditer(
            r"/dtm/[^,]*?_(\d{3})(\d{3})_\d{8}dtm\.tif", Path(index).read_text()
        )
    }
    row, col = np.nonzero(np.isfinite(f["rock_unit"]))
    on = peat_part.building(row, col)
    row, col = row[on], col[on]
    wales = (
        rock_leak.nations(countries, col * 1000.0 + 500, (1229 - row) * 1000.0 + 500)
        == "Wales"
    )
    row, col = row[wales], col[wales]
    spare = (f["pr"] - f["pet"])[row, col].sum(1)
    got = np.array([(c, 1229 - r) in have for r, c in zip(row, col, strict=True)])
    print(f"{len(have)} tiles with ground heights in the index")
    for name, q in (
        ("all", spare > -1e9),
        ("400 mm or more to spare", spare >= 400),
        ("1,000 mm or more", spare >= 1000),
    ):
        print(
            f"  {name}: {q.sum()} Welsh building squares, {(q & ~got).sum()} without a tile"
        )
    print(
        "  without, km east and north:",
        sorted(
            (int(c), int(1229 - r)) for r, c in zip(row[~got], col[~got], strict=True)
        )[:60],
    )


if __name__ == "__main__":
    step, *rest = sys.argv[1:]
    {"soils": soils, "under": under, "know": know, "acid": acid, "lidar": lidar}[step](
        *rest
    )
