"""Is Wales truly short of deep peat beside Scotland, does its ground look drier to the soil surveyors, and could tubes on bare slopes tell? (wales_alone.yaml). Nothing is grown.

By SCRIPT=wales_alone.py, as bases_mark.py, then WHAT LANDIS LAND (leak/2's land.npz, its peat.npz beside it):
number   Wales and England beside Scotland at like ground, by what is left out and what else is made alike
borings  the soil map beside borings and pits, nation by nation
soils    what the surveyors called the ground where there is no deep peat
pits     how soon the survey's own pits meet gleyed soil and a slow layer, Wales beside England at like water
tubes    what wold foretells for water on wet slopes without peat
Soil data (c) Cranfield University (LandIS), Open Licence, and James Hutton Institute, OGL v3; only for looking."""

import sys
from pathlib import Path

import hill_peat
import numpy as np
import peat_part

ROOT = Path(__file__).parents[1]
LIKE, DRAWS = ("spare", "summer", "warm", "slope"), 100
BOXES = {"Bowland": (345, 378, 440, 470), "Pennines": (370, 435, 345, 575), "Lake hills": (305, 370, 480, 545), "Cheviot": (370, 410, 600, 632), "Northumberland fells": (360, 420, 575, 610), "North York Moors": (440, 510, 475, 515), "Exmoor": (265, 305, 125, 152), "Dartmoor": (250, 282, 55, 98)}  # pennine.py
KINDS = ("deep peat", "peaty top, wet", "peaty or dark top, drier below", "other wet soil", "free or other")


def ground(land, store):
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    z = {k: v for k, v in np.load(land).items() if k not in ("fed", "shut", "lake")}
    r, c = z["row"], z["col"]
    peat_part.only_building(r, c)
    f = fetch(BRITAIN, "open", store).fields
    z["deep"] = 100 * np.load(str(land).replace("land", "peat"))["peat"].astype(float).mean(1)
    north = 1229 - r
    z["place"] = np.full(len(r), "", "U22")
    for k, (w, e, s, n) in reversed(BOXES.items()):
        z["place"][(c >= w) & (c < e) & (north >= s) & (north < n) & (z["nation"] == "England")] = k
    tas = f["tas"][r, c]
    z |= {"height": f["elevation"][r, c], "year's warmth": tas.mean(1), "coldest month": tas.min(1), "rain itself": f["pr"][r, c].sum(1), "day and night": f["dtr"][r, c].mean(1), "sun": f["rsds"][r, c].mean(1),
          "never ploughed": np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)}  # fmt: skip
    return z


def taught(z, v, teach, ask, by):
    from sklearn.ensemble import HistGradientBoostingRegressor

    x = np.column_stack([z[k] for k in by])
    return HistGradientBoostingRegressor(max_iter=80, learning_rate=0.08, max_leaf_nodes=8, min_samples_leaf=30, random_state=0).fit(x[teach], v[teach]).predict(x[ask])


def drawn(block, q, rng):
    u, w = np.unique(block[q], return_inverse=True)
    return np.repeat(q, np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[w])


def share(z, v, ask, teach, by=LIKE):
    """What the squares asked have, over what the squares taught would have in their place."""
    rng, got = np.random.default_rng(1601), []
    for i in range(DRAWS + 1):
        q, t = (np.flatnonzero(k) if not i else drawn(z["block"], np.flatnonzero(k), rng) for k in (ask, teach))
        got.append((v[q].mean(), max(taught(z, v, t, q, by).mean(), 0.05)))
    a, b = np.array(got).T
    c = a / b
    return f"{a[0]:.0f} % for {b[0]:.0f}, {c[0]:.2f} times ({np.quantile(c[1:], 0.05):.2f} to {np.quantile(c[1:], 0.95):.2f})"


def number(z):
    n, v = z["nation"], z["deep"]
    scots, wales, england = (n == k for k in ("Scotland", "Wales", "England"))
    print("Wales for Scotland:", share(z, v, wales, scots))
    print("Wales for England:", share(z, v, wales, england))
    print("Wales for England without the Pennines:", share(z, v, wales, england & (z["place"] != "Pennines")))
    print("England for Scotland:", share(z, v, england, scots))
    for k in BOXES:
        print(f"  without {k} ({(z['place'] == k).sum()} squares):", share(z, v, england & (z["place"] != k), scots))
    edge = np.isin(z["place"], ("Pennines", "Bowland", "Cheviot", "Northumberland fells"))
    print("  the Pennines alone:", share(z, v, z["place"] == "Pennines", scots))
    print(f"  without Pennines, Bowland, Cheviot and Northumberland ({(england & ~edge).sum()} squares):", share(z, v, england & ~edge, scots))
    wet = z["spare"] >= 1000
    for name, on in (("Wales", wales), ("England", england), ("England without the Pennines", england & (z["place"] != "Pennines"))):
        print(f"  over 1,000 mm, {name} for Scotland:", share(z, v, on & wet, scots & wet))
    wild = z["never ploughed"] >= 0.95
    print(f"  squares at least 95 % never ploughed: {[int((wild & k).sum()) for k in (wales, england, scots)]}; Wales for Scotland", share(z, v, wales & wild, scots & wild), "; England", share(z, v, england & wild, scots & wild))
    print("Wales for Scotland, one thing more made alike:")
    for k in ("height", "year's warmth", "coldest month", "rain itself", "day and night", "sun", "never ploughed"):
        print(f"  {k}:", share(z, v, wales, scots, (*LIKE, k)))


def borings(z, landis):
    """Deep peat in holes on hill squares beside the soil map at the same spots. Counts alone."""
    from hill_peat import rows, soil_map

    have = {(a, b) for a, b in zip(z["row"], z["col"], strict=True)}
    nation = {(a, b): n for a, b, n in zip(z["row"], z["col"], z["nation"], strict=True)}
    region = {(a, b): n for a, b, n in zip(z["row"], z["col"], z["place"], strict=True)}
    spare = {(a, b): n for a, b, n in zip(z["row"], z["col"], z["spare"], strict=True)}
    for name, key in (("AUGER", "AUGERID"), ("NSI", "NSI_ID")):
        peat = {}
        for r in rows(landis, f"{name}profile", "build"):
            if "peat" in (r["TEXTURE"] or "").lower():
                top, foot = ("UPPER_DEPTH", "LOWER_DEPTH") if name == "AUGER" else ("UPPERDEPTH", "LOWERDEPTH")
                peat[r[key]] = peat.get(r[key], 0) + r[foot] - r[top]
        s = [r for r in rows(landis, f"{name}site", "build") if r["EASTING"] and r["NORTHING"]]
        x, y = (np.array([float(r[k]) for r in s]) for k in ("EASTING", "NORTHING"))
        at = list(zip(*hill_peat.squares(x, y), strict=True))
        on = np.array([a in have for a in at])
        x, y, at, s = x[on], y[on], [a for a, k in zip(at, on, strict=True) if k], [r for r, k in zip(s, on, strict=True) if k]
        deep = np.array([peat.get(r[key], 0) >= 40 for r in s])
        m, who, where, wet = soil_map(landis, x, y, 150), np.array([nation[a] for a in at]), np.array([region[a] for a in at]), np.array([spare[a] >= 1000 for a in at])
        block, rng = (x // 20000).astype(int) * 1000 + (y // 20000).astype(int), np.random.default_rng(1602)
        for text, q in {"Wales": who == "Wales", "England": who == "England", "England without the Pennines": (who == "England") & (where != "Pennines"), "Wales over 1,000 mm": (who == "Wales") & wet, "England over 1,000 mm": (who == "England") & wet}.items():
            q = np.flatnonzero(q)
            got = [deep[j].sum() / max(m[j].sum(), 0.1) for j in (drawn(block, q, rng) for _ in range(1000))]
            print(f"  {name}, {text}: {len(q)} holes, {deep[q].sum()} deep, soil map foretells {m[q].sum():.1f}; times {deep[q].sum() / m[q].sum():.2f} ({np.quantile(got, 0.05):.2f} to {np.quantile(got, 0.95):.2f})")


def kinds(z, landis):
    import geopandas as gpd
    import shapely
    from rasterio.features import rasterize
    from wet_clay import mapped, table

    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.sources import Raw

    def south(sub):
        k = float(sub or 0)
        return 0 if 10 <= k < 11 else 1 if 7.2 <= k < 7.3 or 8.5 <= k < 8.8 else 2 if 6.5 <= k < 6.6 or 3.1 <= k < 3.12 else 3 if 7 <= k < 9 else 4

    def north(group, sub):
        return 0 if group.endswith("peats") else 1 if sub in ("Peaty gleys", "Peaty alluvial soils") else 2 if sub.startswith("Peaty") else 3 if "ley" in group or "gley" in sub.lower() and "odzol" not in group else 4

    out, r, c, scots = np.zeros((len(z["row"]), 5)), z["row"], z["col"], z["nation"] == "Scotland"
    sub, part = {v["SERIES"]: v["SUBGROUP"] for v in table(landis, "SOILSERIES")}, {}
    for v in table(landis, "NATMAPassociations"):
        part.setdefault(v["MUSID"], np.zeros(5))[south(sub.get(v["SERIES"]))] += v["SERIES_PC"]
    q = np.flatnonzero(~scots)
    x, y = c[q] * 1000.0 + 500, (1229 - r[q]) * 1000.0 + 500
    for i, u in zip(q, mapped(landis, shapely.box(x - 500, y - 500, x + 500, y + 500)), strict=True):
        for k, a in u.items():
            if k in part:
                out[i] += a * part[k] / part[k].sum()
    p, of = Raw.default(download=False).find("hutton/soils250k_v1_4.zip"), Grid("EPSG:27700", 200, *BRITAIN)
    g = gpd.read_file(f"/vsizip/{p.resolve()}/Hutton_Soils_250K_v1.4/qmsoils_UCSS_v1_3.shp", columns=[f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_", "MSSG13_")])
    for j in range(5):
        v = sum(g[f"PCENT{i}"].astype(float).fillna(0) * np.array([bool(a) and north(a, b) == j for a, b in zip(g[f"MSG13_{i}"].fillna(""), g[f"MSSG13_{i}"].fillna(""), strict=True)]) for i in range(1, 9)) / 100
        fine = rasterize(zip(g.geometry, v, strict=True), of.shape, fill=0, transform=of.transform, dtype="float32").reshape(1230, 5, 660, 5).mean((1, 3))
        out[scots, j] = fine[r[scots], c[scots]]
    return 100 * out / np.maximum(out.sum(1), 1e-9)[:, None]


def soils(z, landis):
    k, n = kinds(z, landis), z["nation"]
    for lo in (400, 1000):
        print(f"{lo} mm or more to spare, % of ground with soil, and beside Scotland at like water, summer, July and slope")
        on = z["spare"] >= lo
        for who in ("Wales", "England"):
            for j, name in enumerate(KINDS):
                print(f"  {who}, {name}:", share(z, k[:, j], on & (n == who), on & (n == "Scotland")))
            print(f"  {who}, peat or any peaty top:", share(z, k[:, :3].sum(1), on & (n == who), on & (n == "Scotland")))
            print(f"  {who}, any wet soil or peat:", share(z, k[:, [0, 1, 3]].sum(1), on & (n == who), on & (n == "Scotland")))



def pits(z, landis):
    from hill_peat import rows

    at = {(a, b): i for i, (a, b) in enumerate(zip(z["row"], z["col"], strict=True))}
    peat, signs = {}, {r["NSI_ID"]: r for r in rows(landis, "NSIfeatures", "build")}
    for r in rows(landis, "NSIprofile", "build"):
        if "peat" in (r["TEXTURE"] or "").lower():
            peat[r["NSI_ID"]] = peat.get(r["NSI_ID"], 0) + r["LOWERDEPTH"] - r["UPPERDEPTH"]
    got = []
    for r in rows(landis, "NSIsite", "build"):
        i, f = at.get(tuple(int(v) for v in hill_peat.squares(r["EASTING"], r["NORTHING"]))), signs.get(r["NSI_ID"])
        if i is not None and f and z["nation"][i] in ("Wales", "England"):
            cm = peat.get(r["NSI_ID"], 0)
            got.append((z["nation"][i] == "Wales", z["spare"][i], z["block"][i], cm >= 40, cm >= 10, f["DGLEY"] <= 40, f["DSPL"] <= 80, f["DGLEY"] <= 40 or cm >= 40, f["DGLEY"] > 80 and cm < 10))
    v = np.array(got, float)
    band, rng = np.digitize(v[:, 1], (700, 1000, 1500)), np.random.default_rng(1603)
    for lo in (400, 1000):
        print(f"{lo} mm or more: {int((v[:, 0][v[:, 1] >= lo]).sum())} pits in Wales, {int((1 - v[:, 0][v[:, 1] >= lo]).sum())} in England, England's weighted to Wales's water")

        def pair(q, j):
            w, e = q[v[q, 0] == 1], q[v[q, 0] == 0]
            n = np.bincount(band[w], minlength=4)
            m = np.array([v[e[band[e] == b], j].mean() if (band[e] == b).any() else np.nan for b in range(4)])
            return v[w, j].mean(), np.nansum(n * m) / n[np.isfinite(m)].sum()

        q = np.flatnonzero(v[:, 1] >= lo)
        for j, name in enumerate(("peat of 40 cm", "peat of 10 cm", "gleyed within 40 cm", "a slow layer within 80 cm", "wet: gleyed within 40 cm, or deep peat", "dry: no gley within 80 cm, no peat"), 3):
            a, b = pair(q, j)
            c = [np.divide(*pair(drawn(v[:, 2], q, rng), j)) for _ in range(1000)]
            print(f"  {name}: Wales {100 * a:.0f} %, England {100 * b:.0f}; {a / b:.2f} times ({np.nanquantile(c, 0.05):.2f} to {np.nanquantile(c, 0.95):.2f})")

def tubes(paths):
    sys.path.insert(0, paths[0])
    import whole_sample as ws

    ranged, prepared, rivals, out, store, countries, tenths = paths[:7]
    _, s, g, n = ws.setting(prepared, rivals, out, store, countries, tenths)[:4]
    spare, july = (g["pr"] - g["sun"])[n].sum(1), g["tas"][n].max(1)
    steep = np.degrees(np.arctan(g["slope"][n]))
    soil = s.known & peat_part.building(*s.g.at.T)
    bare = soil & (np.where(s.scots, s.deep, s.percent) < 0.05)
    on = (bare & (spare >= 1000) & (spare < 2000) & (july <= 14.5))[:, None] & g["there"][n] & (steep >= 4) & (steep < 12)
    who = {"Wales": s.wales, "Scotland": s.scots}
    print("slopes of 4 to 12 degrees, 1,000 to 2,000 mm to spare, July to 14.5, on squares with under 5 % of mapped peat; water in the growing season, cm down, by fifths: middle (half lie between)")
    say = lambda v: f"{100 * np.median(v):.0f} ({100 * np.quantile(v, 0.25):.0f} to {100 * np.quantile(v, 0.75):.0f})" if len(v) >= 10 else "too few"  # noqa: E731
    runs = {f"{d}, loam": [ROOT / f"out/leak-rivals/clay/full-{d}.loam-{k}.npz" for k in range(3)] for d in ("d0031", "d0083")} | {f"one leak of {k} mm a day": [Path(ranged).parent / f"out/reading-R2-{k}.npz"] for k in (0.4, 1.2, 2.4, 4.8, 9.6)}
    for name, files in runs.items():
        z = [np.load(f) for f in files]
        deep, water = (np.mean([v[k][n] for v in z], 0) for k in ("deep", "season"))
        for nation, w in who.items():
            q = on & w[:, None]
            no = deep < 0.1
            sq = np.array([water[i][q[i]].mean() for i in np.flatnonzero(q.any(1))])
            print(f"  {name}, {nation}: {q.any(1).sum()} squares, {q.sum()} fifths; bog on {100 * (~no)[q].mean():.0f} %; water where wold has bog {say(water[q & ~no])}, where it has none {say(water[q & no])}; spread between squares {100 * sq.std():.0f} cm")

    print("the same slopes, whatever July: share of all months with no water over wold's layer (some 0.35 m down), %, mean and half between")
    any_july = (bare & (spare >= 1000) & (spare < 2000))[:, None] & g["there"][n] & (steep >= 4) & (steep < 12)
    for k in (0.4, 0.7, 1.2, 2.4, 4.8, 9.6):
        z = np.load(Path(ranged).parent / f"out/reading-R2-{k}.npz")
        deep, empty = z["deep"][n], 100 * z["empty"][n]
        line = []
        for nation, w in who.items():
            q = any_july & w[:, None]
            sq = np.array([empty[i][q[i]].mean() for i in np.flatnonzero(q.any(1))])
            line += [f"{nation} {text} {empty[r].mean():.0f} ({np.quantile(empty[r], 0.25):.0f} to {np.quantile(empty[r], 0.75):.0f}), {r.sum()} fifths" for text, r in (("all", q), ("where wold has no bog", q & (deep < 0.1))) if r.sum() >= 10] + [f"spread between squares {sq.std():.0f}"]
        print(f"  one leak of {k}: " + "; ".join(line))


def main(*a):
    paths, what, landis, land = a[:10], a[10], a[11], a[12]
    if what == "tubes":
        return tubes(paths)
    z = ground(land, paths[4])
    return {"number": lambda: number(z), "borings": lambda: borings(z, landis), "soils": lambda: soils(z, landis), "pits": lambda: pits(z, landis)}[what]()


if __name__ == "__main__":
    main(*sys.argv[1:])
