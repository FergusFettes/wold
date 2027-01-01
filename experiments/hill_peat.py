"""What share of England's and Wales's wet hills has 0.4 m of peat: two maps beside pits dug by rule (hill_peat.yaml). Scores nothing wold grows.

By SCRIPT=hill_peat.py, as bases_mark.py, then WHAT LANDIS [PITS]:
look     the England map and the soil map at each pit, kept out of git
count    pits beside both maps, by water to spare
need     made-up pits: how many tell one map from the other, and how many crossings the shut half has, by its dealing rule alone
test     the one look: PITS is the folder of NSIsite and NSIprofile; building files unless LEAVE=given is set
marks    the natural marks of England and Wales on one yardstick
Peat is read on building squares only (peat_part.py). Soil data (c) Cranfield University (LandIS), Open Licence. England Peat Map (c) Natural England, OGL v3."""

import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import peat_part
from wet_clay import group, mapped, setting, table

KEPT = Path(__file__).parents[1] / "out/leak-rivals/hill_peat"
URL = "https://tiledimageservices.arcgis.com/JJzESW51TqeY9uat/arcgis/rest/services/peaty_soil_depth_v1/ImageServer/tile/8/{}/{}"
LEFT, TOP, CELL, TILE, NEAR = 75_000, 665_000, 10, 256, 15  # the service's grid as peat_deep.py has it; NEAR: cells each way of a pit
DEEP_M, WET_MM, BLOCK_M, UNEVEN = 0.4, 400, 20_000, 0.5  # UNEVEN: deviation of a block's own log odds, in made-up pits
TIMES = {"England": (1.03, 1.17, 1.57), "Wales": (1.00, 1.08, 1.26)}  # natural_marks.yaml


def rows(folder, name, half):
    with open(Path(folder) / f"{name}.{half}.jsonl") as f:
        next(f)
        return [(lambda r: r.get("a", r))(json.loads(v)) for v in f]


def nations(countries, x, y):
    import shapely
    from pyproj import Transformer

    at = shapely.points(*Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y))
    out = np.full(len(x), "", object)
    for v in json.loads(Path(countries).read_text())["features"]:
        out[shapely.contains(shapely.from_geojson(json.dumps(v["geometry"])), at)] = v["properties"]["CTRY23NM"]
    return out


def squares(x, y):
    return (1229 - np.asarray(y) // 1000).astype(int), (np.asarray(x) // 1000).astype(int)


def spare(store, r, c):
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    f = fetch(BRITAIN, "open", store).fields
    return (f["pr"] - f["pet"])[r, c].sum(1)


def pits(folder, half, store, countries):
    """Pits where both the crossing and the spot dug lie on building squares: place, nation, water to spare, cm of peat by name and with humose layers."""
    peat, wide = {}, {}
    for r in rows(folder, "NSIprofile", half):
        t, d = (r["TEXTURE"] or "").lower(), r["LOWERDEPTH"] - r["UPPERDEPTH"]
        if "peat" in t:
            peat[r["NSI_ID"]] = peat.get(r["NSI_ID"], 0) + d
        if "peat" in t or "humose" in t:
            wide[r["NSI_ID"]] = wide.get(r["NSI_ID"], 0) + d
    s = rows(folder, "NSIsite", half)
    x0, y0, x, y = (np.array([float(r[k]) for r in s]) for k in ("EAST_NSI", "NORTH_NSI", "EASTING", "NORTHING"))
    on = peat_part.building(*squares(x0, y0)) & peat_part.building(*squares(x, y))
    out = {"x": x, "y": y, "moved": np.hypot(x - x0, y - y0), "peat": np.array([peat.get(r["NSI_ID"], 0) for r in s]), "wide": np.array([wide.get(r["NSI_ID"], 0) for r in s]), "nation": nations(countries, x, y).astype("U10")}
    out = {k: v[on] for k, v in out.items()}
    out["spare"] = spare(store, *squares(out["x"], out["y"]))
    return out


def england_map(x, y):
    """Share of cells mapped deeper than 0.4 m within 150 m of each place, and in its square kilometre, and the share called peaty near it. Nothing outside the place's own building square is kept."""
    import lerc

    r, c = squares(x, y)
    peat_part.only_building(r, c)
    i0, j0 = ((c * 1000 - LEFT) // CELL).astype(int), ((TOP - (1230 - r) * 1000) // CELL).astype(int)
    pi, pj = ((np.asarray(x) - LEFT) // CELL).astype(int), ((TOP - np.asarray(y)) // CELL).astype(int)
    tiles = sorted({(b // TILE, a // TILE) for i, j in zip(i0, j0, strict=True) for a in (i, i + 99) for b in (j, j + 99)})

    def one(t):
        try:
            with urllib.request.urlopen(URL.format(*t), timeout=60) as got:
                code, v, on = lerc.decode(got.read())[:3]
        except urllib.error.HTTPError as e:
            if e.code == 404:  # no tile: no peaty soil mapped there
                return np.full((TILE, TILE), np.nan, "f4")
            raise
        assert code == 0 and v.shape == (TILE, TILE)
        return np.where(np.ones_like(v, bool) if on is None else on.astype(bool), v, np.nan).astype("f4")

    with ThreadPoolExecutor(4) as pool:
        got = dict(zip(tiles, pool.map(one, tiles), strict=True))
    out = []
    for i, j, a, b in zip(i0, j0, pi, pj, strict=True):
        ii, jj = np.meshgrid(np.arange(i, i + 100), np.arange(j, j + 100))
        v = np.empty((100, 100))
        for t in {(p, q) for p, q in zip((jj // TILE).ravel(), (ii // TILE).ravel(), strict=True)}:
            on = (jj // TILE == t[0]) & (ii // TILE == t[1])
            v[on] = got[t][jj[on] % TILE, ii[on] % TILE] / 100
        deep, close = np.nan_to_num(v) > DEEP_M + 1e-4, (abs(ii - a) <= NEAR) & (abs(jj - b) <= NEAR)
        out.append((deep[close].mean(), deep.mean(), (np.nan_to_num(v)[close] > 0).mean()))
    return np.array(out)


def soil_map(landis, x, y, half):
    """Share of deep peat soils within `half` m of each place, by the national shares of each map unit's series."""
    import shapely

    sub = {r["SERIES"]: group(r["SUBGROUP"]) for r in table(landis, "SOILSERIES")}
    part = {}
    for r in table(landis, "NATMAPassociations"):
        a, b = part.get(r["MUSID"], (0, 0))
        part[r["MUSID"]] = a + r["SERIES_PC"] * (sub.get(r["SERIES"]) == 0), b + r["SERIES_PC"]
    units = mapped(landis, shapely.box(x - half, y - half, x + half, y + half))
    return np.array([sum(v * part[u][0] / max(part[u][1], 1) for u, v in q.items() if u in part) / max(sum(q.values()), 1e-9) for q in units])


def maps(p, landis):
    wet = (p["spare"] >= WET_MM) & (p["nation"] == "England")
    near, whole, peaty = (np.full(len(p["x"]), np.nan) for _ in range(3))
    near[wet], whole[wet], peaty[wet] = england_map(p["x"][wet], p["y"][wet]).T
    return p | {"map_near": near, "map_square": whole, "peaty_near": peaty, "soil": soil_map(landis, p["x"], p["y"], 150)}


def blocks(p):
    return np.unique((p["x"] // BLOCK_M) * 1000 + p["y"] // BLOCK_M, return_inverse=True)[1]


def redrawn(q, b, of, rng, many=2000):
    u, w = np.unique(b[q], return_inverse=True)
    got = [of(np.repeat(q, np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[w])) for _ in range(many)]
    return np.nanquantile(got, (0.05, 0.95))


def count(p):
    rng, b = np.random.default_rng(1401), blocks(p)
    print(f"{len(b)} pits on building squares; {(p['moved'] > 0).sum()} dug off the crossing, by {np.median(p['moved'][p['moved'] > 0]):.0f} m in the middle")
    for nation in ("England", "Wales"):
        for lo, hi in ((-9999, 400), (400, 1000), (1000, 1500), (1500, 9999), (400, 9999)):
            q = np.flatnonzero((p["nation"] == nation) & (p["spare"] >= lo) & (p["spare"] < hi))
            text = []
            for name, v in {"peat 40 cm": p["peat"] >= 40, "peat 30 cm": p["peat"] >= 30, "peat or humose 40 cm": p["wide"] >= 40, "soil map": p["soil"], "England map near": p["map_near"], "England map, square": p["map_square"]}.items():
                if len(q) and np.isfinite(np.asarray(v, float)[q]).all():
                    a, c = redrawn(q, b, lambda i, v=v: v[i].mean(), rng)
                    text.append(f"{name} {100 * v[q].mean():.0f} ({100 * a:.0f} to {100 * c:.0f})")
            print(f"  {nation}, {lo} to {hi} mm, {len(q)} pits, {(p['peat'][q] >= 40).sum()} of 40 cm: " + "; ".join(text))
    wet = np.flatnonzero((p["nation"] == "England") & (p["spare"] >= WET_MM))
    still = wet[p["moved"][wet] == 0]
    print(f"  England, 400 mm up, {len(still)} pits dug on the crossing: peat 40 cm {100 * (p['peat'][still] >= 40).mean():.0f}, soil map {100 * p['soil'][still].mean():.0f}, England map near {100 * p['map_near'][still].mean():.0f}")
    m = p["map_near"][wet]
    for lo, hi in ((0, 0.1), (0.1, 0.5), (0.5, 1.01)):
        q = wet[(m >= lo) & (m < hi)]
        if len(q) >= 5:
            print(f"  where the England map has {lo} to {min(hi, 1)} near: {len(q)} pits, mapped {100 * p['map_near'][q].mean():.0f}, peat 40 cm {100 * (p['peat'][q] >= 40).mean():.0f}, 30 cm {100 * (p['peat'][q] >= 30).mean():.0f}, soil map {100 * p['soil'][q].mean():.0f}")


def made(share, b, rng, many):
    """Counts of deep pits if a map's shares are right, each block with its own luck, the whole kept at the map's sum."""
    s = np.clip(share, 1e-3, 1 - 1e-3)
    own = rng.normal(0, UNEVEN, (many, b.max() + 1))[:, b]
    odds = s / (1 - s) * np.exp(own)
    p = odds / (1 + odds)
    return (rng.random(p.shape) < p * s.mean() / p.mean()).sum(1)


def verdict(k, e, s, b, rng, many=20_000):
    """Each map's chance of no more and of no fewer deep pits than found, and what they say: a map is too high or too low under 1 in 20."""
    odds, says = [], []
    for name, v in (("England map", e), ("soil map", s)):
        n = made(v, b, rng, many)
        few, lots = (n <= k).mean(), (n >= k).mean()
        odds += [few, lots]
        says.append(f"{name} {'too high' if few < 0.05 else 'too low' if lots < 0.05 else 'stands'}")
    return odds, says


def need(p, store, countries):
    rng = np.random.default_rng(1402)
    w = np.flatnonzero((p["nation"] == "England") & (p["spare"] >= WET_MM))
    g = np.arange(132) * 5000 + 1000.0
    x, y = (v.ravel() for v in np.meshgrid(g, g))
    part = np.array([int(hashlib.sha256(f"landis-20261223:{int(a // 20000)}:{int(c // 20000)}".encode()).hexdigest()[:8], 16) / 2**32 for a, c in zip(x, y, strict=True)])
    r, c = squares(x, y)
    on = peat_part.building(r, c) & (nations(countries, x, y) == "England")
    water = np.full(len(x), np.nan)
    water[on] = spare(store, r[on], c[on])
    sizes = {k: [int((on & h & (water >= a) & (water < z)).sum()) for a, z in ((400, 9999), (1000, 1500))] for k, h in {"building": part < 0.45, "shut test": (part >= 0.45) & (part < 0.9)}.items()}
    print(f"crossings by rule on England's building squares of the peat map, 400 mm up, and 1,000 to 1,500 mm: {sizes}")
    near = {"all with 400 mm or more": w, "1,000 to 1,500 mm": w[(p["spare"][w] >= 1000) & (p["spare"][w] < 1500)]}
    for name, q in near.items():
        for n in (20, 40, 60, 80, 170):
            told = {}
            for truth, share in {"England map right": p["map_near"], "soil map right": p["soil"], "half the England map": p["map_near"] / 2}.items():
                got = []
                for _ in range(400):
                    i = rng.choice(q, n)
                    b = np.unique(rng.integers(0, max(n // 3, 1), n), return_inverse=True)[1]
                    got.append([v.split("map ")[1] for v in verdict(made(share[i], b, rng, 1)[0], p["map_near"][i], p["soil"][i], b, rng, 400)[1]])
                got = np.array(got)
                told[truth] = f"England map called too high {100 * (got[:, 0] == 'too high').mean():.0f} %, soil map too high {100 * (got[:, 1] == 'too high').mean():.0f}, too low {100 * (got[:, 1] == 'too low').mean():.0f}"
            print(f"  {name}, {n} pits: " + "; ".join(f"{k}: {v}" for k, v in told.items()))


def test(p):
    rng, b0 = np.random.default_rng(1403), blocks(p)
    for name, (lo, hi) in {"THE TEST, 400 mm up": (400, 9999), "told, 1,000 to 1,500 mm": (1000, 1500)}.items():
        q = np.flatnonzero((p["nation"] == "England") & (p["spare"] >= lo) & (p["spare"] < hi))
        b = np.unique(b0[q], return_inverse=True)[1]
        for cut, v in {"peat 40 cm": p["peat"] >= 40, "peat 30 cm": p["peat"] >= 30, "peat or humose 40 cm": p["wide"] >= 40}.items():
            k, e, s = int(v[q].sum()), p["map_near"][q], p["soil"][q]
            odds, says = verdict(k, e, s, b, rng)
            a, c = redrawn(q, b0, lambda i, v=v: v[i].sum() / p["map_near"][i].sum(), rng)
            print(f"{name}, {cut}{'' if cut == 'peat 40 cm' and lo == 400 and hi > 2000 else ' (told)'}: {len(q)} pits, {k} deep; England map foretells {e.sum():.1f}, soil map {s.sum():.1f}; chance of so few, so many, by the England map {odds[0]:.4f}, {odds[1]:.3f}, by the soil map {odds[2]:.3f}, {odds[3]:.3f}; pits over England map {k / e.sum():.2f} ({a:.2f} to {c:.2f}): {', '.join(says)}")


def marks(p, landis, s, g, n):
    rng, b = np.random.default_rng(1404), blocks(p)
    wet, ew = p["spare"] >= WET_MM, np.isin(p["nation"], ("England", "Wales"))
    deep = p["peat"] >= 40
    q = np.flatnonzero(s.known & (s.england | s.wales))
    r, c = s.g.at[q].T
    peat_part.only_building(r, c)
    share = soil_map(landis, c * 1000.0 + 500, (1229 - r) * 1000.0 + 500, 500)
    hill, block = (g["pr"] - g["warmth"])[n[q]].sum(1) >= WET_MM, np.unique((r // 50) * 1000 + c // 50, return_inverse=True)[1]

    def factor(i, hills):
        i = i[wet[i] == hills]
        return deep[i].sum() / max(p["soil"][i].sum(), 1e-9)

    def draw(v, of):  # whole blocks again
        u, w = np.unique(of, return_inverse=True)
        return np.repeat(v, np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[w])

    i = np.flatnonzero(ew)
    f = {h: factor(i, h) for h in (True, False)}
    again = [{h: factor(j, h) for h in f} for j in (draw(i, b[i]) for _ in range(2000))]
    print("deep pits over the soil map's share, both nations: " + "; ".join(f"{'hills' if h else 'the rest'} {(deep[i] & (wet[i] == h)).sum()} for {p['soil'][i][wet[i] == h].sum():.1f}, {f[h]:.2f} ({np.quantile([a[h] for a in again], 0.05):.2f} to {np.quantile([a[h] for a in again], 0.95):.2f})" for h in f))
    for nation, on in (("England", s.england[q]), ("Wales", s.wales[q])):
        j = np.flatnonzero(on)

        def of(j, a):
            return 100 * (share[j] * np.where(hill[j], a[True], a[False])).mean()

        plain, mid = 100 * share[j].mean(), of(j, f)
        lo, hi = np.quantile([of(draw(j, block[j]), a) for a in again], (0.05, 0.95))
        t = TIMES[nation]
        print(f"  {nation}, {len(j)} scored squares: its own map {100 * s.deep[q][j].mean():.2f}, soil map {plain:.2f}, by pits {mid:.2f} ({lo:.2f} to {hi:.2f}); hills are {100 * (share[j] * hill[j]).mean():.2f} of the soil map's; natural {lo * t[0]:.1f} / {mid * t[1]:.1f} / {hi * t[2]:.1f}")


def main(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last, what, landis, folder=None):
    KEPT.mkdir(parents=True, exist_ok=True)
    own = KEPT / "build.npz"
    if what == "look":
        return np.savez_compressed(own, **maps(pits(landis, "build", store, countries), landis))
    if what == "test" and folder:
        if os.environ.get("LEAVE") != "given":
            raise PermissionError("the shut pits open once, by leave of the coordinator and the librarian")
        return test(maps(pits(folder, "test", store, countries), landis))
    with np.load(own) as z:
        p = {k: z[k] for k in z.files}
    if what == "marks":
        return marks(p, landis, *setting(ranged, prepared, rivals, out, store, countries, tenths))
    return {"count": lambda: count(p), "need": lambda: need(p, store, countries), "test": lambda: test(p)}[what]()


if __name__ == "__main__":
    main(*sys.argv[1:])
