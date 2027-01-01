"""Wet clay hills: what parts England's from Wales's (wet_clay.yaml). Grows nothing. Building squares only; the maps give sums alone.

By SCRIPT=wet_clay.py, as bases_mark.py, then WHAT LANDIS:
soils    the mapped soils of each judged hard-rock square of England and Wales, kept out of git
rule     the texture and the water let go of the mineral soils on that rock; reads no peat map
parts    what the two nations' clay squares share and what they do not, and how much of the gap each thing takes up
Soil data (c) Cranfield University (LandIS, NATMAP), Open Licence; only for looking, never an input to peat through time."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

KEPT = Path(__file__).parents[1] / "out/leak-rivals/wet_clay_soils.npz"
BANDS = ((600, 1000), (1000, 1500), (1500, 9000))
GROUPS = ("deep peat", "peaty gley", "peaty podzol", "other gley", "brown or podzol", "other")


def table(landis, name):
    with open(Path(landis) / f"{name}.all.jsonl") as f:
        next(f)
        return [json.loads(v) for v in f]


def group(sub):
    sub = float(sub or 0)
    return 0 if 10 <= sub < 11 else 1 if 7.2 <= sub < 7.3 else 2 if 6.5 <= sub < 6.6 else 3 if 7 <= sub < 8 or 8 <= sub < 9 else 4 if 5 <= sub < 7 else 5


def series(landis):
    """Of each soil series under rough land or, failing it, grass: group; clay, %, and water let go from full to 5 kPa, % of volume, over its mineral soil above 0.6 m."""
    sub, out = {r["SERIES"]: r["SUBGROUP"] for r in table(landis, "SOILSERIES")}, {}
    wet = {r["HORID"]: r for r in table(landis, "HORIZONhydraulics")}
    rows = {}
    for r in table(landis, "HORIZONfundamentals"):
        rows.setdefault((r["SERIES"], r["LU_GROUP"]), []).append(r)
    for s in sub:
        for use in ("OT", "PG", "LE", "AR"):
            got = []
            for r in rows.get((s, use), []):
                thick = min(r["LOWERDEPTH"], 60) - r["UPPERDEPTH"]
                h = wet.get(r["HORID"], {})
                if thick > 0 and r["CLAY"] is not None and h.get("THV0") is not None and h.get("THV5") is not None:
                    got.append((thick, r["CLAY"], h["THV0"] - h["THV5"], r["SANDTOTAL"]))
            if got:
                break
        t = np.array(got) if got else np.full((1, 4), np.nan)
        out[s] = (group(sub[s]), *(t[:, 1:] * t[:, :1]).sum(0) / t[:, 0].sum())
    return out


def mapped(landis, boxes):
    """Share of each square under each soil map unit."""
    import shapely

    tree, got = shapely.STRtree(boxes), [Counter() for _ in boxes]
    with open(Path(landis) / "NationalSoilMap.all.jsonl") as f:
        next(f)
        for line in f:
            r = json.loads(line)
            if not r.get("g") or not r["g"].get("rings"):
                continue
            rings = [v for v in r["g"]["rings"] if len(v) >= 4]
            bounds = np.array([(*np.min(v, 0)[:2], *np.max(v, 0)[:2]) for v in rings])
            box = shapely.box(*bounds[:, :2].min(0), *bounds[:, 2:].max(0))
            on = tree.query(box, predicate="intersects")
            if not len(on):
                continue
            shape = None
            for v in rings:  # esri rings: holes and parts by even and odd
                p = shapely.make_valid(shapely.Polygon([q[:2] for q in v]))
                shape = p if shape is None else shapely.symmetric_difference(shape, p)
            for j, a in zip(on, shapely.area(shapely.intersection(boxes[on], shape)), strict=True):
                got[j][r["a"]["MUSID"]] += a / 1e6
    return got


def setting(ranged, *paths):
    sys.path.insert(0, ranged)
    import whole_sample as ws

    return ws.setting(*paths)[1:4]


def soils(landis, s, g, n):
    import shapely

    q = np.flatnonzero(s.known & (s.england | s.wales) & (g["kind"][n] == 5))
    row, col = s.g.at[q].T
    boxes = shapely.box(col * 1000.0, (1229 - row) * 1000.0, col * 1000.0 + 1000, (1229 - row) * 1000.0 + 1000)
    units, of = mapped(landis, boxes), series(landis)
    parts = {}
    for r in table(landis, "NATMAPassociations"):
        parts.setdefault(r["MUSID"], []).append((r["SERIES"], r["SERIES_PC"]))
    share, soil = np.zeros((len(q), len(GROUPS))), np.full((len(q), 3), np.nan)
    for j, u in enumerate(units):
        w, v = [], []
        for m, a in u.items():
            whole = sum(pc for _, pc in parts.get(m, [])) or 1
            for k, pc in parts.get(m, []):
                if k in of:
                    share[j, of[k][0]] += a * pc / whole
                    if of[k][0] and np.isfinite(of[k][1]):
                        w.append(a * pc / whole)
                        v.append(of[k][1:])
        if sum(w) > 0:
            soil[j] = np.average(v, axis=0, weights=w)
    print(f"{len(q)} squares; mapped ground in them {np.mean([sum(u.values()) for u in units]):.2f}")
    np.savez_compressed(KEPT, at=s.g.at[q], share=share, soil=soil)


def parts(s, g, n, store):
    from wold.history.guard import BRITAIN
    from wold.sources.ground import SOIL_TEXTURE
    from wold.store import fetch, load_manifest

    z, f, m = np.load(KEPT), fetch(BRITAIN, "open", store).fields, load_manifest(store, "open")
    where = {tuple(v): j for j, v in enumerate(z["at"])}
    j = np.array([where.get(tuple(v), -1) for v in s.g.at])
    r, c = s.g.at.T
    names = {k: m["fields"][k]["enum"] for k in ("rock_unit", "drift_unit")}
    code = {k: np.nan_to_num(f[k][r, c]).astype(int) for k in ("rock_unit", "drift_unit", "texture_first", "texture_coarsest")}
    net = (g["pr"] - g["sun"])[n]
    spare, summer, high = net.sum(1), net[:, 4:8].sum(1), g["elevation"][n]
    clay = s.known & (j >= 0) & (g["texture"][n] == "clay")
    share, soil = z["share"][j], z["soil"][j]
    block = s.g.at[:, 0] // 10 * 1000 + s.g.at[:, 1] // 10
    rng = np.random.default_rng(1301)

    def drawn(on, of):
        """Value and its 5 to 95 % range, drawing 10 km blocks again."""
        q = np.flatnonzero(on)
        u, w = np.unique(block[q], return_inverse=True)
        got = [of(np.repeat(q, np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[w])) for _ in range(1000)]
        return of(q), *np.nanquantile(got, (0.05, 0.95))

    def told(on, v, scale=100):
        a, lo, hi = drawn(on, lambda q: scale * np.nanmean(v[q]) if len(q) else np.nan)
        return f"{a:.0f} ({lo:.0f} to {hi:.0f})"

    things = {
        "rock unit": code["rock_unit"], "drift unit": code["drift_unit"], "where clay comes from": code["texture_coarsest"],
        "height": np.digitize(high, (300, 400, 500)), "summer water": np.digitize(summer, (-50, 50)), "yearly water, finer": (spare // 200).astype(int),
        "slope": np.digitize(g["slope"][n].mean(1), (0.07, 0.12, 0.18)), "warmest month": np.digitize(g["tas"][n].max(1), (13.0, 13.7, 14.5)),
        "way to a hollow": np.digitize(np.median(g["way"][n], 1), (120, 180, 260)), "flattest fifth": np.digitize(g["slope"][n].min(1), (0.03, 0.06)), "soil map: peat and peaty tops": np.digitize(share[:, :3].sum(1), (0.25, 0.75)), "soil map: deep peat alone": np.digitize(share[:, 0], (0.1, 0.5)),
    }  # fmt: skip
    for lo, hi in BANDS:
        band = clay & (spare >= lo) & (spare < hi)
        print(f"CLAY on hard rock, {lo} to {hi} mm to spare")
        for nation, on in (("England", band & s.england), ("Wales", band & s.wales)):
            print(f"  {nation}: {on.sum()} squares in {len(np.unique(block[on]))} blocks of 10 km; deep peat by the nation's own map {told(on, s.deep)}; the first peat map, which in England counts shallow peat too {told(on, s.percent)}; soil map deep peat {told(on, share[:, 0])}")
            print("    soil map, %: " + ", ".join(f"{k} {100 * share[on, i].mean():.0f}" for i, k in enumerate(GROUPS)) + "; mineral soil above 0.6 m: " + ", ".join(f"{k} {np.nanmean(soil[on, i]):.1f}" for i, k in enumerate(("clay", "let go to 5 kPa", "sand"))))
            print("    rock", dict(Counter(names["rock_unit"][v] for v in code["rock_unit"][on])), "| drift", dict(Counter(names["drift_unit"][v] for v in code["drift_unit"][on])), "| topsoil named, coarsest", dict(Counter(SOIL_TEXTURE[v] for v in code["texture_coarsest"][on])))
            print(f"    middle height {np.median(high[on]):.0f}, slope {np.median(g['slope'][n][on].mean(1)):.3f}, flattest fifth {np.median(g['slope'][n][on].min(1)):.3f}, water to spare {np.median(spare[on]):.0f}, May to August {np.median(summer[on]):.0f}, warmest month {np.median(g['tas'][n][on].max(1)):.1f}")
        for name, k in things.items():  # Wales's squares weighted to England's classes, and the other way about

            def left(q, k=k):
                e, w = q[s.england[q]], q[s.wales[q]]
                if not len(e) or not len(w):
                    return np.nan
                both = np.intersect1d(k[e], k[w])
                if not len(both):
                    return np.nan
                size = np.array([np.sum(k[e] == v) for v in both], float)
                gap = np.array([s.deep[e][k[e] == v].mean() - s.deep[w][k[w] == v].mean() for v in both])
                return 100 * (size * gap).sum() / size.sum()

            a, b, d = drawn(band, left)
            held = np.mean(np.isin(k[band & s.england], k[band & s.wales]))
            print(f"  gap left among squares alike in {name}: {a:.0f} ({b:.0f} to {d:.0f}) points; {held:.0%} of England's squares have a like in Wales")


def usda(clay, sand):
    """USDA texture class, by wold's names; classes it has no row for go to the nearest it has."""
    silt = 100 - clay - sand
    if clay >= 40:
        return "silty_clay" if silt >= 40 else "clay"
    if clay >= 27:
        return "clay_loam" if sand > 20 else "clay_loam, silty"
    if clay >= 20 and silt < 28 and sand > 45:
        return "sandy clay loam"
    if silt >= 50:
        return "silt_loam"
    if clay >= 7 and sand <= 52:
        return "loam"
    return "sandy_loam" if silt + 1.5 * clay >= 15 and silt + 2 * clay >= 30 else "loamy_sand"


def rule(landis, s, g, n, store):
    """What mineral soils lie on the hard rock that wold calls clay, by area; peat soils left out. No peat map is read."""
    from wold.history.guard import BRITAIN
    from wold.store import fetch, load_manifest

    f, m = fetch(BRITAIN, "open", store).fields, load_manifest(store, "open")
    rock = np.nan_to_num(f["rock_unit"][s.g.at[:, 0], s.g.at[:, 1]]).astype(int)
    q = np.flatnonzero(s.known & (s.england | s.wales) & (g["kind"][n] == 5) & (g["texture"][n] == "clay"))
    row, col = s.g.at[q].T
    import shapely

    units, of = mapped(landis, shapely.box(col * 1000.0, (1229 - row) * 1000.0, col * 1000.0 + 1000, (1229 - row) * 1000.0 + 1000)), series(landis)
    parts = {}
    for r in table(landis, "NATMAPassociations"):
        parts.setdefault(r["MUSID"], []).append((r["SERIES"], r["SERIES_PC"]))
    spare = (g["pr"] - g["sun"])[n[q]].sum(1)
    for text, on in {"all": spare > -9999, "600 mm or more to spare": spare >= 600, **{k: rock[q] == m["fields"]["rock_unit"]["enum"].index(k) for k in ("older_hard_rock", "millstone_grit", "old_red_wales")}}.items():
        for peaty in (True, False):
            kinds, drains, clay, sand, w = Counter(), [], [], [], []
            for j in np.flatnonzero(on):
                for u, a in units[j].items():
                    whole = sum(pc for _, pc in parts.get(u, [])) or 1
                    for k, pc in parts.get(u, []):
                        if k in of and of[k][0] not in ((0,) if peaty else (0, 1, 2)) and np.isfinite(of[k][1:]).all() and a * pc > 0:
                            kinds[usda(of[k][1], of[k][3])] += a * pc / whole
                            drains.append(of[k][2])
                            clay.append(of[k][1])
                            sand.append(of[k][3])
                            w.append(a * pc / whole)
            o = np.argsort(drains)
            c = np.cumsum(np.array(w)[o]) / sum(w)
            lo, mid, hi = (np.array(drains)[o][np.searchsorted(c, v)] for v in (0.1, 0.5, 0.9))
            print(f"{text}, {'all but deep peat' if peaty else 'and no peaty tops'}: {on.sum()} squares; clay {np.average(clay, weights=w):.0f} %, sand {np.average(sand, weights=w):.0f}; lets go to 5 kPa {lo:.1f}, {mid:.1f}, {hi:.1f} % at a tenth, half and nine tenths of ground; " + ", ".join(f"{k} {100 * v / sum(w):.0f} %" for k, v in kinds.most_common()))


def main(ranged, prepared, rivals, out, store, countries, tenths, sample, whole, last, what, landis):
    s, g, n = setting(ranged, prepared, rivals, out, store, countries, tenths)
    {"soils": lambda: soils(landis, s, g, n), "parts": lambda: parts(s, g, n, store), "rule": lambda: rule(landis, s, g, n, store)}[what]()


if __name__ == "__main__":
    main(*sys.argv[1:])
