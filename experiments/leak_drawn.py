"""Is the loose ground that bears peat loose only on the 1:625,000 map (leak_drawn.yaml). Building parts alone; nothing is grown.

PYTHONPATH, WOLD_RAW_PATH and OUT STORE COUNTRIES ARMS as leak_pans.py; LANDIS holds the building borings and pits. TERRAIN is a raw folder with os_terrain50.
uv run --with scikit-learn python experiments/leak_drawn.py soil OUT STORE COUNTRIES ARMS LANDIS              texture, stones, grey and class of the soil, loose ground and tight
uv run --with scikit-learn python experiments/leak_drawn.py place OUT STORE COUNTRIES ARMS LANDIS TERRAIN     where peat lies on soil that is free by its texture
uv run --with scikit-learn python experiments/leak_drawn.py north OUT STORE COUNTRIES ARMS                    the soil map of Scotland"""

import os
import re
import sys
from collections import Counter
from pathlib import Path

import geopandas as gpd
import leak_pans as lp
import leak_rivals_third as l3
import numpy as np
from leak_rivals_fifth import Ground
from pits_gley import table
from scipy.ndimage import uniform_filter
from shapely import STRtree, points

from wold import habitat
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

CLAY = re.compile(r"(^|silty |sandy |humose )clay$")  # clay, silty clay, sandy clay
HEAVY = re.compile(r"(^|silty |sandy |humose )clay( loam)?$")  # and clay loam, silty clay loam; sandy clay loam is taken for light, below
STAGNO = ("5.13", "5.42", "5.72", "5.82", "6.43")
STONY = ("many", "abundant", "very many", "extremely abundant")
DEEP_CM = 25


def heavy(t):
    return bool(HEAVY.search(t)) and "sandy clay loam" not in t


def survey(sub):
    """What the soil survey's own class says of the water."""
    if sub.startswith("10"):
        return "peat"
    if sub.startswith(("4.", "7.")) or sub in STAGNO:
        return "slowly permeable"
    if sub.startswith("6.5"):
        return "wet over podzol"
    if sub.startswith(("8.", "6.4")) or sub in ("5.12", "5.43", "5.73", "5.83", "5.32", "5.62", "2.2"):
        return "wet from below"
    return "free"


class Borings:
    def __init__(self, out, countries, landis, f):
        self.at, _, _, self.rough, self.england, self.spare, self.july, self.slope, self.loose, _, self.rows = lp.read(out, landis, countries, f)
        layers = {}
        for q in table(Path(landis) / "AUGERprofile.build.jsonl"):
            if q["UPPER_DEPTH"] is not None:
                layers.setdefault(q["AUGERID"], []).append((q["UPPER_DEPTH"], str(q["TEXTURE"]).strip().lower(), str(q["HORIZON_NOTATION"]), str(q["STONE_ABUND"]), str(q["MATRIX_COLOUR"]), str(q["MOTTLE_ABUND"])))
        self.layers = [sorted(layers.get(q["AUGERID"], [])) for q in self.rows]
        self.what = np.array([survey(str(q["SUBGROUP"])) for q in self.rows])
        self.peat = self.what == "peat"
        self.mapped = np.load(l3.lr.wild_judge.ROOT / "checks/data/peat_map.npz")["percent"][self.at[:, 0], self.at[:, 1]]
        self.block = self.at[:, 0] // 20 * 1000 + self.at[:, 1] // 20
        self.like = (self.spare, np.sqrt(self.slope), self.july)
        self.high = f["elevation"][self.at[:, 0], self.at[:, 1]]
        self.bare = np.nan_to_num(f["superficial_class"][self.at[:, 0], self.at[:, 1]]) == 0
        self.sub = [self.under(v, p) for v, p in zip(self.layers, self.peat, strict=True)]  # mineral layers under peat, or from 25 cm of a mineral soil
        self.told = np.array([bool(v) for v in self.sub])

    @staticmethod
    def under(layers, peat):
        """Mineral layers whose texture is told: under peat, or from 25 cm of a mineral soil."""
        organic = lambda t: "peat" in t or t.startswith("organic")  # noqa: E731
        named = [v for v in layers if v[1] != "none"]
        if not peat:
            return [v for v in named if v[0] >= DEEP_CM and not organic(v[1])]
        tops = [v[0] for v in named if organic(v[1])]
        return [v for v in named if tops and v[0] > min(tops) and v[0] >= 10 and not organic(v[1])]

    def has(self, test, first=False):
        return np.array([any(test(v) for v in (u[:1] if first else u)) for u in self.sub])


SIGNS = {"clay": lambda v: bool(CLAY.search(v[1])), "clay or clay loam": lambda v: heavy(v[1]), "sand or loamy sand": lambda v: v[1].endswith("sand"), "stony": lambda v: v[3] in STONY,
         "grey by its layer's name": lambda v: "g" in v[2] or "G" in v[2]}  # fmt: skip


def soil(out, store, countries, arms, landis):
    f = Ground(out, store, countries, arms).f
    b = Borings(out, countries, landis, f)
    print(f"{len(b.rows)} borings; {b.peat.sum()} of peat, {(b.peat & b.told).sum()} of them told of mineral soil below; loose and rough {(b.loose & b.rough).sum()}, of peat {(b.loose & b.rough & b.peat).sum()}, told below {(b.loose & b.rough & b.peat & b.told).sum()}")
    everywhere, hill = np.ones(len(b.rows), bool), b.high >= 200
    for title, k in {"loose, rough": b.loose & b.rough, "loose, rough, over 200 m": b.loose & b.rough & hill, "loose, all uses": b.loose, "tight, rough": ~b.loose & b.rough}.items():
        for land, w in {"England and Wales": everywhere, "England": b.england, "Wales": ~b.england}.items():
            for pair, on, flag in (("under peat, for mineral soils with none mapped", b.told & (b.peat | (b.mapped <= lp.NONE)), b.peat), ("mineral soils beside mapped peat, for those with none", b.told & ~b.peat & ((b.mapped >= lp.PEAT) | (b.mapped <= lp.NONE)), b.mapped >= lp.PEAT)):
                print(f"  {title}, {land}: {pair}")
                for name, test in SIGNS.items():
                    lp.told(name, b.has(test), k & w & on, flag, b.like, b.block)
                lp.told("clay or clay loam in the first layer alone", b.has(SIGNS["clay or clay loam"], True), k & w & on, flag, b.like, b.block)
            on = ~b.peat & ((b.mapped >= lp.PEAT) | (b.mapped <= lp.NONE))
            for name in ("slowly permeable", "wet from below", "free"):
                lp.told(f"class {name}, beside peat for none", b.what == name, k & w & on, b.mapped >= lp.PEAT, b.like, b.block)
    print("the survey's class of mineral soils")
    for title, k in {"loose, rough": b.loose & b.rough, "tight, rough": ~b.loose & b.rough, "loose, all": b.loose, "tight, all": ~b.loose}.items():
        for near, p in {"peat mapped": b.mapped >= lp.PEAT, "none": b.mapped <= lp.NONE}.items():
            q = k & p & ~b.peat
            light = q & b.told
            print(f"  {title}, {near}: {q.sum()}; " + ", ".join(f"{v} {100 * np.mean(b.what[q] == v):.0f} %" for v in ("slowly permeable", "wet from below", "wet over podzol", "free")) + f"; free and with no clay or clay loam {100 * np.mean((b.what[light] == 'free') & ~b.has(SIGNS['clay or clay loam'])[light]):.0f} %; no drift on wold's map {100 * b.bare[q].mean():.0f} %, of the slowly permeable {100 * b.bare[q & (b.what == 'slowly permeable')].mean():.0f} %")
    pits(landis, out, countries, f, b)


def pits(landis, out, countries, f, b):
    """How well texture tells the surveyor's own slowly permeable layer, on pits; and what that makes of the soil under peat."""
    feature = {q["NSI_ID"]: q for q in table(Path(landis) / "NSIfeatures.build.jsonl")}
    layers = {}
    for q in table(Path(landis) / "NSIprofile.build.jsonl"):
        if q["UPPERDEPTH"] is not None and q["UPPERDEPTH"] >= DEEP_CM:
            layers.setdefault(q["NSI_ID"], []).append(str(q["TEXTURE"]).strip().lower())
    ok = {tuple(v) for v in l3.building(out)[0]}
    rows = [q for q in table(Path(landis) / "NSIsite.build.jsonl") if q["EASTING"] and q["NSI_ID"] in feature and not str(q["SUBGROUP"]).startswith(("10", "9")) and q["NSI_ID"] in layers and (1229 - int(q["NORTHING"]) // 1000, int(q["EASTING"]) // 1000) in ok]
    at = np.array([(1229 - int(q["NORTHING"]) // 1000, int(q["EASTING"]) // 1000) for q in rows])
    spare, _, square = lp.climate(out, at)
    deg = np.array([float(q["SLOPE"]) if str(q["SLOPE"]).isdigit() and int(q["SLOPE"]) < 60 else np.nan for q in rows])
    rock, drift = (np.nan_to_num(f[k][at[:, 0], at[:, 1]]).astype(int) for k in ("rock_unit", "drift_unit"))
    loose = lp.loose(rock, drift, np.where(np.isfinite(deg), np.tan(np.radians(np.nan_to_num(deg))), square), spare)
    shut = np.array([feature[q["NSI_ID"]]["DSPL"] is not None and feature[q["NSI_ID"]]["DSPL"] < 999 for q in rows])
    rough = np.array([any(w in str(q["LANDUSE"]).lower() for w in l3.ROUGH) for q in rows])
    mapped = np.load(l3.lr.wild_judge.ROOT / "checks/data/peat_map.npz")["percent"][at[:, 0], at[:, 1]]
    signs = {"clay": np.array([any(CLAY.search(t) for t in layers[q["NSI_ID"]]) for q in rows]), "clay or clay loam": np.array([any(heavy(t) for t in layers[q["NSI_ID"]]) for q in rows])}
    print("pits, the surveyor's slowly permeable layer")
    for title, k in {"loose": loose, "loose, rough": loose & rough, "loose, rough, peat mapped": loose & rough & (mapped >= lp.PEAT), "loose, rough, none": loose & rough & (mapped <= lp.NONE), "tight": ~loose, "tight, rough": ~loose & rough}.items():
        print(f"  {title}: {k.sum()} pits, {100 * shut[k].mean():.0f} % have it; " + "; ".join(f"{n}: {100 * v[k].mean():.0f} % of pits, {100 * shut[k & v].mean():.0f} % of those have it and {100 * shut[k & ~v].mean():.0f} % of the rest" for n, v in signs.items()))
    print("ground mis-drawn, % of peat borings on loose ground")
    of = np.array([f"{r // 20}_{c // 20}" for r, c in b.at])
    for title, k in {"rough": b.loose & b.rough & b.peat & b.told, "rough, over 200 m": b.loose & b.rough & b.peat & b.told & (b.high >= 200), "every use": b.loose & b.peat & b.told}.items():
        for name in ("clay", "clay or clay loam"):
            has, p = b.has(SIGNS[name]), loose & rough
            yes, no = shut[p & signs[name]].mean(), shut[p & ~signs[name]].mean()
            i, rng = np.flatnonzero(k), np.random.default_rng(1)
            groups = [i[of[i] == v] for v in np.unique(of[i])]
            again = [np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))]) for _ in range(400)]
            est = lambda j: 100 * (has[j].mean() * yes + (1 - has[j].mean()) * no)  # noqa: B023,E731
            print(f"  {title}, by {name}: {len(i)} borings, the sign {100 * has[i].mean():.0f} %, the layer by the pits' odds {est(i):.0f} ({np.quantile([est(j) for j in again], 0.05):.0f} to {np.quantile([est(j) for j in again], 0.95):.0f})")


def where(rows):
    return np.array([(float(q["EASTING"]), float(q["NORTHING"])) for q in rows])


def to_gather(flow, area, least=5.0):
    """Metres down the flow path to the first pixel that `least` ha shed to."""
    down, order = flow.idxs_ds, flow.idxs_seq  # the order runs from the mouths up
    way, a = np.zeros(area.size), area.ravel()
    ny, nx = area.shape
    for i in order:
        j = down[i]
        if a[i] < least and j != i:
            way[i] = way[j] + 50 * np.hypot(i // nx - j // nx, i % nx - j % nx)
    return way.reshape(ny, nx)


def lie(x, terrain):
    """From 50 m terrain and mapped rivers, at places `x`, metres east and north: height over the mean within 500 m, ground above that sheds to it, ha, way to a stream and to a stream's head, m;
    then slope, degrees, how hollow the ground is, m a neighbour stands over it at 100 m, and the way down to where 5 ha gather, m."""
    raw = Raw([Path(terrain), *map(Path, os.environ["WOLD_RAW_PATH"].split(":"))], download=False)
    rivers = gpd.read_file(f"/vsizip/{raw.find('os_open_rivers/oprvrs_gpkg_gb.zip').resolve()}/Data/oprvrs_gb.gpkg", layer="watercourse_link")
    ends = [(g.coords[0][:2], g.coords[-1][:2]) for g in rivers.geometry]
    count = Counter(p for pair in ends for p in pair)
    heads = STRtree(points([a for a, _ in ends if count[a] == 1]))  # links run downstream: where one starts and nothing else meets
    lines = STRtree(rivers.geometry.values)
    spot = points(x)
    out = np.full((len(x), 7), np.nan)
    for tree, col in ((lines, 2), (heads, 3)):
        i, d = tree.query_nearest(spot, return_distance=True, all_matches=False)
        out[i[0], col] = d
    key = (x // 20_000).astype(int)
    for e, n in np.unique(key, axis=0):
        m = 3000
        g = Grid("EPSG:27700", 50, max(e * 20_000 - m, 0), max(n * 20_000 - m, 0), (e + 1) * 20_000 + m, (n + 1) * 20_000 + m)
        z = os_terrain50(raw, g)
        full = np.where(np.isfinite(z), z, 0.0)
        flow = habitat._flow(z, 50)
        area = flow.upstream_area("km2") * 100
        way = to_gather(flow, area)
        tilt = np.degrees(np.arctan(np.hypot(*np.gradient(full, 50))))
        bowl = uniform_filter(full, 5) - full
        over = full - uniform_filter(full, 21)
        i = np.flatnonzero((key == (e, n)).all(1))
        r, c = np.clip(((g.ymax - x[i, 1]) / 50).round().astype(int), 1, z.shape[0] - 1), np.clip(((x[i, 0] - g.xmin) / 50).round().astype(int), 1, z.shape[1] - 1)
        out[i, 0] = np.mean([over[r - a, c - d] for a in (0, 1) for d in (0, 1)], 0)
        for v, col in ((tilt, 4), (bowl, 5), (way, 6)):
            out[i, col] = np.mean([v[r - a, c - d] for a in (0, 1) for d in (0, 1)], 0)
        out[i, 1] = np.exp(np.mean([np.log(np.maximum(area[r - a, c - d], 0.25)) for a in (0, 1) for d in (0, 1)], 0))
    return out


def place(out, store, countries, arms, landis, terrain):
    f = Ground(out, store, countries, arms).f
    b = Borings(out, countries, landis, f)
    over, area, stream, head = lie(where(b.rows), terrain).T[:4]
    form = np.array([str(q["SLOPE_FORM"]) for q in b.rows])
    light = b.told & ~b.has(SIGNS["clay or clay loam"])
    free_soil = light & (b.what == "free")
    print(f"free by texture under peat, loose and rough: {(b.loose & b.rough & b.peat & light).sum()} borings")
    signs = {"5 m or more under the ground about it": over <= -5, "5 m or more over it": over >= 5, "1 ha or more sheds to it": area >= 1, "within 150 m of a mapped stream": stream <= 150, "within 300 m of a stream's head": head <= 300, "hollow slope by the surveyor": form == "CV"}
    signs["water from beside: any but the second"] = np.any([v for k, v in signs.items() if "over it" not in k], 0)
    for title, k in {"loose, rough": b.loose & b.rough, "loose, rough, over 200 m": b.loose & b.rough & (b.high >= 200)}.items():
        for pair, on, flag in (("peat on light soil, for free light soil with no peat mapped", (b.peat & light) | (free_soil & (b.mapped <= lp.NONE)), b.peat), ("peat on light soil, for free light soil on squares with peat", (b.peat & light) | (free_soil & (b.mapped >= lp.PEAT)), b.peat), ("peat on light soil, for peat on clay or clay loam", b.peat & b.told, light)):
            print(f"  {title}: {pair}; slope in the middle {np.degrees(np.arctan(np.median(b.slope[k & on & flag]))):.1f} and {np.degrees(np.arctan(np.median(b.slope[k & on & ~flag]))):.1f} degrees")
            for name, t in signs.items():
                lp.told(name, t, k & on, flag, b.like, b.block)

    print("looked at after, for the light peats were too few")
    k = b.loose & b.rough
    near = b.mapped >= lp.PEAT
    for title, q in {"peat on light soil": k & b.peat & light, "peat on clay or clay loam": k & b.peat & b.told & ~light, "peat, soil below not told": k & b.peat & ~b.told, "free light soil": k & free_soil, "slowly permeable by class": k & (b.what == "slowly permeable")}.items():
        print(f"  {title}: {q.sum()} in {len(np.unique(b.block[q]))} blocks, over 200 m {100 * (b.high[q] >= 200).mean():.0f} %, spare {np.median(b.spare[q]):.0f} mm, {np.degrees(np.arctan(np.median(b.slope[q]))):.0f} degrees; " + ", ".join(f"{n} {100 * t[q].mean():.0f}" for n, t in signs.items()) + f"; way to a stream {np.median(stream[q]):.0f} m, sheds to it {np.median(area[q]):.1f} ha")
    for pair, on, flag in (("all loose rough peat, for soils free by class", b.peat | (b.what == "free"), b.peat), ("the same over 200 m", (b.peat | (b.what == "free")) & (b.high >= 200), b.peat), ("the same, both on squares with peat mapped", (b.peat | (b.what == "free")) & near, b.peat)):
        print(f"  {pair}")
        for name, t in signs.items():
            lp.told(name, t, k & on, flag, b.like, b.block)



def north(out, store, countries, arms):
    g = Ground(out, store, countries, arms)
    d = g.d
    r, c = d.g.at.T
    ok = d.scots & d.known & g.wild
    for x, y, half in lp.SHUT:
        ok &= (abs(c + 0.5 - x) > half) | (abs(1229.5 - r - y) > half)
    on = np.zeros((1230, 660), bool)
    on[r[ok], c[ok]] = True
    of = Grid("EPSG:27700", 200, *lp.BRITAIN)
    m = gpd.read_file(f"/vsizip/{Raw.default(download=False).find('hutton/soils250k_v1_4.zip').resolve()}/{lp.SHAPES}", columns=[f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_", "MSSG13_")])
    group, sub = ([m[f"{k}{i}"].fillna("") for i in range(1, 9)] for k in ("MSG13_", "MSSG13_"))
    share = lambda test: sum(m[f"PCENT{i + 1}"].astype(float).fillna(0) * test(group[i], sub[i]) for i in range(8)) / 100  # noqa: E731
    peat = share(lambda a, s: a.str.endswith("peats"))
    v = {"peat": peat, "gley": share(lambda a, s: a == "Gleys"), "pan": share(lambda a, s: s == "Peaty gleyed podzols"), "free": share(lambda a, s: a.str.lower().isin(("brown soils", "podzols")) & (s != "Peaty gleyed podzols")), "ranker or rock": share(lambda a, s: a.isin(("Rankers", "Lithosols", "Regosols")))}
    top = np.array(["gley", "pan", "free", "ranker or rock"])[np.argmax([v[k] for k in ("gley", "pan", "free", "ranker or rock")], 0)]
    alone = v["gley"] + v["pan"] + v["free"] + v["ranker or rock"] <= 0.02
    for k in ("gley", "pan", "free", "ranker or rock"):
        v[f"peat whose unit's first other soil is {k}"] = peat * ((top == k) & ~alone)
    v["peat in units of peat alone"] = peat * alone
    v["unit names peat"] = (peat > 0).astype(float)
    fine_on, got = np.repeat(np.repeat(on, 5, 0), 5, 1), {}
    for name, w in v.items():
        fine = lp.rasterize(zip(m.geometry, w, strict=True), of.shape, fill=np.nan, transform=of.transform, dtype="float32")
        blocks = np.where(fine_on, fine, np.nan).reshape(1230, 5, 660, 5).swapaxes(1, 2).reshape(1230, 660, 25)
        n = np.isfinite(blocks).sum(-1)
        got[name] = np.nan_to_num(np.where(n > 12, np.nansum(blocks, -1) / np.maximum(n, 1), np.nan)[r, c])
    tight, now = g.share(g.held), g.now()
    sure = np.minimum(np.maximum(d.deep - tight, 0), np.maximum(d.deep - now, 0))
    mineral = got["gley"] + got["pan"] + got["free"]
    for title, k in {"loose, under a fifth tight": ok & (tight <= 0.2), "tight, over four fifths": ok & (tight >= 0.8)}.items():
        for near, p in {"peat on a fifth or more": got["peat"] >= 0.2, "peat on 2 % or less": got["peat"] <= 0.02}.items():
            q = k & p & (mineral > 0.1)
            print(f"  {title}, {near}: {q.sum()} squares; of gley, pan and free soils: gley {100 * got['gley'][q].sum() / mineral[q].sum():.0f}, pan {100 * got['pan'][q].sum() / mineral[q].sum():.0f}, free {100 * got['free'][q].sum() / mineral[q].sum():.0f} %; units that name peat on {100 * got['unit names peat'][q].mean():.0f} % of the ground")
    a = ok & (sure > 0)
    w = sure[a] / np.maximum(got["peat"][a], 1e-9)
    print(f"  missing peat certain to be on loose ground, {a.sum()} squares, by the unit it is drawn in: " + ", ".join(f"{k.removeprefix('peat ')} {100 * (w * got[k][a]).sum() / sure[a].sum():.0f} %" for k in got if k.startswith("peat ")))


if __name__ == "__main__":
    {"soil": soil, "place": place, "north": north}[sys.argv[1]](*sys.argv[2:])
