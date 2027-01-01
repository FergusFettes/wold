"""Is Wales poorer in deep peat than like ground in England and Scotland, or is it the maps (leak_wales.yaml). Building parts alone; nothing is grown.

PYTHONPATH and WOLD_RAW_PATH as leak_pans.py. OUT, STORE, COUNTRIES, ARMS as leak_pans.py; JULY is leak_july.py's file, every never-ploughed building square with its deep peat; LANDIS holds the building borings and pits.
uv run --with scikit-learn python experiments/leak_wales.py blind OUT STORE COUNTRIES ARMS JULY LANDIS      squares and pits on each side, and made-up borders, before any true one is read
uv run --with scikit-learn python experiments/leak_wales.py like OUT STORE COUNTRIES ARMS JULY LANDIS       each nation beside another on like ground, by three ways of knowing peat
uv run --with scikit-learn python experiments/leak_wales.py border OUT STORE COUNTRIES ARMS JULY LANDIS     the step at the true borders
uv run --with scikit-learn python experiments/leak_wales.py after OUT STORE COUNTRIES ARMS JULY LANDIS GROWN     looked at after. GROWN holds wold's deep share by leak on its sample (reading.py)
uv run --with scikit-learn python experiments/leak_wales.py points OUT STORE COUNTRIES ARMS JULY LANDIS MAPS     looked at after. MAPS is landsim's raw peat_obs folder"""

import sys
from pathlib import Path

import geopandas as gpd
import leak_drawn as dr
import leak_pans as lp
import leak_rivals_third as l3
import numpy as np
import peat_deep
import peat_missed
from hill_ground import SHUT
from leak_rivals_fifth import Ground
from pits_gley import table
from scipy.spatial import cKDTree

from wold.sources import Raw
from wold.store import load_manifest

DRAWS, CALIPER = 400, 0.5  # spreads of the nation asked about, in each of the four
NATIONS, WIDE, MOVED = ("England", "Wales", "Scotland"), (10, 20, 40), (20, 30, 40, 50, 60)


def climate(out, at):
    """Spare rain, July, yearly warmth, slope in degrees by its root."""
    with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        where = {tuple(v): n for n, v in enumerate(z["at"])}
        n = np.array([where[tuple(v)] for v in at])
        tas = z["k_tas"][n].astype(float)
        return np.column_stack([(z["k_pr"][n] - z["k_sun"][n]).sum(1), tas[:, 6], tas.mean(1), np.sqrt(np.degrees(np.arctan(z["p_slope"][n, 0].astype(float))))])


def over(x, t, flag):
    """What `t` is where `flag`, and what the rest have at like ground: by a curve, and by the five nearest within reach. Columns past the fourth count in the curve alone."""
    every = (x - x[flag].mean(0)) / x[flag].std(0)
    z = every[:, :4]
    a, b = np.flatnonzero(flag), np.flatnonzero(~flag)
    far, near = cKDTree(z[b]).query(z[a], 5)
    a, near = a[far[:, 0] <= CALIPER], near[far[:, 0] <= CALIPER]
    if len(a) < 5 or t[b].sum() == 0:
        return (np.nan,) * 4
    w = np.column_stack([np.ones(len(z)), every, every**2])
    curve = 1 / (1 + np.exp(-np.clip(w[a] @ lp.fits(w[b], t[b]), -30, 30)))
    return t[a].mean(), curve.mean(), t[b[near]].mean(), len(a) / flag.sum()


def blocks(at, side):
    return at[:, 0] // side * 1000 + at[:, 1] // side


def against(name, x, t, flag, block, quiet=False):
    """Times as much peat as like ground across the line, by both ways, with ranges over whole blocks."""
    ratio = lambda g: np.log(np.maximum(g[0], 1e-4) / np.maximum(np.array(g[1:3]), 1e-4))  # noqa: E731
    got, rng, of = over(x, t, flag), np.random.default_rng(1), [np.flatnonzero(block == b) for b in np.unique(block)]
    if quiet:
        return ratio(got)[0], 100 * (got[0] - got[1])
    again = np.array([ratio(over(x[j], t[j], flag[j])) for j in (np.concatenate([of[k] for k in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS)) if flag[j].sum() > 9 and (~flag[j]).sum() > 9])
    lo, hi = np.exp(np.nanquantile(again, (0.05, 0.95), 0))
    r = np.exp(ratio(got))
    print(f"    {name}: {flag.sum()} and {(~flag).sum()}, {100 * got[3]:.0f} % matched; has {100 * got[0]:.1f} %, like ground {100 * got[1]:.1f} by curve ({r[0]:.2f} times, {lo[0]:.2f} to {hi[0]:.2f}), {100 * got[2]:.1f} by nearest ({r[1]:.2f}, {lo[1]:.2f} to {hi[1]:.2f}); {100 * (got[0] - got[1]):+.1f} points; least it could show {np.exp(-2.49 * np.nanstd(again[:, 0])):.2f}", flush=True)
    return ratio(got)


class Squares:
    def __init__(self, out, countries, july, store):
        with np.load(july) as z:
            at, self.deep, self.any = z["at"], z["deep"], z["any"]
        every, _, percent = l3.building(out)
        known = {tuple(v): n for n, v in enumerate(every)}
        keep = np.array([tuple(v) in known for v in at]) & np.isfinite(self.deep) & ~self.shut(at)
        self.at, self.deep, self.any = at[keep], self.deep[keep], self.any[keep]
        ok = ~self.shut(every)
        self.every, self.percent = every[ok], percent[ok] / 100
        peat_missed.PEAT = load_manifest(store, "open")["fields"]["superficial_class"]["enum"].index("peat")
        self.rock = peat_missed.geology_share(Raw.default(download=False))
        self.land = gpd.read_file(countries).set_index("CTRY23NM").to_crs(27700).geometry
        self.out = out

    @staticmethod
    def shut(at):
        r, c = at.T
        return np.any([(np.abs(c + 0.5 - x) <= half) & (np.abs(1229.5 - r - y) <= half) for x, y, half in SHUT], 0)

    def of(self, at):
        """Kilometres from each nation, and which one it is."""
        p = gpd.GeoSeries(gpd.points_from_xy(at[:, 1] * 1000 + 500, (1229 - at[:, 0]) * 1000 + 500), crs=27700)
        far = np.column_stack([p.distance(self.land[n]).to_numpy() / 1000 for n in NATIONS])
        return far, far.argmin(1)


def sets(s):
    """Three ways of knowing peat: the nations' own maps on never-ploughed squares, the geology on the same, and the geology on every building square."""
    r, c = s.at.T
    q, k = s.every.T
    return {"nations' maps, never ploughed": (s.at, s.deep), "one geology map, never ploughed": (s.at, s.rock[r, c]), "one geology map, every square": (s.every, s.rock[q, k])}


def line(far, land, a, b):
    """Km into nation `a` from nation `b`; less than nought in `b`."""
    return np.where(land == a, far[:, b], np.where(land == b, -far[:, a], np.nan))


PAIRS = {"Wales from England": (1, 0), "Scotland from England": (2, 0)}


def moved(s, name, at, t):
    """Steps at made-up lines, wholly inside one nation, as logs."""
    far, land = s.of(at)
    x = climate(s.out, at)
    for pair, (a, b) in PAIRS.items():
        d = line(far, land, a, b)
        for w in WIDE:
            steps = []
            for m in MOVED:
                for way in (m, -m):
                    on = np.abs(d - way) < w
                    on &= np.sign(d) == np.sign(way)
                    side = d > way
                    if m >= w and min((side & on).sum(), (~side & on).sum()) >= 30 and t[on].sum() >= 3:
                        steps.append((way, *against("", x[on], t[on], side[on], None, quiet=True)))
            v = np.array([q[1:] for q in steps if np.isfinite(q[1])])
            on = np.abs(d) < w
            text = f"{len(v)} made-up lines, times: " + ", ".join(f"{p:+d} km {np.exp(q):.2f} ({e:+.1f} points)" for p, q, e in steps) if len(v) else "no made-up line can be read"
            print(f"  {name}, {pair}, {w} km: {(on & (d > 0)).sum()} and {(on & (d < 0)).sum()} squares; {text}" + (f"; so the least step to trust is {np.exp(1.64 * np.sqrt(np.mean(v[:, 0] ** 2))):.1f} times, or {1.64 * np.sqrt(np.mean(v[:, 1] ** 2)):.1f} points, either way" if len(v) > 2 else ""), flush=True)


def soils(out, countries, landis, f):
    """Borings, and the pits of the 5 km grid: one survey on both sides, so one rule for what is peat."""
    b = dr.Borings(out, countries, landis, f)
    ok = {tuple(v) for v in l3.building(out)[0]}
    rows = [q for q in table(Path(landis) / "NSIsite.build.jsonl") if q["EASTING"] and q["SUBGROUP"]]
    at = np.array([(1229 - int(q["NORTHING"]) // 1000, int(q["EASTING"]) // 1000) for q in rows])
    keep = np.array([tuple(v) in ok for v in at])
    rows, at = [q for q, k in zip(rows, keep, strict=True) if k], at[keep]
    layers = {}
    for q in table(Path(landis) / "NSIprofile.build.jsonl"):
        if q["UPPERDEPTH"] is not None and q["LOWERDEPTH"] is not None and "peat" in str(q["TEXTURE"]).lower():
            layers[q["NSI_ID"]] = layers.get(q["NSI_ID"], 0) + q["LOWERDEPTH"] - q["UPPERDEPTH"]
    thick = np.array([layers.get(q["NSI_ID"], 0) for q in rows])
    peat = np.array([str(q["SUBGROUP"]).startswith("10") for q in rows])
    return b, at, peat, thick, ~peat_deep.england(at, countries)[0]


def start(out, store, countries, arms, july, landis):
    return Squares(out, countries, july, store), soils(out, countries, landis, Ground(out, store, countries, arms).f)


def blind(*args):
    s, (b, at, _, _, wales) = start(*args)
    far, land = s.of(s.at)
    print("never-ploughed squares:", {n: int((land == i).sum()) for i, n in enumerate(NATIONS)}, "| every:", {n: int((s.of(s.every)[1] == i).sum()) for i, n in enumerate(NATIONS)})
    print("borings, England and Wales:", int(b.england.sum()), int((~b.england).sum()), "rough", int((b.england & b.rough).sum()), int((~b.england & b.rough).sum()), "| pits of the 5 km grid:", int((~wales).sum()), int(wales.sum()))
    for name, (w, t) in sets(s).items():
        moved(s, name, w, t)


def like(*args):
    s, (b, at, peat, thick, wales) = start(*args)
    for name, (w, t) in sets(s).items():
        land, x = s.of(w)[1], climate(s.out, w)
        print(f"  {name}: " + ", ".join(f"{n} {100 * t[land == i].mean():.1f} %" for i, n in enumerate(NATIONS)))
        for a, c in ((1, 0), (1, 2), (0, 2), (0, 1)):
            on = (land == a) | (land == c)
            against(f"{NATIONS[a]} for {NATIONS[c]}", x[on], t[on], land[on] == a, blocks(w, 50)[on])
    land, x = s.of(s.at)[1], climate(s.out, s.at)
    on = land != 2
    against("Wales deep for England peaty of any depth, never ploughed", x[on], np.where(land == 0, s.any, s.deep)[on], land[on] == 1, blocks(s.at, 50)[on])
    _, every = s.of(s.every)
    print(f"  Wales's map on every building square: {100 * s.percent[every == 1].mean():.1f} % of {(every == 1).sum()}")
    x = climate(s.out, b.at)
    x[:, 3] = np.sqrt(np.degrees(np.arctan(b.slope)))
    for name, k in {"borings of peat soil, rough land": b.rough, "borings of peat soil, all": np.ones(len(x), bool)}.items():
        against(f"{name}, Wales for England", x[k], b.peat[k].astype(float), ~b.england[k], blocks(b.at, 50)[k])
    print("  pits of the 5 km grid, Wales for England")
    x = climate(s.out, at)
    for name, t in {"peat soil": peat, "over 40 cm of peat": thick >= 40, "10 to 40 cm": (thick >= 10) & (thick < 40)}.items():
        against(f"{name}; England has {100 * t[~wales].mean():.1f} %, Wales {100 * t[wales].mean():.1f} ({t[wales].sum()} of {wales.sum()})", x, t.astype(float), wales, blocks(at, 50))
    for title, (w, t, p) in {"borings": (~b.england, b.peat, b.mapped), "pits": (wales, peat, np.load(l3.lr.wild_judge.ROOT / "checks/data/peat_map.npz")["percent"][at[:, 0], at[:, 1]])}.items():
        for n, k in {"England": ~w, "Wales": w}.items():
            print(f"  {title} of peat soil, {n}: {(k & t).sum()}; the map's share of their squares {p[k & t].mean():.0f} %, none at all {100 * np.mean(p[k & t] == 0):.0f} %; of mineral soil {(k & ~t).sum()}, {p[k & ~t].mean():.1f} %")


def border(*args):
    s, (b, at, peat, _, _) = start(*args)
    for name, (w, t) in sets(s).items():
        far, land = s.of(w)
        x = climate(s.out, w)
        for pair, (a, c) in PAIRS.items():
            d = line(far, land, a, c)
            for k in WIDE:
                on = np.abs(d) < k
                against(f"{name}, {pair}, {k} km", x[on], t[on], d[on] > 0, blocks(w, 10 if k == 10 else 20)[on])
    far, land = s.of(b.at)
    d = line(far, land, 1, 0)
    x = climate(s.out, b.at)
    x[:, 3] = np.sqrt(np.degrees(np.arctan(b.slope)))
    for k in WIDE:
        on = np.abs(d) < k
        against(f"borings of peat soil, Wales from England, {k} km", x[on], b.peat[on].astype(float), d[on] > 0, blocks(b.at, 20)[on])


LAYERS = {"how flat": ("x flat share, under 4 degrees", "x flattest fifth"), "how high over the land round": ("x above the 2 km round", "x above the 7 km round"), "height": ("x height",), "tight by wold's rock": ("x tight",), "summer damp": ("x summer rain", "x height over the cloud base, summer"), "settlement": ("x names in 3 km", "x names in 15 km", "x ploughable ground in 11 km")}
REGIONS = {"the south-west": lambda e, n: n < 200, "the Lakes": lambda e, n: (n >= 460) & (n < 560) & (e < 360), "the Pennines": lambda e, n: (n >= 350) & (n < 560) & (e >= 360) & (e < 440), "the Cheviots and Kielder": lambda e, n: n >= 560}


def after(out, store, countries, arms, july, landis, grown):
    """Looked at after: what parts the two nations, which England it is, whether each map agrees with its borings, and wold's own bogs put to the same test."""
    s, (b, *_) = start(out, store, countries, arms, july, landis)
    land, x = s.of(s.at)[1], climate(s.out, s.at)
    with np.load(july) as z:
        where = {tuple(v): n for n, v in enumerate(z["at"])}
        n = np.array([where[tuple(v)] for v in s.at])
        layer = {k: np.column_stack([z[q][n] for q in v]) for k, v in LAYERS.items()}
    layer = {k: np.where(np.isfinite(v), v, np.nanmean(v, 0)) for k, v in layer.items()}
    on, block = land != 2, blocks(s.at, 50)
    for name, t in {"nations' maps": s.deep, "one geology map": s.rock[s.at[:, 0], s.at[:, 1]]}.items():
        print(f"  {name}, Wales for England, never ploughed, held equal beside the four")
        for k, v in {"nothing": np.empty((len(x), 0)), **layer, "all of these": np.column_stack(list(layer.values()))}.items():
            against(k, np.column_stack([x, v])[on], t[on], land[on] == 1, block[on])
    print("  Wales for each part of England, nations' maps, the four alone; then flatness and height over the land round as well")
    east, north = s.at[:, 1], 1229 - s.at[:, 0]
    for k, here in REGIONS.items():
        q = (land == 1) | ((land == 0) & here(east, north))
        for v in (np.empty((len(x), 0)), np.column_stack([layer["how flat"], layer["how high over the land round"]])):
            against(f"{k}, which has {100 * s.deep[(land == 0) & here(east, north)].mean():.0f} %", np.column_stack([x, v])[q], s.deep[q], land[q] == 1, block[q])
    print("  each map beside the borings on the same never-ploughed squares")
    mine = {tuple(v): n for n, v in enumerate(s.at)}
    i = np.array([mine.get(tuple(v), -1) for v in b.at])
    small, rng = blocks(b.at, 20), np.random.default_rng(1)
    for name, k in {"England": (i >= 0) & b.england, "Wales": (i >= 0) & ~b.england}.items():
        _, sq = np.unique(i[k], return_inverse=True)
        peat, mapped, of = (np.bincount(sq, v) / np.bincount(sq) for v in (b.peat[k].astype(float), s.deep[i[k]], small[k].astype(float)))
        draw = [np.concatenate([np.flatnonzero(of == g) for g in rng.choice(np.unique(of), len(np.unique(of)))]) for _ in range(DRAWS)]
        lo, hi = np.nanquantile([mapped[j].mean() / max(peat[j].mean(), 1e-3) for j in draw], (0.05, 0.95))
        print(f"    {name}: {k.sum()} borings on {len(peat)} squares in {len(np.unique(of))} blocks of 20 km; peat soil {100 * peat.mean():.1f} % of borings, square by square, deep by the map {100 * mapped.mean():.1f}, {mapped.mean() / peat.mean():.2f} times ({lo:.2f} to {hi:.2f})")
    print("  wold's own bogs on its sample, every kind of land, Wales for England")
    with np.load(grown) as z:
        k = z["known"] & (z["england"] | z["wales"])
        at, wales, x = z["at"][k], z["wales"][k], climate(s.out, z["at"][k])
        for name, t in {"mapped": z["deep"][k], "grown, leak 0.7": z["0.7"][k], "grown, leak 1.2": z["1.2"][k], "grown, the nearest mix": 0.36 * z["0.1"][k] + 0.64 * z["9.6"][k]}.items():
            against(f"{name}, England {100 * t[~wales].mean():.1f} and Wales {100 * t[wales].mean():.1f}", x, t, wales, blocks(at, 50))


def points(out, store, countries, arms, july, landis, maps):
    """Looked at after: whether surveyors bored the peaty part of each square, by the maps' own outlines at the boring; and the pits of the 5 km grid beside the maps. MAPS holds england.gpkg and wales.gpkg."""
    s, (b, at, peat, thick, wales) = start(out, store, countries, arms, july, landis)
    mine = {tuple(v): n for n, v in enumerate(s.at)}
    i = np.array([mine.get(tuple(v), -1) for v in b.at])
    xy = dr.where(b.rows)
    for name, land in {"England": b.england, "Wales": ~b.england}.items():
        k = np.flatnonzero((i >= 0) & land)
        p = gpd.GeoDataFrame({"n": np.arange(len(k))}, geometry=gpd.points_from_xy(xy[k, 0] + 50, xy[k, 1] + 50), crs=27700)
        g = gpd.read_file(Path(maps) / f"{name.lower()}.gpkg", bbox=tuple(p.total_bounds))[["geometry"]].to_crs(27700)
        inside = np.zeros(len(k), bool)
        inside[gpd.sjoin(p, g, predicate="within")["n"].unique()] = True
        whole = s.any[i[k]] if name == "England" else s.deep[i[k]]
        rng, small = np.random.default_rng(1), blocks(b.at[k], 20)
        draw = [np.concatenate([np.flatnonzero(small == v) for v in rng.choice(np.unique(small), len(np.unique(small)))]) for _ in range(DRAWS)]
        ends = lambda f: "{:.2f} to {:.2f}".format(*np.nanquantile([f(j) for j in draw], (0.05, 0.95)))  # noqa: E731
        bias, t, deep = lambda j: inside[j].mean() / whole[j].mean(), b.peat[k], s.deep[i[k]]  # noqa: B023
        fair = lambda j: deep[j].mean() / t[j].mean() * bias(j)  # noqa: B023,E731
        every = np.arange(len(k))
        print(f"  {name}: {len(k)} borings; on the map's outline ({'peaty of any depth' if name == 'England' else 'deep peat'}) {100 * inside.mean():.1f} % of them, for {100 * whole.mean():.1f} % of their squares, {bias(every):.2f} times ({ends(bias)}); peat soil {100 * t[inside].mean():.0f} % on it, {100 * t[~inside].mean():.0f} % off it; the map for the borings, with that put right, {fair(every):.2f} ({ends(fair)})")
    wide = {}  # cm of layers named peat, loamy or sandy peat, peaty loam or sand, as England's map counts
    for q in table(Path(landis) / "AUGERprofile.build.jsonl"):
        if q["UPPER_DEPTH"] is not None and q["LOWER_DEPTH"] is not None and ("peat" in str(q["TEXTURE"]).lower() or str(q["HORIZON_NOTATION"]).startswith("O")):
            wide[q["AUGERID"]] = wide.get(q["AUGERID"], 0) + q["LOWER_DEPTH"] - q["UPPER_DEPTH"]
    cm = np.array([wide.get(q["AUGERID"], 0) for q in b.rows])
    for name, land in {"England": b.england, "Wales": ~b.england}.items():
        k = (i >= 0) & land
        print(f"  {name}, % of borings with so much peat or peaty soil: " + ", ".join(f"{d} cm {100 * (cm[k] >= d).mean():.1f}" for d in (10, 20, 30, 35, 40, 50)) + f"; peat soil by class {100 * b.peat[k].mean():.1f}; deep by the map {100 * s.deep[i[k]].mean():.1f}, any {100 * np.nanmean(s.any[i[k]]):.1f}; peat soils told of no such layer {(b.peat[k] & (cm[k] == 0)).sum()}")
    j = np.array([mine.get(tuple(v), -1) for v in at])
    percent = np.load(l3.lr.wild_judge.ROOT / "checks/data/peat_map.npz")["percent"]
    nation = s.of(s.every)[1]
    from scipy.stats import beta

    for name, land, n in (("England", ~wales, 0), ("Wales", wales, 1)):
        k, wild = land, land & (j >= 0)
        lo = lambda a, m: f"{100 * beta.ppf(0.05, a, m - a + 1) if a else 0:.1f} to {100 * beta.ppf(0.95, a + 1, m - a):.1f}"  # noqa: E731
        print(f"  pits of the grid, {name}: {peat[k].sum()} of {k.sum()} peat soil, {100 * peat[k].mean():.1f} % ({lo(peat[k].sum(), k.sum())}), 40 cm of peat or more {(thick[k] >= 40).sum()}; the map's share of their squares {percent[at[k, 0], at[k, 1]].mean():.1f} %, of every building square {100 * s.percent[nation == n].mean():.1f}")
        print(f"    never ploughed: {peat[wild].sum()} of {wild.sum()}, {100 * peat[wild].mean():.0f} % ({lo(peat[wild].sum(), wild.sum())}); deep by the map on their squares {100 * s.deep[j[wild]].mean():.0f} %, on every one {100 * s.deep[s.of(s.at)[1] == n].mean():.0f}")


if __name__ == "__main__":
    {"blind": blind, "like": like, "border": border, "after": after, "points": points}[sys.argv[1]](*sys.argv[2:])
