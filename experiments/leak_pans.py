"""Do pans, humus layers and raw humus lie on loose ground where peat is mapped (leak_pans.yaml). Building squares alone; nothing is grown.

Run with the experiments folder of exp/leak-rivals (71aae26) on PYTHONPATH and WOLD_RAW_PATH set. OUT STORE COUNTRIES ARMS as leak_rivals_fifth.py; LANDIS holds the building borings.
uv run --with scikit-learn python experiments/leak_pans.py south OUT STORE COUNTRIES ARMS LANDIS     borings of England and Wales; counts and shares are told, never a boring
uv run --with scikit-learn python experiments/leak_pans.py after OUT STORE COUNTRIES ARMS LANDIS     looked at after: iron pans apart from humus podzols, and what lies under peat
uv run --with scikit-learn python experiments/leak_pans.py north OUT STORE COUNTRIES ARMS            the soil map of Scotland
uv run --with scikit-learn python experiments/leak_pans.py closing OUT STORE COUNTRIES ARMS          the hand sum: when a floor that closes with the water drained would hold a bog"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import leak_rivals_third as l3
import numpy as np
import peat_deep
from hill_ground import BRITAIN, SHAPES, SHUT
from hill_held import kind
from leak_rivals_fifth import Ground
from pits_gley import table
from rasterio.features import rasterize

from wold.grid import Grid
from wold.history.guard import LAID
from wold.sources import Raw
from wold.sources.ground import DRIFT_UNITS, flows

WAY_M, PEAT, NONE, DRAWS = 140.0, 20, 2, 400  # way to a burn as hill_held.yaml; % of a square mapped as peat, and as good as none
WET_MM, CLOSED_KM, OPEN, ICE = 1.0, 7.9, 100.0, 11_700  # mm a day of a closed pan; km of water that closes it; mm a day at first; years since the ice: leak_pans.yaml


def fits(x, t):
    b = np.zeros(x.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + 1e-3 * np.eye(len(b)), x.T @ (t - p) - 1e-3 * b)
        b += np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-7:
            break
    return b


def told(name, t, on, peat, like, block):
    """Share with `t` where peat is mapped and where not, as found, then at the climate and slope of the peat squares."""
    i = np.flatnonzero(on)
    if min((peat & on).sum(), (~peat & on).sum()) < 30:
        return print(f"    {name}: {(peat & on).sum()} and {(~peat & on).sum()}, too few")
    z = [(v - v[i].mean()) / v[i].std() for v in like]
    x = np.column_stack([np.ones(len(t)), *z, *(v * v for v in z), peat])

    def got(j):
        a = j[peat[j]]
        b = fits(x[j], t[j].astype(float))
        flat = x[a].copy()
        flat[:, -1] = 0
        rate = (1 / (1 + np.exp(-flat @ b))).mean()
        return t[a].mean(), t[j[~peat[j]]].mean(), rate, t[a].mean() / max(rate, 1e-4)

    rng, of = np.random.default_rng(1), [i[block[i] == b] for b in np.unique(block[i])]
    again = np.array([got(np.concatenate([of[k] for k in rng.integers(len(of), size=len(of))])) for _ in range(DRAWS)])
    lo, hi = np.nanquantile(again, (0.05, 0.95), 0)
    a = got(i)
    print(f"    {name}: with peat {100 * a[0]:.0f} %, without {100 * a[1]:.0f}, without at like rain, slope and July {100 * a[2]:.0f}; {a[3]:.2f} times as often ({lo[3]:.2f} to {hi[3]:.2f}); {(peat & on).sum()} and {(~peat & on).sum()} in {len(of)} blocks")


def loose(rock, drift, slope, spare):
    """Ground that can shed its spare rain, by its own slope and a middle way to a burn."""
    drift = np.where(np.isin(drift, [DRIFT_UNITS.index(v) for v in LAID]), 0, drift)
    own, below, down = flows(rock, drift)
    fall = slope / (2 * WAY_M)
    return 1000 * (own * fall + np.minimum(below * fall, down)) >= spare / 365.25


def climate(out, at):
    with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        where = {tuple(v): n for n, v in enumerate(z["at"])}
        n = np.array([where[tuple(v)] for v in at])
        return (z["k_pr"][n] - z["k_sun"][n]).sum(1).astype(float), z["k_tas"][n][:, 6].astype(float), z["p_slope"][n, 0].astype(float)


def read(out, landis, countries, f):
    at_ok = {tuple(v) for v in l3.building(out)[0]}
    layers = defaultdict(list)
    for q in table(Path(landis) / "AUGERprofile.build.jsonl"):
        layers[q["AUGERID"]].append((q["UPPER_DEPTH"] if q["UPPER_DEPTH"] is not None else 999, str(q["HORIZON_NOTATION"])))
    rows = [q for q in table(Path(landis) / "AUGERsite.build.jsonl") if q["EASTING"] and kind(str(q["SUBGROUP"]))]
    at = np.array([(1229 - int(q["NORTHING"]) // 1000, int(q["EASTING"]) // 1000) for q in rows])
    keep = np.array([tuple(v) in at_ok for v in at])
    rows, at = [q for q, k in zip(rows, keep, strict=True) if k], at[keep]
    england, wales = peat_deep.england(at, countries)
    ok = (england & ~peat_deep.shut(at)) | wales
    rows, at, england = [q for q, k in zip(rows, ok, strict=True) if k], at[ok], england[ok]
    spare, july, square = climate(out, at)
    told_ = np.array([float(q["SLOPE"]) if str(q["SLOPE"]).isdigit() and int(q["SLOPE"]) < 60 else np.nan for q in rows])
    slope = np.where(np.isfinite(told_), np.tan(np.radians(np.nan_to_num(told_))), square)
    what = np.array([kind(str(q["SUBGROUP"])) for q in rows])
    has = lambda rx: np.array([any(re.search(rx, h) for _, h in layers[q["AUGERID"]]) for q in rows])  # noqa: E731
    top = lambda q: min(layers[q["AUGERID"]], default=(0, ""))[1]  # noqa: E731
    signs = {"iron pan": (what == "thin iron pan") | has(r"Bf"), "humus or cemented layer": has(r"Bh|B[a-z]*m"), "peaty or raw humus top": np.array([bool(re.match(r"(O|H|F|L)", top(q))) for q in rows])}
    signs["wet podzol of any kind"] = np.isin(what, ("thin iron pan", "wet over podzol"))
    signs["any"] = np.any(list(signs.values()), 0)
    use = np.array([str(q["LANDUSE"] or "").lower() for q in rows])
    rough = np.array([any(w in v for w in l3.ROUGH) for v in use])
    rock, drift = (np.nan_to_num(f[k][at[:, 0], at[:, 1]]).astype(int) for k in ("rock_unit", "drift_unit"))
    return at, what, signs, rough, england, spare, july, slope, loose(rock, drift, slope, spare), layers, rows


def south(out, store, countries, arms, landis):
    g = Ground(out, store, countries, arms)
    d = g.d
    at, what, signs, rough, england, spare, july, slope, free, layers, rows = read(out, landis, countries, g.f)
    mapped = np.load(l3.lr.wild_judge.ROOT / "checks/data/peat_map.npz")["percent"][at[:, 0], at[:, 1]]
    block = at[:, 0] // 20 * 1000 + at[:, 1] // 20
    mineral, clear = what != "peat", (mapped >= PEAT) | (mapped <= NONE)
    like = (spare, np.sqrt(slope), july)
    where = {tuple(v): n for n, v in enumerate(d.g.at)}
    row = np.array([where.get(tuple(v), -1) for v in at])
    on = row >= 0
    print(f"{len(at)} borings on {len(set(map(tuple, at)))} squares; loose by slope and a way of {WAY_M:.0f} m {100 * free.mean():.0f} %; on the sample's squares {100 * free[on].mean():.0f} % for {100 * (1 - g.share(g.held))[row[on]].mean():.0f} by its fifths")
    for title, land in {"England and Wales": england | ~england, "England": england, "Wales": ~england}.items():
        for ground, k in {"all loose ground": free, "loose and rough": free & rough, "tight and rough, beside it": ~free & rough}.items():
            print(f"  {title}, {ground}")
            for name, t in signs.items():
                told(name, t, k & land & mineral & clear, mapped >= PEAT, like, block)
    print("  rising with spare rain on loose rough mineral soil where next to no peat is mapped")
    q = free & rough & mineral & (mapped <= NONE)
    for lo, hi in ((0, 400), (400, 700), (700, 1000), (1000, 1500), (1500, 9000)):
        k = q & (spare >= lo) & (spare < hi)
        if k.sum() >= 20:
            print(f"    {lo} to {hi} mm: {k.sum()} borings; " + ", ".join(f"{n} {100 * t[k].mean():.0f}" for n, t in signs.items()))
    print("  what lies under peat soils on loose ground, where the boring went through")
    k = [n for n in np.flatnonzero(free & ~mineral)]
    under = [[h for _, h in sorted(layers[rows[n]["AUGERID"]]) if not re.match(r"\d*b?(O|H|F|L)", h)] for n in k]
    through = [u for u in under if u]
    print(f"    {len(k)} peat borings, {len(through)} went through; under them pan {sum(any('Bf' in h for h in u) for u in through)}, humus or cemented {sum(any(re.search(r'Bh|B[a-z]*m', h) for h in u) for u in through)}, bleached {sum(any('E' in h for h in u) for u in through)}, gleyed grey {sum(any(re.search(r'g|G', h) for h in u) for u in through)}")
    print("  the reverse: missing deep peat certain to be on loose ground, never-ploughed squares of the sample")
    now, tight = g.now(), g.share(g.held)
    sure = np.minimum(np.maximum(d.deep - tight, 0), np.maximum(d.deep - now, 0))
    count = np.bincount(row[on & mineral], minlength=len(d.g.at))
    for name, i in list(g.places.items())[:2]:
        s = np.flatnonzero(i & g.wild)
        for least in (1, 3):
            seen, plain = s[(count[s] >= least) & (sure[s] > 0)], s[(count[s] >= least) & (sure[s] == 0)]
            print(f"    {name}, {least} or more mineral borings: {len(seen)} squares hold {100 * sure[seen].sum() / sure[s].sum():.0f} % of it; squares without such peat {len(plain)}")
            if len(seen) < 5:
                continue
            for n, t in signs.items():
                hit = np.bincount(row[on & mineral & t], minlength=len(d.g.at)) > 0
                print(f"      {n}: found on squares with {100 * sure[seen][hit[seen]].sum() / sure[seen].sum():.0f} % of that peat; on {100 * hit[plain].mean() if len(plain) else np.nan:.0f} % of the others")
    print("  the reverse, wider: every building square with borings, mapped peat over the tight share of its borings")
    key, first = np.unique(at[:, 0] * 1000 + at[:, 1], return_index=True)
    of = np.searchsorted(key, at[:, 0] * 1000 + at[:, 1])
    n = np.bincount(of)
    over = np.maximum(mapped[first] / 100 - np.bincount(of, ~free) / n, 0)
    for title, land in {"England": england, "Wales": ~england}.items():
        s = land[first] & (n >= 3)
        a, b = s & (over > 0), s & (mapped[first] <= NONE) & (spare[first] > 400)
        print(f"    {title}: {a.sum()} squares of 3 borings or more, {b.sum()} without peat and over 400 mm to spare")
        for name, t in signs.items():
            hit = np.bincount(of, t & mineral) > 0
            print(f"      {name}: squares with {100 * over[a][hit[a]].sum() / max(over[a].sum(), 1e-9):.0f} % of that peat; {100 * hit[b].mean():.0f} % of those without")


def after(out, store, countries, arms, landis):
    g = Ground(out, store, countries, arms)
    at, what, signs, rough, england, spare, july, slope, free, layers, rows = read(out, landis, countries, g.f)
    texture = {(q["AUGERID"], q["UPPER_DEPTH"]): str(q["TEXTURE"]).lower() for q in table(Path(landis) / "AUGERprofile.build.jsonl")}
    ids, sub = [q["AUGERID"] for q in rows], np.array([str(q["SUBGROUP"]) for q in rows])
    mapped = np.load(l3.lr.wild_judge.ROOT / "checks/data/peat_map.npz")["percent"][at[:, 0], at[:, 1]]
    noted = np.array([any("Bf" in h for _, h in layers[n]) for n in ids])
    for k in ("6.51", "6.52", "6.41"):
        print(f"  {k}: {(sub == k).sum()} borings, iron pan layer noted in {noted[sub == k].sum()}, humus layer in {signs['humus or cemented layer'][sub == k].sum()}")
    mineral, pan = what != "peat", noted | np.isin(sub, ("6.51", "6.52"))
    wet = pan | np.char.startswith(sub, "6.5")
    humus = signs["humus or cemented layer"] | (sub == "6.41")
    use = free & rough & mineral & ((mapped >= PEAT) | (mapped <= NONE))
    for title, land in {"England and Wales": england | ~england, "England": england, "Wales": ~england}.items():
        print(f"  {title}, loose and rough")
        for name, t in {"iron pan": pan, "iron pan or other 6.5": wet, "humus podzol or layer": humus, "any of them": wet | humus}.items():
            told(name, t, use & land, mapped >= PEAT, (spare, np.sqrt(slope), july), at[:, 0] // 20 * 1000 + at[:, 1] // 20)
    key, first = np.unique(at[:, 0] * 1000 + at[:, 1], return_index=True)
    of = np.searchsorted(key, at[:, 0] * 1000 + at[:, 1])
    n = np.bincount(of)
    over = np.maximum(mapped[first] / 100 - np.bincount(of, ~free) / n, 0)
    for title, land in {"England": england, "Wales": ~england}.items():
        s = land[first] & (n >= 3)
        a, b = s & (over > 0), s & (mapped[first] <= NONE) & (spare[first] > 400)
        for name, t in {"iron pan": pan, "any of them": wet | humus, "or a peaty top": wet | humus | signs["peaty or raw humus top"]}.items():
            hit = np.bincount(of, t & mineral) > 0
            print(f"  {title}, {name}: squares with {100 * over[a][hit[a]].sum() / over[a].sum():.0f} % of the loose peat; {100 * hit[b].mean():.0f} % of those without; {n[a].mean():.1f} and {n[b].mean():.1f} borings a square")
    organic, clay = (lambda h: re.match(r"\d*b?(O|H|F|L)", h)), re.compile(r"clay")
    for title, k in {"loose": free, "tight": ~free}.items():
        under = []
        for i in np.flatnonzero(k & ~mineral):
            lay = sorted(layers[ids[i]])
            if lay and organic(lay[0][1]):
                m = [(d, h, texture[ids[i], d]) for d, h in lay if not organic(h) and h != "None" and 10 <= d < 900]
                if m:
                    under.append(m)
        n = lambda test: sum(any(test(*v) for v in m) for m in under)  # noqa: B023,E731
        print(f"  under peat on {title} ground, {len(under)} borings with named layers, peat {np.median([m[0][0] for m in under]):.0f} cm: iron pan {n(lambda d, h, t: 'Bf' in h)}, humus or cemented {n(lambda d, h, t: re.search('Bh|B[a-z]*m', h))}, bleached {n(lambda d, h, t: 'E' in h)}, grey {n(lambda d, h, t: re.search('g|G', h))}, clay or clay loam {n(lambda d, h, t: clay.search(t))}")
    named = np.array([any(h not in ("None", "") for _, h in layers[n]) for n in ids])
    deep_clay = np.array([any(d >= 25 and d < 900 and clay.search(texture.get((n, d), "")) for d, _ in layers[n]) for n in ids])
    k = free & mineral & named & (mapped >= PEAT)
    print(f"  beside: mineral soils with named layers where peat is mapped, loose, {k.sum()}: iron pan {noted[k].sum()}, clay or clay loam from 25 cm {deep_clay[k].sum()}")


def map_north(on):
    """Shares of each square: peat, pan soils, other podzols, brown soils, gleys; and the same from map units that name no peat."""
    of = Grid("EPSG:27700", 200, *BRITAIN)
    g = gpd.read_file(f"/vsizip/{Raw.default(download=False).find('hutton/soils250k_v1_4.zip').resolve()}/{SHAPES}", columns=[f"{k}{i}" for i in range(1, 9) for k in ("PCENT", "MSG13_", "MSSG13_")])
    group, sub = ([g[f"{k}{i}"].fillna("") for i in range(1, 9)] for k in ("MSG13_", "MSSG13_"))
    share = lambda yes: sum(g[f"PCENT{i + 1}"].astype(float).fillna(0) * yes[i] for i in range(8)) / 100  # noqa: E731
    v = {"peat": share([q.str.endswith("peats") for q in group]), "iron pan": share([s == "Peaty gleyed podzols" for s in sub]), "peaty top": share([s.isin(("Peaty gleyed podzols", "Peaty gleys", "Peaty rankers")) for s in sub]),
         "podzol, no pan named": share([(q == "Podzols") & (s != "Peaty gleyed podzols") for q, s in zip(group, sub, strict=True)]), "brown": share([q.str.lower() == "brown soils" for q in group]), "gley": share([q == "Gleys" for q in group])}  # fmt: skip
    bare = v["peat"] == 0
    v |= {"no-peat units": bare.astype(float), "pan of no-peat units": v["iron pan"] * bare, "brown and podzol of no-peat units": (v["brown"] + v["podzol, no pan named"]) * bare}
    fine_on, out = np.repeat(np.repeat(on, 5, 0), 5, 1), {}
    for name, w in v.items():
        fine = rasterize(zip(g.geometry, w, strict=True), of.shape, fill=np.nan, transform=of.transform, dtype="float32")
        blocks = np.where(fine_on, fine, np.nan).reshape(1230, 5, 660, 5).swapaxes(1, 2).reshape(1230, 660, 25)
        n = np.isfinite(blocks).sum(-1)
        out[name] = np.where(n > 12, np.nansum(blocks, -1) / np.maximum(n, 1), np.nan)
    return out


def north(out, store, countries, arms):
    g = Ground(out, store, countries, arms)
    d = g.d
    r, c = d.g.at.T
    ok = d.scots & d.known
    for x, y, half in SHUT:
        ok &= (abs(c + 0.5 - x) > half) | (abs(1229.5 - r - y) > half)
    on = np.zeros((1230, 660), bool)
    on[r[ok], c[ok]] = True
    v = {k: np.nan_to_num(w[r, c]) for k, w in map_north(on).items()}
    tight, now = g.share(g.held), g.now()
    spare, july, _ = climate(out, d.g.at)
    slope = np.sqrt(np.tan(np.radians(d.g.slope)))
    block = r // 20 * 1000 + c // 20
    soil = v["iron pan"] + v["podzol, no pan named"] + v["brown"]
    pan = v["iron pan"] / np.maximum(soil, 1e-9)
    free_soil = v["pan of no-peat units"] + v["brown and podzol of no-peat units"]
    apart = v["pan of no-peat units"] / np.maximum(free_soil, 1e-9)
    clear = (v["peat"] >= PEAT / 100) | (v["peat"] <= NONE / 100)
    for title, k in {"loose, never ploughed": ok & g.wild & (tight <= 0.2), "tight, never ploughed": ok & g.wild & (tight >= 0.8), "loose, every square": ok & (tight <= 0.2)}.items():
        print(f"  {title}: {k.sum()} squares, peat {100 * v['peat'][k].mean():.0f} %, pan {100 * v['iron pan'][k].mean():.0f}, other podzol {100 * v['podzol, no pan named'][k].mean():.0f}, brown {100 * v['brown'][k].mean():.0f}, gley {100 * v['gley'][k].mean():.0f}")
        like = (spare, slope, july)
        told("pan soils half or more of brown and podzol", pan >= 0.5, k & clear & (soil >= 0.1), v["peat"] >= PEAT / 100, like, block)
        told("the same, from map units that name no peat", apart >= 0.5, k & clear & (free_soil >= 0.1), v["peat"] >= PEAT / 100, like, block)
    sure = np.minimum(np.maximum(d.deep - tight, 0), np.maximum(d.deep - now, 0))
    s = ok & g.wild
    a, b = s & (sure > 0), s & (v["peat"] <= NONE / 100) & (tight <= 0.8)
    print(f"  the reverse, never ploughed: {a.sum()} squares with missing peat certain to be on loose ground; {b.sum()} not all tight and without peat")
    for name in ("iron pan", "peaty top"):
        for least in (0.05, 0.2):
            hit = v[name] >= least
            print(f"    {name} on {100 * least:.0f} % of the square or more: with {100 * sure[a][hit[a]].sum() / sure[a].sum():.0f} % of that peat; on {100 * hit[b].mean():.0f} % of those without")
    hit = v["pan of no-peat units"] >= 0.05
    print(f"    pan in units that name no peat, 5 % or more: with {100 * sure[a][hit[a]].sum() / sure[a].sum():.0f} %; {100 * hit[b].mean():.0f} %")


def closing(out, store, countries, arms):
    """Leak = OPEN x (WET_MM / OPEN) ^ (water drained / CLOSED_KM km); a bog can start when it is under the mean spare rain. Today's rain all through."""
    when = lambda s, w=CLOSED_KM: np.log(OPEN / np.maximum(s / 365.25, WET_MM)) / np.log(OPEN / WET_MM) * w * 1e6 / np.maximum(s, 1.0)  # noqa: E731
    for s in (400, 600, 800, 1000, 1500, 2000, 2250):
        print(f"  {s} mm a year to spare: {when(s):.0f} years; {ICE - when(s):.0f} years ago; with half and twice the water {when(s, CLOSED_KM / 2):.0f}, {when(s, CLOSED_KM * 2):.0f}")
    g = Ground(out, store, countries, arms)
    spare, _, _ = climate(out, g.d.g.at)
    free = np.maximum(1 - g.share(g.held), 0) * g.d.free
    rng = np.random.default_rng(1)
    for name, i in g.places.items():
        k = i & g.wild
        for spread in (0.0, 0.7):
            years = when(spare[k][:, None], CLOSED_KM * np.exp(rng.normal(0, spread, (k.sum(), 200))))
            by = [100 * np.average((years <= ICE - a).mean(1), weights=free[k]) for a in (9000, 6000, 3000, 0)]
            print(f"  {name}, never-ploughed loose ground, spread {spread}: closed by 9,000, 6,000, 3,000 years ago and today " + ", ".join(f"{v:.0f}" for v in by) + f" %; peat mapped over the tight share {100 * np.maximum(g.d.deep - g.share(g.held), 0)[k].sum() / free[k].sum():.0f} % of it")


if __name__ == "__main__":
    {"south": south, "after": after, "north": north, "closing": closing}[sys.argv[1]](*sys.argv[2:])
