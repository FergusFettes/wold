"""Every open water score under grass, with a forest's roots (0.966) and a grassland's (0.943), all else alike (grass_roots.yaml). Building: every set here is spent or a building half.

uv run python experiments/grass_roots.py wells                                       # check 2.4, build
uv run python experiments/grass_roots.py rivers STORE BASINS.npz NRFA_FOLDER LINES.npz    # as engine_flow.py flow, with at most 40 squares a basin
uv run python experiments/grass_roots.py dutch DUTCH_FOLDER                          # the 500 opened wells off clay
uv run python experiments/grass_roots.py plains ROOTS RIPARIAN_ZIP STORE             # dry_tubes.py score; ROOTS is forest or cover
uv run python experiments/grass_roots.py meadow ROOTS SOIL STORE                     # hunworth.py; SOIL is simple, as it was scored, or detailed
uv run python experiments/grass_roots.py fen STORE                                   # Wicken, as fen_budget.py
uv run python experiments/grass_roots.py pits STORE LINES LANDIS_FOLDER              # perched.py, a layer in the soil, whole and split
uv run python experiments/grass_roots.py cosmos STORE COSMOS_FOLDER [trees]
uv run python experiments/grass_roots.py bands STORE [trees]                         # evaporation and drought by rain, 30 recorded years; and days of flood
uv run python experiments/grass_roots.py peat SQUARES.npz                            # 600 build squares of the peat map, 11,700 years

Another pair: WOLD_ROOTS="forest cover/0.5", the second with share_draw 0.5, or `cover/climb`, share_draw 1 and share_climb (deep_draw.yaml, deep_climb.yaml). A minute each at most, the pits two; WOLD_RAW_PATH set. Run them side by side."""

import csv
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

import wold.engine
from wold.engine import Engine

HERE = Path(__file__).parent
ROOT = HERE.parent
ROOTS = tuple(os.environ.get("WOLD_ROOTS", "forest cover").split())  # the two that are set side by side: `roots`, or `roots/share_draw`
BANDS = ((500, 600), (600, 700), (700, 800), (800, 1000), (1000, 1500), (1500, 4000))


def under(roots: str, soil: str | None = None):
    """`Engine` with those roots. A run under grass between crowns that never come is the same as one under grass, and is made so, since only that is told its cover."""

    def make(p, soils, table, canopy, *a, cover="forest", **how):
        if all(c == "grass" for c in canopy):
            canopy, cover = ["off"] * len(canopy), "grass"
        soils, (shape, _, draw) = [soil] * len(soils) if soil else soils, roots.partition("/")
        if draw and "detailed" in soils:
            how |= {"share_draw": 1.0, "share_climb": True} if draw == "climb" else {"share_draw": float(draw)}
        return Engine(p, soils, table, canopy, *a, cover=cover, roots=shape, **how)

    return make


def apart(stat, old, new, block, draws: int = 1000) -> str:
    """`stat` with the old roots and the new, and nine in ten of the differences when whole blocks are drawn again. `stat` takes a tuple of arrays, one row a place."""
    rng, each = np.random.default_rng(0), [np.flatnonzero(block == b) for b in np.unique(block)]
    at = lambda v, k: tuple(x[k] for x in v)  # noqa: E731
    got = []
    for _ in range(draws):
        k = np.concatenate([each[i] for i in rng.integers(len(each), size=len(each))])
        got.append(stat(at(new, k)) - stat(at(old, k)))
    a, b = stat(old), stat(new)
    return f"{a:.4f} to {b:.4f}, {b - a:+.4f} ({np.nanquantile(got, 0.05):+.4f} to {np.nanquantile(got, 0.95):+.4f})"


def wells():
    sys.path.insert(0, str(ROOT / "checks"))
    import c2_4_water_table as check

    class Data:
        part = "build"
        file = staticmethod(lambda n: ROOT / "checks/data" / n)

    at, place = ({r["id"]: r for r in csv.DictReader(open(Data.file(n)))} for n in ("wells.csv", "wells_place.csv"))
    for rock in (False, True):
        got = {}
        for r in ROOTS:
            with patch.object(check, "Engine", under(r)), np.errstate(all="ignore"):
                d, depth, guess, swing, swung = check.compare(Data, rock)
            river = np.array([float(place[i]["over_river_m"] or "nan") for i in d["id"]])
            full = np.where((~np.isnan(d["level"])).sum(-1, keepdims=True) >= 8, d["level"].astype(float), np.nan)
            ok = ~check.pumped(full) & ~np.isnan(river)
            right = np.digitize(depth[ok, 0], [1, 3]) == np.digitize(guess[ok, 0], [1, 3])
            got[r] = right, np.abs(np.log(swung[ok] / swing[ok])), np.abs(depth[ok, 0] - guess[ok, 0]), np.abs(depth[ok, 1] - guess[ok, 1])
        block = np.array([at[i]["square"] for i in d["id"][ok]])
        print(f"check 2.4, {ok.sum()} building wells, table {'by rock' if rock else 'as it stands'}")
        for k, (name, stat) in enumerate((("right class of summer depth", np.mean), ("size of the log of swing over measured", np.median), ("summer depth out, m", np.median), ("winter depth out, m", np.median))):
            print(f"  {name}: {apart(lambda v, k=k, stat=stat: stat(v[k]), got[ROOTS[0]], got[ROOTS[1]], block)}")


def _sent(job):
    import engine_flow as ef

    roots, how, p, air, years = job
    return ef.sent(under(roots)(p, ["detailed"], ["simple"], ["off"], cover="grass", **how), air, years)


def rivers(most: int = 40):
    import engine_flow as ef
    from daily_flows import places
    from sun_wind_evaporation import forms

    from wold import habitat
    from wold import rivers as rv
    from wold.engine.site import read_cells
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel
    from wold.sources import Raw
    from wold.sources.records import haduk_years
    from wold.store import fetch

    store, basins, folder, lines = sys.argv[2:6]
    d, ids, share = ef.basins(basins)
    f, raw = fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    at, pet = places(d, f), forms(raw, f)["FAO 56"].reshape(-1, 12)
    draw, keep = np.random.default_rng(0), np.zeros(share.shape, bool)
    for i, v in enumerate(share):
        there = np.flatnonzero(v > 0)
        keep[i, draw.permutation(there)[:most]] = True
    share = share * keep
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & (at >= 0))
    use = use[np.isfinite(pet[at[use]]).all(1)]
    row, col = np.divmod(at[use], 660)
    air = d["tas"][use].astype(float), d["pr"][use].astype(float), pet[at[use]].astype(float)
    years = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    w = share[:, use] / share[:, use].sum(1, keepdims=True)
    whole, total = habitat.runoff(*air[1:]), {}
    for r in csv.DictReader((Path(folder) / "monthly_build.csv").open()):
        total.setdefault((r["id"], int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
    months = np.array([[np.mean(total[i, m]) for m in range(12)] for i in ids])
    real, swing = months / months.mean(1, keepdims=True), lambda v: v[:, [11, 0, 1]].mean(1) / v[:, 5:8].mean(1)  # noqa: E731
    p, _ = read_cells(store, BRITAIN, row, col)
    p = replace(p, to_channel=to_channel(lines, np.c_[row, col]))
    area, rain = np.array([int(i) // 1000 for i in ids]), w @ air[1].sum(1)
    rules = {"as it is": {}, "table by rock": {"rock_table": True}}
    with ProcessPoolExecutor(4) as pool:
        runs = dict(zip([(n, r) for n in rules for r in ROOTS], pool.map(_sent, [(r, how, p, air, years) for how in rules.values() for r in ROOTS]), strict=True))
    print(f"{len(use)} squares, at most {most} a basin")
    for name in rules:
        got, flow, shown = {}, {}, {}
        for r in ROOTS:
            own = runs[name, r]
            v = w @ rv.to_year(own, whole)
            v = np.maximum(v / v.mean(1, keepdims=True), 1e-6)
            shown[r] = v
            got[r], flow[r] = (np.abs(np.log(swing(v) / swing(real))), np.abs(v - real).mean(1)), w @ own.sum(1)
        print(f"rivers, {len(ids)} build gauges, engine {name}. Yearly flow before scaling, middle basin, mm: {np.median(flow[ROOTS[0]]):.1f} to {np.median(flow[ROOTS[1]]):.1f}")
        for title, on in (("all", rain > 0), ("under 800 mm", rain < 800)):
            say = lambda v, on=on: " ".join(f"{x:.2f}" for x in np.median(v[on], 0))  # noqa: E731
            print(f"  {title}, share of the mean month, January to December: measured {say(real)}")
            for r in ROOTS:
                v = shown[r]
                print(f"    {r:10s} {say(v)}; winter over summer against measured, middle {np.median((swing(v) / swing(real))[on]):.2f}, over 1 at {np.mean((swing(v) / swing(real))[on] > 1):.0%}")
            for k, what in enumerate(("winter over summer, log out", "each month out, share of the mean")):
                print(f"  {title}, {on.sum()}, {what}: {apart(lambda v, k=k: np.median(v[k]), *(tuple(x[on] for x in got[r]) for r in ROOTS), area[on])}")


def dutch():
    import dutch_table as dt
    import dutch_table_get as get
    import standing_table as st

    get.OUT = Path(sys.argv[2])
    dt.OUT, dt.KEPT = get.OUT, get.OUT
    made, block, seen = {}, [], []
    for ready in (dt.ready, st.fresh):
        d, _ = ready()
        q = st.off_clay(d)
        block.append(d["square"][q])
        seen.append(dt.summary(d["seen"][q]))
        for r in ROOTS:
            for floor in (False, True):
                with patch.object(dt, "Engine", under(r)):
                    made.setdefault((r, floor), []).append(dt.summary(dt.wold(d, q, floor=floor)["depth"]))
    block, join = np.concatenate(block), lambda v, k: np.concatenate([x[k] for x in v])  # noqa: E731
    print(f"{len(block)} opened Dutch wells off clay, {len(np.unique(block))} squares")
    for floor in (False, True):
        got = {r: (np.abs(join(made[r, floor], "year") - join(seen, "year")).mean(1), np.abs(join(made[r, floor], "winter") - join(seen, "winter")), np.abs(join(made[r, floor], "summer") - join(seen, "summer")),
                   np.abs((join(made[r, floor], "peak") - join(seen, "peak") + 6) % 12 - 6) <= 1) for r in ROOTS}  # fmt: skip
        for k, what in enumerate(("months of the mean year out, m", "winter out, m", "summer out, m", "peak month right")):
            print(f"  {'with held water' if floor else 'the table'}, {what}: {apart(lambda v, k=k: np.mean(v[k]), got[ROOTS[0]], got[ROOTS[1]], block)}")


def plains():
    import dry_tubes

    roots = sys.argv[2]
    sys.argv = [sys.argv[0], "score", *sys.argv[3:]]
    with patch.object(wold.engine, "Engine", under(roots)):
        dry_tubes.score()


def meadow():
    import hunworth

    with patch.object(hunworth, "Engine", under(sys.argv[2], sys.argv[3])):
        hunworth.main(sys.argv[4])


def fen():
    import fen_budget as fb

    from wold.sources import Raw

    p, g, rec, sun = fb.ground(Raw.default(download=False), sys.argv[2])
    print("Wicken. Measured, m: winter 0.11, summer 0.48 and 0.33, lowest 0.66 and 0.40")
    for air, pet in (("warmth", g["pet"]), ("sun", sun)):
        for soil in ("simple", "detailed"):
            for r in ROOTS:
                with patch.object(fb, "Engine", under(r)):
                    e, _, m = fb.run(p, g, rec, pet, soil)
                d = m["depth"]
                print(f"  {air:7s}{soil:9s}{r:10s} winter {np.median(d[:, [0, 1, 11]].mean(1)):.3f}, summer {np.median(d[:, 5:8].mean(1)):.3f}, lowest {np.median(d.max(1)):.3f}; evaporation {np.median(m['evap'].sum(1)):.0f} mm")


def _pits(job):
    import perched
    from take_back import ALL

    args, roots, split = job
    caught, was = [], perched.ahead

    def ahead(score, yes):
        caught.append((np.array(score), np.array(yes)))
        return was(score, yes)

    shares = []
    with patch.object(perched, "Engine", partial(under(roots), **(ALL if split else {}))), patch.object(perched, "ahead", ahead), patch("builtins.print", lambda *a, **k: shares.append(" ".join(map(str, a)))):
        perched.main_pits(*args)
    n = len(caught[0][0])
    whole = [c for c in caught if len(c[0]) == n and np.array_equal(c[1], caught[0][1])]
    rows = [r for r in perched.kept(Path(args[2]))]
    return roots, split, whole, [s.strip() for s in shares if "ground wet" in s], len(rows)


def pits():
    import perched
    from pits_gley import ahead

    from wold.history.guard import BRITAIN
    from wold.store import fetch

    args = sys.argv[2:5]
    with ProcessPoolExecutor(4) as pool:
        got = {(r, s): (w, said) for r, s, w, said, _ in pool.map(_pits, [(args, r, s) for s in (False, True) for r in ROOTS])}
    _, rows = perched.ground(perched.kept(Path(args[2])), fetch(BRITAIN, "open", args[0]).fields)
    block = np.array([int(r["EAST_NSI"] // 20000) * 1000 + int(r["NORTH_NSI"] // 20000) for r in rows])
    for split in (False, True):
        print("soil parted by the layer, with take_back's options" if split else "soil whole, as the engine is")
        for r in ROOTS:
            print(f"  {r}:", " | ".join(got[r, split][1]))
        for name, back in (("tight end", -4), ("loose end", -2)):  # each arm asks twice, share wet and mean depth, last
            for k, what in enumerate(("share wet", "mean depth")):
                old, new = (got[r, split][0][back + k] for r in ROOTS)
                if len(old[0]) != len(block):
                    raise ValueError("pits do not line up")
                print(f"  {name}, rank by {what}: {apart(lambda v: ahead(*v), old, new, block, 300)}")


def cosmos():
    import json

    from moisture_check import YEARS, series
    from pyproj import Transformer

    from wold.engine import site
    from wold.sources import Raw
    from wold.sources.records import terraclimate

    store, folder, trees = sys.argv[2], Path(sys.argv[3]), "trees" in sys.argv
    raw, to, kept = Raw.default(download=False), Transformer.from_crs(4326, 27700, always_xy=True), []
    for s in json.loads((folder / "sites.json").read_text()):
        if ("wood" in s["cover"].lower() or "forest" in s["cover"].lower()) != trees or s["id"] == "WYTH1":  # Wytham is kept shut
            continue
        v, xy = series(s["id"], folder / "vwc"), to.transform(s["lon"], s["lat"])
        if np.isfinite(v).sum() < 48:
            continue
        try:
            site.read([store], [(s["id"], *xy)])
        except ValueError as no:
            if "no land" not in str(no):
                raise
            continue
        kept.append((s["id"], v, xy, terraclimate(raw, s["lon"], s["lat"])))
    p, _ = site.read([store] * len(kept), [(i, *xy) for i, _, xy, _ in kept])
    big, seen, first = p.area.argmax(1), np.array([v for _, v, *_ in kept]), kept[0][3]["years"]
    print(f"COSMOS-UK, {len(kept)} stations {'' if trees else 'not '}under trees")
    for soil in ("simple", "detailed"):
        water = {}
        for r in ROOTS:
            e, out = under(r)(p, [soil], ["off"], ["off"], cover="forest" if trees else "grass"), []
            for y in range(YEARS[0] - 5, YEARS[-1] + 1):
                i = int(np.flatnonzero(first == y)[0])
                m = e.year({k: np.stack([c[k][i] for *_, c in kept])[None] for k in ("tas", "pr", "pet")}, keep=True)["months"]
                if y >= YEARS[0]:
                    out.append([m[k][0, np.arange(len(kept)), big] if k in m else np.zeros((len(kept), 12)) for k in ("soil", "subsoil")])
            water[r] = np.array(out).transpose(1, 2, 0, 3)  # layer, station, year, month
        for title, pick in (("all the soil", lambda w: w.sum(0)), ("top 0.3 m", lambda w: w[0]))[: 2 if soil == "detailed" else 1]:
            got = {}
            for r in ROOTS:
                x = np.where(np.isfinite(seen), pick(water[r]), np.nan)
                cx, cv = np.nanmean(x, 1), np.nanmean(seen, 1)
                like = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(cx, cv, strict=True)])
                ax, av = x - cx[:, None], seen - cv[:, None]
                gone = lambda q: (q[:, 2] - q[:, 5]) / np.ptp(q, axis=1)  # noqa: E731
                ok = np.isfinite(seen)
                got[r] = like, np.array([np.corrcoef(a[k], b[k])[0, 1] for a, b, k in zip(ax, av, ok, strict=True)]), np.abs(gone(cx) - gone(cv))
            for k, what in enumerate(("likeness of the yearly cycle", "likeness of months out of the usual", "share gone March to June, out")):
                print(f"  {soil}, {title}, {what}: {apart(lambda v, k=k: np.nanmedian(v[k]), got[ROOTS[0]], got[ROOTS[1]], np.arange(len(kept)))}")


def bands():
    from wold.engine.flood import flood_years
    from wold.engine.site import _places
    from wold.history.guard import BRITAIN
    from wold.sources import Raw
    from wold.sources.records import haduk_years
    from wold.store import fetch, load_manifest

    store, raw, cover = sys.argv[2], Raw.default(download=False), "forest" if "trees" in sys.argv else "grass"
    about, f = load_manifest(store, "open"), fetch(BRITAIN, "open", store).fields
    rain, land = f["pr"].sum(-1), np.nansum(f["site_fraction[class]"][..., 1:], -1)
    ok, rng = (land > 0.5) & np.isfinite(rain) & np.isfinite(f["dtr"].sum(-1)) & np.isfinite(f["bedrock_class"]), np.random.default_rng(0)
    at = np.concatenate([(k := np.argwhere(ok & (rain >= a) & (rain < b)))[rng.permutation(len(k))[:150]] for a, b in BANDS])
    p, g = _places(((store, str(n), about, {k: v[r, c] for k, v in f.items()}) for n, (r, c) in enumerate(at)), "named", "mapped")
    p = replace(p, to_channel=np.full(len(at), 275.0))
    where, off = haduk_years(raw, at[:, 1] * 1000 + 500.0, (1229 - at[:, 0]) * 1000 + 500.0, g["dtr"].astype(float))
    got, over = {}, {}
    for r in ROOTS:
        e, out, sent = under(r)(p, ["detailed"], ["simple"], ["off"], cover=cover), [], []
        for y in [0, 1, 2, *range(len(off["tas"]))]:
            c = {"tas": g["tas"] + off["tas"][y][where], "pr": g["pr"] * off["pr"][y][where], "pet": g["pet"] * off["pet"][y][where]}
            o = e.year({k: v[None].astype(float) for k, v in c.items()}, keep=True)
            q = o["months"]
            out.append([(v * p.area).sum(-1) for v in (q["evap"][0].sum(-1), q["want"][0].sum(-1), q["evap"][0][..., 5:8].sum(-1), o["index"][0], o["wetness"][0], (o["water_depth"][0].mean(-1) < 0.5))])
        e = under(r)(p, ["detailed"], ["simple"], ["off"], cover=cover)
        for y in [0, *range(len(off["tas"]))]:
            sent.append(np.zeros(len(at)))
            for m in range(12):
                was = e.books[0, :, 3].copy()
                e.month((g["tas"][:, m] + off["tas"][y][where, m])[None], (g["pr"][:, m] * off["pr"][y][where, m])[None], (g["pet"][:, m] * off["pet"][y][where, m])[None])
                sent[-1] += (e.books[0, :, 3] - was) * (m in (0, 1, 2, 9, 10, 11))
        got[r], over[r] = np.array(out)[3:], flood_years(np.array(sent)[1:], 0)
        if np.abs(e.residual()).max() > 1e-6:
            raise ValueError("the books do not balance")
    a, b = got[ROOTS[0]], got[ROOTS[1]]
    pr = g["pr"].sum(-1)
    print(f"{'closed forest' if cover == 'forest' else cover}, 30 recorded years, two layers of soil; with {ROOTS[0]}, and the change with {ROOTS[1]}")
    top = lambda v, q: np.quantile(v[:, q], 0.9, axis=0).mean()  # noqa: E731
    print("days of flood in the wettest year of ten, over the mean year's:", "; ".join(f"{lo}-{hi} mm {top(over[ROOTS[0]], q):.2f} {top(over[ROOTS[1]], q) - top(over[ROOTS[0]], q):+.2f}" for lo, hi in BANDS for q in [(pr >= lo) & (pr < hi)]))
    print("rain mm   | evaporation, mm a year | June to August | driest year of ten, evaporation | drawn over asked, growing months; driest year of ten | share of roots under water | change of yearly evaporation, places from 5 to 95 %")
    for lo, hi in BANDS:
        q = (pr >= lo) & (pr < hi)
        low = lambda v, k, q=q: np.quantile(v[:, k][:, q], 0.1, axis=0).mean()  # noqa: E731
        t = lambda k, q=q: f"{a[:, k][:, q].mean():.3f} {b[:, k][:, q].mean() - a[:, k][:, q].mean():+.3f}"  # noqa: E731
        change = (b[:, 0] - a[:, 0]).mean(0)[q]
        print(f"{lo:4d}-{hi:4d} | {a[:, 0][:, q].mean():.0f} {(b - a)[:, 0][:, q].mean():+.1f} | {a[:, 2][:, q].mean():.0f} {(b - a)[:, 2][:, q].mean():+.1f} | {low(a, 0):.0f} {low(b, 0) - low(a, 0):+.1f} | {t(3)}; {low(a, 3):.3f} {low(b, 3) - low(a, 3):+.3f} | {t(4)} | {np.quantile(change, 0.05):+.1f} to {np.quantile(change, 0.95):+.1f}")


def _peat(job):
    from wold.history import nation, peat
    from wold.history.peat import RULES

    roots, squares, s = job
    with patch.object(peat, "Engine", under(roots)):
        _, bog, _fen, _lost = nation.one((squares, s, 20, 2, RULES["standard"]))
    return bog[-1, 0]


def peat():
    at, m = np.load(sys.argv[2])["at"], np.load(ROOT / "checks/data/peat_map.npz")
    here = {k: m[k][at[:, 0], at[:, 1]] for k in ("part", "percent")}
    s = np.sort(np.random.default_rng(5).permutation(np.flatnonzero((here["part"] == 1) & np.isfinite(here["percent"].astype(float))))[:600])
    with ProcessPoolExecutor(4) as pool:
        made = list(pool.map(_peat, [(r, sys.argv[2], k) for r in ROOTS for k in np.array_split(s, 4)]))
    a, b = (np.concatenate(v) for v in (made[:4], made[4:]))
    real, block = here["percent"][s] >= 50, at[s, 0] // 50 * 1000 + at[s, 1] // 50
    named = lambda v: v >= 0.10  # noqa: E731  m, as peat_beside.py
    print(f"peat, {len(s)} build squares, {real.mean():.0%} mapped as half peat or more; mean depth of bog, m, {np.nanmean(a):.3f} to {np.nanmean(b):.3f}")
    for name, stat in (("share of all squares named", lambda v: v[0].mean()), ("share of mapped peat found", lambda v: v[0][v[1]].mean()), ("share of the named that are right", lambda v: v[1][v[0]].mean())):
        print(f"  {name}: {apart(stat, (named(a), real), (named(b), real), block)}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(HERE))
    globals()[sys.argv[1]]()
