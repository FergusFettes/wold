"""The learnt layer of wet_layer.yaml, 1.5 mm a day at 0.5 m, untuned, on evidence it was not set on, and where it would do harm (layer_elsewhere.yaml). Open and building data only.

WOLD_RAW_PATH set, NUMBA_NUM_THREADS=1. STORE UNITS LINES as wet_layer.py. Nothing printed is a single place's value
uv run python experiments/layer_elsewhere.py reach STORE UNITS LINES SITES.json            what wold's two arms say at the COSMOS-UK stations; no measurement read
uv run python experiments/layer_elsewhere.py stations STORE UNITS LINES SITES.json DAILY_FOLDER   is the topsoil there full in winter?
uv run python experiments/layer_elsewhere.py pits STORE UNITS LINES LANDIS_FOLDER          gleyed soil in the building pits
uv run python experiments/layer_elsewhere.py months STORE UNITS LINES BASINS.npz FLOWS PART ARM OUT.npz   a part's rivers, ARM: none | layer. Two minutes on one core
uv run python experiments/layer_elsewhere.py rivers NONE.npz LAYER.npz                     the two beside the gauges
uv run python experiments/layer_elsewhere.py land STORE UNITS LINES LANDIS_FOLDER OUT.png  (uv run --with matplotlib) how much of Britain turns wet, by kind of ground and region"""

import json
import sys
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import wet_layer as wl  # noqa: E402
from pits_gley import NEAR_CM, WINTER, ahead  # noqa: E402

LAYER = (1.5, 0.5)  # mm a day, m: as learnt on the wells
SPIN = 8  # average years run before the one that is read


def laid(p, u):
    return wl.layered(p, u, *LAYER)


def places(store, units, lines, r, c):
    from wold.engine.site import read_cells
    from wold.history.guard import BRITAIN
    from wold.history.start import to_channel
    from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
    from wold.store import fetch

    p, g = read_cells(store, BRITAIN, r, c)
    slope = np.tan(np.radians(np.nan_to_num(g["slope"].astype(float))))
    p = replace(p, to_channel=to_channel(lines, np.c_[r, c]), slope=np.repeat(slope[:, None], p.area.shape[1], 1))
    f = fetch(BRITAIN, "open", units).fields
    return p, g, wl.unit(*(np.array(n)[np.nan_to_num(f[k][r, c]).astype(int)] for k, n in (("drift_unit", DRIFT_UNITS), ("rock_unit", ROCK_UNITS))))


def average(p, g, u, layer: bool):
    """Depth to water in each month of the average year, m, (places, habitats, months), under grass."""
    from wold.engine import Engine

    e = Engine(wl.layered(p, u, *LAYER), ["detailed"], ["simple"], ["off"], cover="grass", **wl.HOW) if layer else Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
    now = {k: g[k].astype(float)[None] for k in ("tas", "pr", "pet")}
    for _ in range(SPIN):
        out = e.year(now, keep=True)
    if np.abs(e.residual()).max() > 1e-6:
        raise ValueError("the books do not balance")
    return out["water_depth"][0], out["months"]["soil"][0]


def over_land(p, v):
    """The mean over a square's dry land off the river, (places, ...)."""
    a = np.where(np.isin(p.habitats, ("water", "riverbank", "floodplain")), 0.0, p.area)
    return (np.nan_to_num(v) * a.reshape(a.shape + (1,) * (v.ndim - 2))).sum(1) / np.maximum(a.sum(1), 1e-9).reshape((-1,) + (1,) * (v.ndim - 2))


def at_stations(store, units, lines, sites):
    from pyproj import Transformer

    here = [q for q in json.loads(Path(sites).read_text()) if "Organic" not in q["soil"]]
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform([q["lon"] for q in here], [q["lat"] for q in here])
    r, c = 1229 - (np.array(y) // 1000).astype(int), (np.array(x) // 1000).astype(int)
    from wold.history.guard import BRITAIN
    from wold.store import fetch

    f = fetch(BRITAIN, "open", store).fields
    ok = np.isfinite(f["pr"][r, c]).all(1) & (np.nan_to_num(f["land_fraction"][r, c]) > 0)
    return [q for q, k in zip(here, ok, strict=True) if k], *places(store, units, lines, r[ok], c[ok])


def reach(store, units, lines, sites):
    here, p, g, u = at_stations(store, units, lines, sites)
    named = np.isin(u, wl.TIGHT)
    (z0, s0), (z1, s1) = (average(p, g, u, k) for k in (False, True))
    print(f"{len(here)} stations on mineral soil, {named.sum()} on ground named tight: {dict(Counter(u[named]))}")
    for cm in (15, 25, 40):
        print(f"  months of the average year with water within {cm} cm, named tight: without {over_land(p, 12.0 * (z0 <= cm / 100).mean(-1))[named].mean():.1f}, with {over_land(p, 12.0 * (z1 <= cm / 100).mean(-1))[named].mean():.1f}")
    a, b = over_land(p, s0)[named], over_land(p, s1)[named]
    print("  water in the soil, named tight, mm by month: without", a.mean(0).round(0), "with", b.mean(0).round(0))
    print("  likeness of the two arms' months at a station, middle:", round(float(np.median([np.corrcoef(i, j)[0, 1] for i, j in zip(a, b, strict=True)])), 3))


TOP_CM, FULL, GRAIN, COLD = 15, 0.9, 2.65, [11, 0, 1]  # the depth the stations sense to; full, of the pores; g a cm3 of mineral grains; December to February


def stations(store, units, lines, sites, daily):
    """The share of December to February with the topsoil full of water: measured by the day, told by water within TOP_CM."""
    from winter_drying import daily as series

    here, p, g, u = at_stations(store, units, lines, sites)
    told = {k: over_land(p, 1.0 * (average(p, g, u, layer)[0][..., COLD] <= TOP_CM / 100)).mean(1) for k, layer in (("wold without", False), ("wold with", True))}
    seen, full = np.full(len(here), np.nan), np.full(len(here), np.nan)
    for i, q in enumerate(here):
        if not (Path(daily) / f"{q['id']}.json").exists() or (d := series(q["id"], Path(daily))) is None:
            continue
        w = d["cosmos_vwc"][d.index.month.isin((12, 1, 2))].dropna() / 100 / (1 - q["bd"] / GRAIN)
        if len(w) >= 180:
            seen[i], full[i] = (w >= FULL).mean(), w.median()
    ok, named = np.isfinite(seen), np.isin(u, wl.TIGHT)
    print(f"{ok.sum()} stations with two winters or more, {(ok & named).sum()} named tight. Pores full in the middle winter day, quarters: named {np.quantile(full[ok & named], [0.25, 0.5, 0.75]).round(2)}, other {np.quantile(full[ok & ~named], [0.25, 0.5, 0.75]).round(2)}")
    on = np.flatnonzero(ok & named)
    guess = np.array([seen[ok & (np.arange(len(seen)) != i)].mean() for i in on])
    say = {"the plain guess": guess} | {k: v[on] for k, v in told.items()}
    again = redraw(np.arange(len(on)))
    print(f"  named tight: share of winter with the topsoil full, measured mean {seen[on].mean():.2f}; stations with over half of winter so {np.mean(seen[on] > 0.5):.0%}; other ground {seen[ok & ~named].mean():.2f}")
    for k, v in say.items():
        m = np.abs(v - seen[on])
        print(f"     {k:16s} says {v.mean():.2f}, mean miss {m.mean():.2f}; less than without in {np.mean([m[q].mean() < np.abs(say['wold without'] - seen[on])[q].mean() for q in again]):.0%} of redraws, than the plain guess in {np.mean([m[q].mean() < np.abs(guess - seen[on])[q].mean() for q in again]):.0%}")


def redraw(where, n=1000):
    rng, blocks = np.random.default_rng(0), [np.flatnonzero(where == b) for b in np.unique(where)]
    return [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]) for _ in range(n)]


def pit_rows(landis, store):
    from perched import ground, kept

    from wold.history.guard import BRITAIN
    from wold.store import fetch

    at, rows = ground(kept(Path(landis)), fetch(BRITAIN, "open", store).fields)
    return at, rows, np.array([q["DGLEY"] for q in rows], float) <= NEAR_CM


def pits(store, units, lines, landis):
    at, rows, yes = pit_rows(landis, store)
    p, g, u = places(store, units, lines, *at.T)
    named = np.isin(u, wl.TIGHT)
    deep = {k: over_land(p, np.minimum(average(p, g, u, layer)[0][..., WINTER].mean(-1), 20)) for k, layer in (("without", False), ("with", True))}
    rain = (g["pr"] - g["pet"])[:, WINTER].sum(1)
    square = np.array([int(q["EAST_NSI"] // 20000) * 1000 + int(q["NORTH_NSI"] // 20000) for q in rows])
    again = redraw(square, 300)
    print(f"{len(rows)} building pits, {yes.mean():.0%} gleyed within {NEAR_CM} cm; {named.sum()} on ground named tight, {yes[named].mean():.0%} gleyed there and {yes[~named].mean():.0%} elsewhere")

    def rank(what, on, arms):
        base, base_name = arms["the plain guess"], "the plain guess"
        print(f"  {what}, {on.sum()} pits: chance that a gleyed pit ranks over another")
        for k, v in arms.items():
            r = [ahead(v[q][on[q]], yes[q][on[q]]) for q in again]
            d = np.array(r) - [ahead(base[q][on[q]], yes[q][on[q]]) for q in again]
            print(f"     {k:18s} {ahead(v[on], yes[on]):.3f} ({np.quantile(r, 0.05):.3f} to {np.quantile(r, 0.95):.3f}); less {base_name} {d.mean():+.3f} ({np.quantile(d, 0.05):+.3f} to {np.quantile(d, 0.95):+.3f}), over it in {np.mean(d > 0):.0%}")
        d = [ahead(-deep["with"][q][on[q]], yes[q][on[q]]) - ahead(-deep["without"][q][on[q]], yes[q][on[q]]) for q in again]
        print(f"     with less without {np.mean(d):+.3f} ({np.quantile(d, 0.05):+.3f} to {np.quantile(d, 0.95):+.3f}), over it in {np.mean(np.array(d) > 0):.0%}")

    rank("all", np.ones(len(yes), bool), {"the plain guess": named.astype(float), "wold without": -deep["without"], "wold with": -deep["with"]})
    rank("on ground named tight", named, {"the plain guess": rain, "wold without": -deep["without"], "wold with": -deep["with"]})
    for k in deep:
        wet = deep[k] <= NEAR_CM / 100
        print(f"  called wet, {k}: {wet.mean():.0%} of pits; finds {wet[yes].mean():.0%} of the gleyed, leaves {(~wet)[~yes].mean():.0%} of the others; on named ground {wet[named].mean():.0%} called for {yes[named].mean():.0%} gleyed")
    wet = over_land(p, 1.0 * (average(p, g, u, True)[0][..., WINTER].mean(-1) <= NEAR_CM / 100))
    spare = {f"{lo} to {hi} mm": named & (rain >= lo) & (rain < hi) for lo, hi in ((-99, 150), (150, 200), (200, 9999))}
    for k, q in ({k: u == k for k, n in Counter(u[named]).most_common() if n >= 20} | spare).items():
        print(f"     {k:18s} {q.sum()} pits: gleyed {yes[q].mean():.2f}, the layer's wet share of their squares {wet[q].mean():.2f}")
    print(f"  called wet by the name alone: finds {named[yes].mean():.0%}, leaves {(~named)[~yes].mean():.0%}")


def months(store, units, lines, basins, flows, part, name, out):
    import engine_rivers as er
    import rivers_data as rd

    import wold.engine
    from wold import cards
    from wold import rivers as wr
    from wold.history.guard import BRITAIN
    from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
    from wold.store import fetch

    er.STORE, er.NETWORK, er.BASINS, rd.FLOWS, er.FLOWS = Path(store), Path(lines), Path(basins), Path(flows), Path(flows)
    f, engine, to_year, kept = fetch(BRITAIN, "open", units).fields, wold.engine.Engine, wr.to_year, {}
    drift, rock = (np.array(n)[np.nan_to_num(f[k]).astype(int)] for k, n in (("drift_unit", DRIFT_UNITS), ("rock_unit", ROCK_UNITS)))

    def with_layer(p, *args, **kw):
        r, c = np.array([n.split("_") for n in p.names], int).T
        u = wl.unit(drift[r, c], rock[r, c])
        kept["named"] = np.isin(u, wl.TIGHT).astype(float)
        steep = np.tan(np.radians(np.nan_to_num(f["slope"][r, c].astype(float))))
        return engine(p, *args, **kw) if name == "none" else engine(laid(replace(p, slope=np.repeat(steep[:, None], p.area.shape[1], 1)), u), *args, **kw, **wl.HOW)

    class Kept:
        """The scaled months, which also keep what each basin made before scaling and its share of named ground."""

        __array_ufunc__ = None

        def __init__(self, m, y):
            self.m, self.scaled = m, to_year(m, y)

        def __rmatmul__(self, w):
            kept["mm"], kept["share"], kept["q"] = w @ self.m, w @ kept["named"], w @ self.scaled
            return kept["q"]

    wold.engine.Engine, wr.to_year, er.land_of = with_layer, Kept, lambda ids, part="build": None
    r = er.run("full", cards.Data(Path(er.__file__).parent / "data", part))
    ids, real = er.rivers_of(part)
    flow = rd.months(part, ids)
    np.savez(out, ids=np.array(ids, int), made=kept["q"] / kept["q"].mean(1, keepdims=True), mm=kept["mm"], share=kept["share"], real=real, m3s=flow.mean(1), typical=np.median(er.rivers_of("build")[1], 0))
    print(name, part, {k: r[k] for k in ("value", "n", "baseline")}, {k: r["parts"][k] for k in ("winter_over_summer_times_out", "within_1.5", "nothing_in_summer")})


def rivers(none, layer):
    import csv

    a, b = np.load(none), np.load(layer)
    if (a["ids"] != b["ids"]).any():
        raise ValueError("not the same rivers")
    where = {int(q["id"]): q for q in csv.DictReader(open(Path(__file__).parents[1] / "checks/data/river_gauges.csv"))}
    g = [where[int(i)] for i in a["ids"]]
    square = np.array([int(float(q["easting"]) // 50_000) * 100 + int(float(q["northing"]) // 50_000) for q in g])
    seen = a["m3s"] * 31.557e6 / np.array([float(q["area_km2"]) for q in g]) / 1000
    real, share, again = a["real"], a["share"], redraw(square)
    out = lambda m: np.abs(m - real).mean(1)  # noqa: E731
    low = lambda m: np.abs(m[:, 5:8].mean(1) - real[:, 5:8].mean(1))  # noqa: E731
    year = lambda q: np.abs(q["mm"].sum(1) - seen)  # noqa: E731
    say = {"months out": (out(a["made"]), out(b["made"])), "summer's share, miss": (low(a["made"]), low(b["made"])), "the year's flow, mm, miss": (year(a), year(b))}
    typical = np.broadcast_to(a["typical"] / a["typical"].mean(), real.shape)
    print(f"{len(g)} rivers in {len(np.unique(square))} squares of 50 km; named tight, share of basin, quarters {np.quantile(share, [0.25, 0.5, 0.75]).round(2)}. The same months for all: months {np.median(out(typical)):.3f}, summer {np.median(low(typical)):.3f}")
    for t, on in {"all": share >= 0, "under a fifth named tight": share < 0.2, "a fifth to a half": (share >= 0.2) & (share < 0.5), "over half": share >= 0.5}.items():
        print(f"  {t}, {on.sum()} rivers")
        for k, (x, y) in say.items():
            d = [np.median(y[q][on[q]]) - np.median(x[q][on[q]]) for q in again if on[q].any()]
            print(f"     {k:26s} without {np.median(x[on]):.3f}, with {np.median(y[on]):.3f}; change {np.median(y[on]) - np.median(x[on]):+.3f} ({np.quantile(d, 0.05):+.3f} to {np.quantile(d, 0.95):+.3f}), less in {np.mean(np.array(d) < 0):.0%} of redraws; nearer on {np.mean(y[on] < x[on]):.0%} of rivers")


EVERY = 4  # one square in so many each way


def land(store, units, lines, landis, picture):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from peat_missed import COUNTRIES, countries

    from wold.history.guard import BRITAIN
    from wold.sources import Raw
    from wold.store import fetch

    f = fetch(BRITAIN, "open", store).fields
    ok = np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1) & (np.nan_to_num(f["land_fraction"]) >= 0.5) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.2)
    ok &= np.add.outer(np.arange(ok.shape[0]) % EVERY, 10 * (np.arange(ok.shape[1]) % EVERY)) == 0
    r, c = np.nonzero(ok)
    p, g, u = places(store, units, lines, r, c)
    named, spare = np.isin(u, wl.TIGHT), (g["pr"] - g["pet"])[:, WINTER].sum(1)
    was, now = (over_land(p, 1.0 * (average(p, g, u, k)[0][..., WINTER].mean(-1) <= NEAR_CM / 100)) for k in (False, True))
    at, rows, yes = pit_rows(landis, store)
    _, _, pit = places(store, units, lines, *at.T)
    print(f"{len(r)} squares, one in {EVERY**2}. Share of dry land off the river with water within {NEAR_CM} cm from December to March of the average year: without {was.mean():.3f}, with {now.mean():.3f}; named tight {named.mean():.3f}")
    print("  kind of ground, named tight: share of Britain; wet without, with; pits gleyed there (England and Wales), number")
    for k, n in Counter(u[named]).most_common():
        q, z = u == k, pit == k
        if n >= 30:
            print(f"     {k:24s} {q.mean():.3f}  {was[q].mean():.2f} {now[q].mean():.2f}  {f'{yes[z].mean():.2f} {z.sum()}' if z.sum() >= 20 else 'few pits'}")
    q = ~named
    print(f"     {'all other ground':24s} {q.mean():.3f}  {was[q].mean():.2f} {now[q].mean():.2f}  {yes[~np.isin(pit, wl.TIGHT)].mean():.2f}")
    nation = countries(Raw.default(download=False))[r, c]
    x, y, high = c, 1229 - r, np.nan_to_num(f["elevation"][r, c])
    regions = {n: nation == k for k, n in enumerate(COUNTRIES, 1)}
    regions |= {"England, north of 400 km": (nation == 1) & (y >= 400), "England, south, east of 450 km": (nation == 1) & (y < 400) & (x >= 450), "England, south and west": (nation == 1) & (y < 400) & (x < 450), "over 200 m": high >= 200, "under 200 m": high < 200}
    px, py = at[:, 1], 1229 - at[:, 0]
    where = {"England, north of 400 km": py >= 400, "England, south, east of 450 km": (py < 400) & (px >= 450)}
    print("  region: named tight; wet without, with; pits gleyed, where the region's line can be drawn by the grid alone")
    for k, q in regions.items():
        print(f"     {k:32s} {named[q].mean():.2f}  {was[q].mean():.2f} {now[q].mean():.2f}  {f'{yes[where[k]].mean():.2f}' if k in where else ''}")
    print("  by spare rain of December to March, mm, named ground: share turned wet; pits gleyed on named ground")
    ps = (f["pr"] - f["pet"])[at[:, 0], at[:, 1]][:, WINTER].sum(1)
    for a, b in ((-99, 100), (100, 150), (150, 200), (200, 300), (300, 500), (500, 9999)):
        q, z = named & (spare >= a) & (spare < b), np.isin(pit, wl.TIGHT) & (ps >= a) & (ps < b)
        print(f"     {a:4d} to {b:4d}  {(now - was)[q].mean():.2f}, {q.sum()} squares; {yes[z].mean() if z.any() else np.nan:.2f}, {z.sum()} pits")
    fig, ax = plt.subplots(1, 3, figsize=(13, 9))
    for a, v, t in zip(ax, (was, now), ("wet in winter, without", "with the layer"), strict=False):
        m = a.scatter(x, y, c=v, s=2, marker="s", cmap="viridis_r", vmin=0, vmax=1)
        a.set_title(t)
    ax[2].scatter(px, py, c=np.where(yes, "#2a4d8f", "#e0c070"), s=4)
    ax[2].set_title("building pits: gleyed within 40 cm (dark)")
    for a in ax:
        a.set_aspect("equal")
        a.set_xlim(0, 660)
        a.set_ylim(0, 1230)
    fig.colorbar(m, ax=ax, shrink=0.5, label="share of dry land off the river")
    fig.savefig(picture, dpi=80)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
    {"reach": reach, "stations": stations, "pits": pits, "months": months, "rivers": rivers, "land": land}[sys.argv[1]](*sys.argv[2:])
