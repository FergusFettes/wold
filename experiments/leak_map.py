"""Where would a measured leak under hill soil change how wet the soil is? (leak_map.yaml). Reads no peat map and no water level.

uv run python experiments/leak_map.py window                       the leaks that matter, on made-up slopes: the Engine beside a slope cut into 40 pieces
uv run python experiments/leak_map.py grow STORE RAW OUT.npz N     the largest leak that still leaves each fifth of a square wet, by setting; N squares, 0 for all, on the first setting alone
uv run python experiments/leak_map.py score STORE OUT.npz          shares by leak range
uv run python experiments/leak_map.py draw STORE OUT.npz TO.png    the map"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.engine.held import PERCH_SPREAD
from wold.engine.params import COVER_TEXTURE, ROCK_TEXTURE
from wold.engine.site import named
from wold.grid import Grid
from wold.history import peat
from wold.sources import rasters
from wold.sources.climate import DAYS, _uk, penman_monteith
from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
from wold.store import fetch, load_manifest

LEAKS = np.r_[1e-6, np.geomspace(0.02, 60, 15)]  # mm a day
SEASONS = {"winter": [11, 0, 1, 2], "summer": [4, 5, 6, 7, 8]}
WET_M, YEARS, SPIN, CORES = 0.3, 8, 2, 10
MONTH = np.arange(12)
SOIL_M, SIDE = 0.6, 0.81  # m; m a day
# (sideways m a day, soil m, evaporation, doubled slope); the first is the one mapped
SETTINGS = [(SIDE, SOIL_M, "sun", False), (0.09, SOIL_M, "sun", False), (2.2, SOIL_M, "sun", False), (6.0, SOIL_M, "sun", False), (SIDE, 0.35, "sun", False), (SIDE, 1.0, "sun", False),
            (6.0, 0.35, "sun", False), (6.0, 1.0, "sun", False), (SIDE, SOIL_M, "warmth", False), (6.0, SOIL_M, "sun", True)]


def depths(climate, tan, way, texture, side, soil, seed, double=False, leaks=LEAKS):
    """Mean depth to water by month over YEARS drawn years, m, no deeper than the soil: (places, leaks, 12). `leaks`: the same for all, or (places, leaks). `climate`: tas, pr, pet, (places, 12)."""
    leaks = np.broadcast_to(leaks, (len(tan), np.shape(leaks)[-1]))
    n, m = leaks.shape
    long = lambda v: np.repeat(np.asarray(v), m, 0)  # noqa: E731
    one = np.ones((n * m, 1))
    p = Places([""] * (n * m), ["steep"], one, soil * one, 1000 * one, 0 * one, long(texture)[:, None], slope=long(tan)[:, None], to_channel=long(way), perch=soil * one, perch_leak=leaks.reshape(-1, 1), slab_k=side * one)
    e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 20}, double_slope=double)
    rng, total = np.random.default_rng(seed), 0.0
    c = {k: long(v) for k, v in climate.items()}
    for y in range(SPIN + YEARS):
        got = e.year(peat.weather(c, 1, rng))["water_depth"][0, :, 0]
        if y >= SPIN:
            total = total + np.minimum(got, soil)
    assert np.abs(e.residual()).max() < 1e-6
    return (total / YEARS).reshape(n, m, 12)


def most(depth, wet=WET_M, leaks=LEAKS):
    """The largest leak that leaves the mean depth at `wet` or less, along the last axis; 0 where none does, inf where all do."""
    under = depth <= wet
    k = np.where(under.all(-1), len(leaks), np.argmin(under, -1))
    i = np.clip(k, 1, len(leaks) - 1)
    a, b = (np.take_along_axis(depth, j[..., None], -1)[..., 0] for j in (i - 1, i))
    at = np.log(leaks[i - 1]) + (np.log(leaks[i]) - np.log(leaks[i - 1])) * np.clip((wet - a) / np.maximum(b - a, 1e-9), 0, 1)
    return np.where(k == 0, 0.0, np.where(k == len(leaks), np.inf, np.exp(at)))


# ---- made-up slopes ------------------------------------------------------------------------------

CLIMATES = {"north-west": (1800, 450), "uplands": (1100, 480), "lowland": (650, 560)}


def made(rain, asked):
    """The sketch's year, by month."""
    c = np.cos(2 * np.pi * (MONTH + 0.5) / 12)
    return {"tas": 8 - 5 * c, "pr": rain / 12 * (1 + 0.2 * c), "pet": asked / 12 * (1 - 0.85 * c)}


def pieces(rain, asked, side, tan, seed, soil, sy, daily=True, narrow=1.0, length=260.0, n=40, leaks=LEAKS):
    """The orchestrator's sketch (evidence/leakwin.py), its weather by day or spread evenly over the month; `narrow`: how much wider the top of the slope is than its foot. Winter and summer depth, (seasons, leaks), and the foot's lowest fifth."""
    rng, dx, most_mm = np.random.default_rng(seed), length / n, 125 * soil
    wide = np.linspace(narrow, 1, n + 1)
    cell = (wide[1:] + wide[:-1]) / 2
    sub = max(8, int(np.ceil(side * tan * narrow / sy / dx / 0.4)))
    h, store, out = np.full((len(leaks), n), soil / 2), np.full((len(leaks), n), most_mm), np.zeros((12, len(leaks), n))
    for day in range(365 * (SPIN + YEARS)):
        month = min(int(day % 365 / 30.42), 11)
        ph = 2 * np.pi * (day % 365) / 365
        if day % 365 % 30 == 0:
            swing = np.exp(rng.normal(0, peat.SPREAD) - peat.SPREAD**2 / 2)
        p = ((rng.random() < 0.5) * rng.exponential(2 * rain / 365) if daily else rain / 365 * swing) * (1 + 0.2 * np.cos(ph))
        e = asked / 365 * (1 - 0.85 * np.cos(ph))
        store += p - e * np.minimum(1, 2 * np.maximum(store, 0) / most_mm)
        up = np.minimum(np.maximum(most_mm / 2 - store, 0), 1000 * sy * h)
        store, h = store + up, h - up / 1000 / sy
        over = np.maximum(store - most_mm, 0)
        store -= over
        for _ in range(sub):
            q = side * h * tan * wide[1:]
            h = h + over / 1000 / sy / sub + (np.concatenate([np.zeros((len(leaks), 1)), q[:, :-1]], 1) - q) / cell / dx / sy / sub
            h = np.minimum(np.maximum(h - leaks[:, None] / 1000 / sy / sub, 0), soil)
        if day >= 365 * SPIN:
            out[month] += (soil - h) / (30.42 * YEARS)
    return np.array([out[s].mean(0).mean(-1) for s in SEASONS.values()])


def show(d):
    """Depth at leaks of nothing, 0.2, 1 and 5, the largest leak that leaves it wet, and the leaks between which a tenth and nine tenths of the change falls, with the size of that change."""
    at = [np.interp(np.log(x), np.log(LEAKS), d) for x in (1e-6, 0.2, 1, 5)]
    f = (d - d[0]) / max(d[-1] - d[0], 1e-9)
    lo, hi = (np.exp(np.interp(x, f, np.log(LEAKS))) for x in (0.1, 0.9))
    return " ".join(f"{v:.2f}" for v in at) + f"  wet to {most(d):6.2f}  matters {lo:5.2f} to {hi:5.2f}, moves {d[-1] - d[0]:.2f} m"


def window():
    seeds = range(4)
    print("winter depth to water, m, at a leak of 0, 0.2, 1 and 5 mm a day; soil 0.6 m, slope 260 m, sandy loam (yield 0.21) and clay loam (0.07)")
    for name, (rain, asked) in CLIMATES.items():
        for side in (0.09, 0.81, 2.2, 6.0):
            for tan in (0.03, 0.10, 0.25):
                c = {k: v[None] for k, v in made(rain, asked).items()}
                w = [SEASONS["winter"]]
                for texture in ("sandy_loam", "clay_loam"):
                    d = np.array([depths(c, np.array([tan]), np.array([130.0]), np.array([texture]), side, 0.6, s)[0] for s in seeds])
                    of = [most(v[:, w[0]].mean(-1)) for v in d]
                    print(f"{name:10} {side:4} m/d slope {tan:4}  Engine {texture:10} {show(d.mean(0)[:, w[0]].mean(-1))}; by seed {min(of):.2f} to {max(of):.2f}")
                if side in (0.81, 6.0):
                    for say, kw in {"cut, daily": {}, "cut, even": {"daily": False}, "cut, narrowing 4:1": {"narrow": 4.0}}.items():
                        d = np.mean([pieces(rain, asked, side, tan, s, 0.6, 0.1, **kw)[0] for s in (0, 1)], 0)
                        print(f"{'':32}{say:18} {show(d)}")


# ---- the map -------------------------------------------------------------------------------------

BRITAIN, HILL_M = (0, 0, 660_000, 1_230_000), 200
OFF = ("valley_floor", "lower_slope", "mid_slope", "upper_slope", "steep")  # ground off the river's own
HARD = ("sandstone", "conglomerate_breccia", "felsic_igneous", "mafic_igneous", "volcaniclastic", "metamorphic_psammite_quartzite", "metamorphic_pelite_schist", "gneiss_migmatite", "millstone_grit", "old_red_scotland", "old_red_wales",
        "older_hard_rock", "torridonian", "moine", "dalradian")
# mm a day: the least and the most that the sources of leak_map.yaml give each kind; first all of them, then flows alone, no conductivity
KINDS = {
    "clayey till": ((0.02, 6.8), (0.02, 0.28)), "other till": ((0.08, 100.0), (0.08, 1.40)), "gravel and sand": ((1.75, 6200.0), (1.75, 9.45)), "lake clay": ((0.005, 0.05), (0.005, 0.05)),
    "head and brickearth": ((2.8, 1000.0), (2.8, 1000.0)), "hard rock": ((0.44, 5.13), (0.44, 5.13)), "mudstone and coal rock": ((1.1, 30.0), (2.36, 5.13)), "soft clay": ((0.078, 3.6), (0.37, 2.51)), "open rock": ((3.4, 1000.0), (3.4, 1000.0)),
}
DRIFTS = {"clayey till": ("clayey_till",), "other till": ("till", "other_diamicton"), "gravel and sand": ("glaciofluvial_sand_gravel", "river_terrace", "blown_sand", "raised_beach_marine_terrace"),
          "lake clay": ("glaciolacustrine", "lacustrine"), "head and brickearth": ("head_colluvium", "brickearth")}
ROCKS = {"hard rock": HARD, "mudstone and coal rock": ("mudstone_shale", "siltstone_heterolithic", "coal_bearing"), "soft clay": ("soft_clay", "tertiary_clay", "mercia_mudstone", "evaporite_bearing"),
         "open rock": ("chalk", "limestone", "permo_triassic_sandstone", "unconsolidated_tertiary")}


def kinds(rock, drift):
    """The kind of ground, a place in KINDS, from codes; what was laid since the ice (peat, river mud, marsh) is looked through to the rock. -1 where no rock is known."""
    out, names = np.full(rock.shape, -1), list(KINDS)
    for table, units, v in ((ROCKS, ROCK_UNITS, rock), (DRIFTS, DRIFT_UNITS, drift)):
        for k, of in table.items():
            out[np.isin(v, [units.index(u) for u in of])] = names.index(k)
    return out


def country(store, raw):
    """Every square with a slope, a climate and known rock, by name, and its five parts."""
    f, m = fetch(BRITAIN, "open", store).fields, load_manifest(store, "open")
    codes = {k: np.nan_to_num(f[k]).astype(int) for k in ("rock_unit", "drift_unit", "texture_first", "texture_coarsest")}
    had, grid = {}, Grid("EPSG:27700", 1000, *BRITAIN)
    for k in ("sun", "pv", "sfcWind"):
        a, t, _ = _uk(f"{raw}/hadukgrid/{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc", k)
        had[k] = np.stack([rasters.warp(v.astype(float), t, "EPSG:27700", grid, "average") for v in a], -1)
    sun = penman_monteith(f["tas"].astype(float), f["dtr"].astype(float), had["sun"] / DAYS, had["pv"] / 10, had["sfcWind"], grid.latitudes(), f["elevation"].astype(float))
    names = [c["name"] for c in m["classes"]]
    share = np.nan_to_num(f["site_fraction[class]"])[..., [names.index(k) for k in OFF]].sum(-1) * np.nan_to_num(f["land_fraction"])
    way, tan, kind = f["part_to_hollow"], f["part_slope"], kinds(codes["rock_unit"], codes["drift_unit"])
    whole = (share > 0) & np.isfinite(way).all(-1) & np.isfinite(tan).all(-1) & (way > 0).all(-1) & np.isfinite(f["pr"]).all(-1)
    on = whole & np.isfinite(sun).all(-1) & (kind >= 0)
    print(f"{whole.sum():,} squares with ground off the river, {(whole & ~on).sum():,} left out for want of sunshine or rock")
    enum = m["fields"]["texture_first"]["enum"]
    wet, r, c = f["pr"].sum(-1), *np.nonzero(on)
    first, coarse = (np.array(enum)[codes[k][on]] for k in ("texture_first", "texture_coarsest"))
    by_rock = np.array([COVER_TEXTURE.get(DRIFT_UNITS[d]) or ROCK_TEXTURE.get(ROCK_UNITS[k], "loam") for d, k in zip(codes["drift_unit"][on], codes["rock_unit"][on], strict=True)])
    texture = np.array([named(a, b, w) or z for a, b, w, z in zip(first, coarse, wet[on], by_rock, strict=True)])
    fine = codes["texture_first"][on] > enum.index("sandy_loam")
    return {"row": r, "col": c, "way": way[on].astype(float), "tan": np.clip(tan[on].astype(float), 0, None), "share": share[on], "kind": kind[on], "high": f["elevation"][on] >= HILL_M, "texture": texture, "fine": fine,
            "tas": f["tas"][on].astype(float), "pr": f["pr"][on].astype(float), "warmth": f["pet"][on].astype(float), "sun": sun[on]}


def one(job):
    climate, tan, way, texture, leaks, setting, seed = job
    side, soil, asked, double = setting
    d = depths({"tas": climate["tas"], "pr": climate["pr"], "pet": climate[asked]}, tan, way, texture, side, soil, seed, double, leaks)
    return np.stack([d[..., s].mean(-1) for s in SEASONS.values()], 1).astype("f2")


def run(pool, s, pick, setting, seed, leaks=LEAKS):
    """Depth to water, (squares, parts, seasons, leaks); `leaks` the same for all, or (squares, leaks)."""
    i, k = np.repeat(pick, 5), np.tile(np.arange(5), len(pick))
    bits = np.array_split(np.arange(len(i)), max(1, len(i) // 400))
    leaks = np.broadcast_to(leaks, (len(pick), np.shape(leaks)[-1]))
    jobs = [({v: s[v][i[b]] for v in ("tas", "pr", setting[2])}, s["tan"][i[b], k[b]], s["way"][i[b], k[b]], s["texture"][i[b]], leaks[b // 5], setting, seed) for b in bits]
    return np.concatenate(list(pool.map(one, jobs))).reshape(len(pick), 5, len(SEASONS), -1)


def grow(store, raw, out, squares, first="0", last="99"):
    """N squares drawn evenly from hills and from the rest, by each of SETTINGS from `first` to `last`, seed 0; 0 for every square by the first setting, at the two ends of its own range alone."""
    s, n, t = country(store, raw), int(squares), time.time()
    rng = np.random.default_rng(1)
    pick = np.arange(len(s["row"])) if n == 0 else np.sort(np.concatenate([rng.permutation(np.flatnonzero(on))[: n // 2] for on in (s["high"], ~s["high"])]))
    with ProcessPoolExecutor(CORES) as pool:
        if n == 0:
            got = {"0": run(pool, s, pick, SETTINGS[0], 0, np.array([v[0] for v in KINDS.values()])[s["kind"]])}
        else:
            got = {}
            for i, v in enumerate(SETTINGS):
                if int(first) <= i <= int(last):
                    got[str(i)] = run(pool, s, pick, v, 0)
                    print(v, f"{time.time() - t:.0f} s", flush=True)
            if int(first) == 0:
                got |= {f"seed {k}": run(pool, s, pick, SETTINGS[0], k) for k in (1, 2)}
    np.savez(out, pick=pick, **{k: v[pick] for k, v in s.items() if k not in ("tas", "pr", "warmth", "sun")}, spare=(s["pr"] - s["sun"]).sum(-1)[pick] / 365.25, **got)


CLASSES = ("wet whatever the leak", "free whatever the leak", "decided by the leak")


def ranges(kind, fine, arm):
    """The least and most leak of each square, mm a day: by all sources, by flows alone; "named": till with a fine first-named topsoil taken as clayey (issue 117); "pan": hard rock as tight as till, for a pan none has measured;
    "alike": no kind told, two soils in three within a third to three times 1 mm a day (hill_ground.yaml), tenth to nine tenths."""
    names = list(KINDS)
    if arm == "alike":
        return np.broadcast_to(np.exp(1.2816 * PERCH_SPREAD * np.array([-1, 1])), (len(kind), 2))
    if arm == "named":
        kind = np.where((kind == names.index("other till")) & fine, names.index("clayey till"), kind)
    ends = np.array([v[arm == "flows"] for v in KINDS.values()])[kind]
    if arm == "pan":
        ends[kind == names.index("hard rock"), 0] = KINDS["other till"][0][0]
    return ends


def classed(most_leak, ends):
    """A place in CLASSES for each (squares, parts), from the largest leak that leaves it wet."""
    return np.where(most_leak >= ends[:, 1:], 0, np.where(most_leak < ends[:, :1], 1, 2))


def score(store, path):
    z, names = np.load(path), list(KINDS)
    w, high, kind = np.repeat(z["share"][:, None], 5, 1), z["high"], z["kind"]
    zones = {"hills": high, "low ground": ~high}
    m = {(k, season): most(z[k][:, :, j].astype(float)) for k in z.files if z[k].ndim == 4 for j, season in enumerate(SEASONS)}
    parts = lambda c, on, n=3: " ".join(f"{100 * w[on][c[on] == i].sum() / w[on].sum():5.1f}" for i in range(n))  # noqa: E731
    base = {arm: ranges(kind, z["fine"], arm) for arm in ("all", "flows", "named", "pan", "alike")}
    print("% of ground off the river: wet, free, decided")
    for zone, on in zones.items():
        print(f"\n{zone}: {on.sum()} squares; spare rain, mm a day, tenth, middle, nine tenths {np.percentile(z['spare'][on], [10, 50, 90]).round(1).tolist()}; largest leak that leaves it wet, winter {np.percentile(m['0', 'winter'][on], [10, 50, 90]).round(2).tolist()}, summer {np.percentile(m['0', 'summer'][on], [10, 50, 90]).round(2).tolist()}")
        for season in SEASONS:
            for arm, ends in base.items():
                print(f"  {season}, {arm:6} {parts(classed(m['0', season], ends), on)}")
        for k in ("seed 1", "seed 2", *map(str, range(1, len(SETTINGS)))):
            print(f"  winter, {k if 'seed' in k else SETTINGS[int(k)]}: all {parts(classed(m[k, 'winter'], base['all']), on)}; flows {parts(classed(m[k, 'winter'], base['flows']), on)}")
        for at in (0.2, 0.4):
            v = most(z["0"][:, :, 0].astype(float), at)
            print(f"  winter, wet if within {at} m: all {parts(classed(v, base['all']), on)}; flows {parts(classed(v, base['flows']), on)}")
        for arm in ("all", "flows"):
            c = classed(m["0", "winter"], base[arm])
            d = z["0"][:, :, 0].astype(float)
            at = lambda x: np.clip(np.searchsorted(LEAKS, x), 1, len(LEAKS) - 1)  # noqa: E731
            def depth(x):
                i = at(x)[:, None, None]
                lo, hi = (np.take_along_axis(d, np.broadcast_to(j, (*d.shape[:2], 1)), -1)[..., 0] for j in (i - 1, i))
                part = np.clip((np.log(x) - np.log(LEAKS[at(x) - 1])) / (np.log(LEAKS[at(x)]) - np.log(LEAKS[at(x) - 1])), 0, 1)[:, None]
                return lo + (hi - lo) * part
            moves = depth(base[arm][:, 1]) - depth(base[arm][:, 0])
            print(f"  {arm}: the range moves winter water by over 0.1 m on {100 * w[on][moves[on] > 0.1].sum() / w[on].sum():.0f} %, over 0.3 on {100 * w[on][moves[on] > 0.3].sum() / w[on].sum():.0f}")
            for i, name in enumerate(names):
                q = on & (kind == i)
                if q.any():
                    print(f"    {name:22} {100 * w[q].sum() / w[on].sum():5.1f} % of it; {parts(c, q)}; holds {100 * w[q][c[q] == 2].sum() / w[on][c[on] == 2].sum():5.1f} % of the decided; wet to {np.percentile(m['0', 'winter'][q], [10, 50, 90]).round(2).tolist()} mm a day")
        middle = {arm: np.sqrt(base[arm].prod(-1))[:, None] for arm in ("all", "flows")}
        wet = lambda k, leak: m[k, "winter"] >= leak  # noqa: E731
        for arm in ("all", "flows"):
            lo, hi, mid = base[arm][:, :1], base[arm][:, 1:], middle[arm]
            flips = {"leak, least to most": wet("0", lo) != wet("0", hi), "side flow, 0.81 to 6": wet("0", mid) != wet("3", mid), "side flow, 0.09 to 6": wet("1", mid) != wet("3", mid), "soil, 0.35 to 1 m": wet("4", mid) != wet("5", mid), "evaporation": wet("0", mid) != wet("8", mid)}
            print(f"  {arm}: % of ground whose class turns, each alone, leak else at its middle:", {k: round(100 * w[on][v[on]].sum() / w[on].sum(), 1) for k, v in flips.items()})
    print("\npoints of ground that leave the decided class if one kind's leak were known to within a factor of three, told at four middles, mm a day; then if known exactly at any")
    for zone, on in zones.items():
        for arm in ("all", "flows"):
            was = classed(m["0", "winter"], base[arm]) == 2
            for i, name in enumerate(names):
                q = on & (kind == i)
                if 100 * w[q][was[q]].sum() / w[on].sum() < 1:
                    continue
                left = {v: classed(m["0", "winter"], np.clip(np.broadcast_to(np.array([v / 3**0.5, v * 3**0.5]), base[arm].shape), base[arm][:, :1], base[arm][:, 1:])) == 2 for v in (0.5, 1, 2, 4)}
                print(f"  {zone}, {arm}, {name:22}", {k: round(100 * float(w[q][was[q] & ~v[q]].sum() / w[on].sum()), 1) for k, v in left.items()}, f"{100 * w[q][was[q]].sum() / w[on].sum():.1f}")
    scots = z["row"] < 690
    print("\nissue 117, till north of 540 km, hills and low ground: % of the ground there; called other till, of that with a fine first-named topsoil")
    for zone, on in zones.items():
        q, till = on & scots, kind == names.index("other till")
        print(f"  {zone}: {100 * w[q & till].sum() / w[q].sum():.1f}, {100 * w[q & till & z['fine']].sum() / w[q & till].sum():.1f}; all {parts(classed(m['0', 'winter'], base['all']), q)}, named {parts(classed(m['0', 'winter'], base['named']), q)}")
        ends = {"flows": base["flows"], "flows, named": np.where((till & z["fine"])[:, None], KINDS["clayey till"][1], base["flows"])}
        print("   ", {k: parts(classed(m["0", "winter"], v), q & till) for k, v in ends.items()}, "on that till")


def draw(store, path, to):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    z = np.load(path)
    d, w = z["0"][:, :, 0], z["share"]
    wet = d <= WET_M
    c = np.stack([wet[..., 1], ~wet[..., 0], wet[..., 0] & ~wet[..., 1]])  # classes, squares, parts
    for zone, on in {"hills": z["high"], "low ground": ~z["high"], "all": w > 0}.items():
        print(f"{zone}: {on.sum():,} squares; wet, free, decided {[round(100 * float((v[on].mean(-1) * w[on]).sum() / w[on].sum()), 1) for v in c]}")
    out = np.full((1230, 660), np.nan)
    out[z["row"], z["col"]] = c.mean(-1).argmax(0)
    fig, ax = plt.subplots(figsize=(6.6, 11.4))
    colours = ("#2b6ca3", "#e3c87a", "#b8433c")
    ax.imshow(out, cmap=ListedColormap(colours), vmin=-0.5, vmax=2.5, interpolation="nearest")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=v) for v in colours], CLASSES, loc="upper left", frameon=False)
    ax.set_title("Hill soil in winter: does the leak under it decide?\nCommonest class of each square's five parts; rivers' ground left out", fontsize=10, loc="left")
    ax.axis("off")
    fig.savefig(to, dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    t = time.time()
    {"window": window, "grow": grow, "score": score, "draw": draw}[sys.argv[1]](*sys.argv[2:])
    print(f"{time.time() - t:.0f} s")
