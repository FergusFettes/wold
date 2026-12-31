"""Does a water table answer later where it lies deeper? (deep_late.yaml). Dutch wells and ground are read from the dutch-table worktree, named by DUTCH.

uv run python experiments/deep_late.py flow       # wold's own soil outflow at each well, kept in out/deep-late. No level
uv run python experiments/deep_late.py made       # the measure tried on made-up wells that stand where the real ones do. No level's timing
uv run python experiments/deep_late.py score      # the wells
uv run python experiments/deep_late.py after      # looks chosen with the score in sight, and the made-up wells that go with them"""

import csv
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "out" / "deep-late"
DUTCH = Path(os.environ.get("DUTCH", Path.home() / "wkt/wold-dutch-table"))
LISTS = ("dutch_table_wells.csv", "hold_from_ground_wells.csv", "standing_table_wells.csv")
PER = 6  # steps a month
STEP = 365.25 / 12 / PER  # days
MEMORY = np.array([10, 20, 35, 60, 100, 170, 300, 500, 900, 1600, 3000.0])  # days
DELAY = np.arange(-12, 61)  # steps: 61 days early to 304 late. Early ones are let in so that noise about none has a middle of none
FEWEST, FIT = 60, 0.5  # months read, share of the level's changes that the best store tells
NAMED = {"chalk": ("chalk",), "limestone": ("limestone", "oolite", "corallian"), "sandstone": ("sandstone", "greensand", "hythe", "folkestone", "sherwood"), "else": ("gravel", "crag", "lambeth", "tertiary", "deposits")}
TIGHT = ("till", "other_diamicton", "lacustrine")


def english():
    from checks.c2_4_water_table import Engine, Places, Record, Weather

    at, place = ({r["id"]: r for r in csv.DictReader(open(ROOT / f"checks/data/{n}.csv"))} for n in ("wells", "wells_place"))
    d = np.load(ROOT / "checks/data/wells.npz")
    on = np.array([at[i]["part"] == "build" for i in d["id"]])
    d = {k: d[k] if k in ("habitats", "years") or k.startswith("year_") else d[k][on] for k in d.files}
    w = d["weather"]
    p = Places([str(i) for i in d["id"]], [str(h) for h in d["habitats"]], *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")), bog=d["bog"], fen=d["fen"], rock=[str(r) for r in d["rock"]])
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
    r = Record(d["years"], *(d[f"year_{k}"][:, w].astype(float) for k in ("tas", "pr", "pet")))
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    flow = np.stack([(e.year(weather.year(y), keep=True)["months"]["recharge"][0] * p.area[..., None]).sum(1) for y in range(len(r.years))], 1)
    ids = [str(i) for i in d["id"]]
    datum = np.array([float(at[i]["datum"]) for i in ids])
    level = np.concatenate([np.full((len(ids), 1, 12), np.nan), d["level"].astype(float)], 1)
    named = [next((k for k, v in NAMED.items() if any(x in at[i]["aquifer"].lower() for x in v)), "") for i in ids]
    rock = np.array([n or r for n, r in zip(named, d["rock"].astype(str), strict=True)])
    tight = np.isin(d["cover"], TIGHT) | ((rock != d["rock"]) & np.isin(d["rock"], ("mudstone_shale", "siltstone_heterolithic", "unconsolidated_tertiary")))
    np.savez(OUT / "england.npz", id=ids, square=[at[i]["square"] for i in ids], rock=rock, tight=tight, flow=flow, pet=np.stack([weather.year(y)["pet"].reshape(len(w), 12) for y in range(len(r.years))], 1), depth=datum - np.nanmean(level, (1, 2)), level=level - datum[:, None, None], over=[float(place[i]["over_river_m"] or "nan") for i in ids])


def dutch(name):
    sys.path.insert(0, str(DUTCH / "experiments"))
    import dutch_table as t
    import dutch_table_get as g

    from wold.engine import Engine

    kept = OUT / name  # a list that worktree no longer holds: git show 8268cbe:experiments/hold_from_ground_wells.csv
    g.LIST = str(kept if kept.exists() else name)
    t.KEPT = g.KEPT = g.OUT if name == LISTS[0] else g.OUT / Path(name).stem
    d = t.load()
    on = np.ones(len(d["id"]), bool)
    p = t.places(d, on)
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass")
    flow = np.stack([(e.year({k: d[k][None, :, y] for k in ("tas", "pr", "pet")}, keep=True)["months"]["recharge"][0] * p.area[..., None]).sum(1) for y in range(t.N)], 1)
    level = np.full(flow.shape, np.nan)
    level[:, t.SEEN] = -d["seen"]
    why = t.left_out(d)
    bad = np.any([v for k, v in why.items() if k not in ("highest in July to November", "drift")], 0)
    np.savez(OUT / f"{Path(name).stem}.npz", id=d["id"], square=d["square"], rock=np.array(["Dutch " + ("clay" if s in t.CLAY else "peaty" if s == "peaty" else "sand") for s in d["soil"]]), tight=np.isin(d["soil"], t.CLAY), flow=flow, pet=d["pet"],
             depth=np.nanmean(d["seen"], (1, 2)), level=level, over=np.minimum(d["over_any"], 5), bad=bad)


def flow():
    """Each list in a process of its own."""
    OUT.mkdir(parents=True, exist_ok=True)
    runs = [subprocess.Popen([sys.executable, "-W", "ignore", __file__, "one", n]) for n in ("england", *LISTS)]
    if any(r.wait() for r in runs):
        raise SystemExit("one failed")


def stores(q):
    """What a store of each memory holds, by step, given a month's flow (months,) let in evenly; it begins at its middle."""
    x = np.repeat(q, PER) / PER
    out = []
    for m in MEMORY:
        k = np.exp(-STEP / m)
        out.append(lfilter([1.0], [1.0, -k], x, zi=[k * x.mean() / (1 - k)])[0])
    return np.array(out)


def months_of(x, delay):
    """Monthly means of steps (..., steps) that come `delay` steps late; the first value stands before the record."""
    n = x.shape[-1]
    return x[..., np.clip(np.arange(n) - delay, 0, n - 1)].reshape(*x.shape[:-1], -1, PER).mean(-1)


def fitted(q, y):
    """Of one well: delay in days, memory, share of the level's changes told, and the same share for no delay. A line in time is let in for slow pumping and slow recovery."""
    ok = np.isfinite(y)
    t = np.arange(len(y))[ok]
    base = np.column_stack([np.ones(len(t)), (t - t.mean()) / len(y)])
    hat = np.linalg.qr(base)[0]
    clean = lambda v: v - (v @ hat) @ hat.T  # noqa: E731
    yy = clean(y[ok])
    s = stores(q)
    told = np.zeros((len(MEMORY), len(DELAY)))
    for j, k in enumerate(DELAY):
        x = clean(months_of(s, k)[:, ok])
        r = x @ yy / np.sqrt((x**2).sum(1) * (yy @ yy))
        told[:, j] = np.maximum(r, 0) ** 2
    i, j = np.unravel_index(told.argmax(), told.shape)
    return DELAY[j] * STEP, MEMORY[i], told.max(), told[:, DELAY == 0].max()


def drawn_on(q, pet, y):
    """As `fitted`, with plants that may draw on the table itself: their thirst goes through the same store at once, and only the soil's outflow may wait."""
    ok = np.isfinite(y)
    t = np.arange(len(y))[ok]
    hat = np.linalg.qr(np.column_stack([np.ones(len(t)), t - t.mean()]))[0]
    clean = lambda v: v - (v @ hat) @ hat.T  # noqa: E731
    yy, s, need = clean(y[ok]), stores(q), clean(months_of(stores(pet), 0)[:, ok])
    all_ = yy @ yy
    nn, ny = (need**2).sum(1), need @ yy
    told, share = np.zeros((len(MEMORY), len(DELAY))), np.zeros((len(MEMORY), len(DELAY)))
    for j, k in enumerate(DELAY):
        x = clean(months_of(s, k)[:, ok])
        xx, xy, xn = (x**2).sum(1), x @ yy, (x * need).sum(1)
        base = np.maximum(xy, 0) ** 2 / (xx * all_)
        det = xx * nn - xn**2
        g, h = (xy * nn - ny * xn) / det, (ny * xx - xy * xn) / det
        both = (g > 0) & (h < 0)
        told[:, j] = np.where(both, (g * xy + h * ny) / all_, base)
        share[:, j] = np.where(both, -h / g, 0)
    i, j = np.unravel_index(told.argmax(), told.shape)
    return DELAY[j] * STEP, MEMORY[i], told[i, j], share[i, j]


def harmonic(q, y):
    """Days by which the level's yearly wave follows the flow's, the same months of each; -182 to 183."""
    ok = np.isfinite(y)
    t = np.arange(len(y))[ok]
    a = np.column_stack([np.ones(len(t)), t / len(y), np.cos(2 * np.pi * t / 12), np.sin(2 * np.pi * t / 12)])
    phase = [np.arctan2(*np.linalg.lstsq(a, v[ok], rcond=None)[0][[3, 2]]) for v in (q, y)]
    return ((phase[1] - phase[0] + np.pi) % (2 * np.pi) - np.pi) * 365.25 / (2 * np.pi)


def load():
    """All wells that can be read: England's build part and the opened Dutch wells."""
    got = [dict(np.load(OUT / f"{Path(n).stem}.npz")) for n in ("england", *LISTS)]
    rows = []
    for g in got:
        bad = g.get("bad", np.zeros(len(g["id"]), bool))
        for i in np.flatnonzero(~bad):
            y = g["level"][i].ravel()
            if np.isfinite(y).sum() >= FEWEST and np.isfinite(g["over"][i]):
                rows.append({"id": g["id"][i], "square": str(g["square"][i]), "rock": str(g["rock"][i]), "tight": bool(g["tight"][i]), "q": g["flow"][i].ravel(), "pet": g["pet"][i].ravel(), "y": y, "depth": g["depth"][i], "over": max(g["over"][i], 0.0)})
    return rows


def groups(rows):
    """Free ground by rock, and ground under a tight cover apart."""
    rock, tight = np.array([r["rock"] for r in rows]), np.array([r["tight"] for r in rows])
    main = {k: (rock == k) & ~tight for k in ("chalk", "limestone", "sandstone", "Dutch sand", "Dutch peaty")}
    return main | {"young sands, no aquifer named": (rock == "unconsolidated_tertiary") & ~tight, "chalk under tight cover": (rock == "chalk") & tight, "sandstone under tight cover": (rock == "sandstone") & tight, "Dutch clay": (rock == "Dutch clay")}


def line(x, y):
    """Weights of the line of least mean absolute miss, by reweighting."""
    w = np.ones(len(y))
    for _ in range(40):
        a = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(np.abs(y - x @ a), 1.0))
    return a


def slope(late, depth, over, square, many=400):
    """Days later for each metre deeper, height over the river given; and its nine-in-ten range over squares drawn again."""
    x = np.column_stack([np.ones(len(late)), depth, over]) if over is not None else np.column_stack([np.ones(len(late)), depth])
    names, r = np.unique(square), np.random.default_rng(0)
    at = {s: np.flatnonzero(square == s) for s in names}
    v = []
    for _ in range(many):
        i = np.concatenate([at[s] for s in r.choice(names, len(names))])
        v.append(line(x[i], late[i])[1])
    return (line(x, late)[1], *np.quantile(v, (0.05, 0.95)))


def table(rows, y=None, many=400, only=None, fit=None, f=None):
    """By group: the wells kept, their delay, its slope with depth, and how many answer later than one store can."""
    if f is None:
        f = np.array([(*(fit or (lambda r, v: fitted(r["q"], v)))(r, r["y"] if y is None else y[i]), harmonic(r["q"], r["y"] if y is None else y[i])) for i, r in enumerate(rows)])
    depth, over, square = (np.array([r[k] for r in rows]) for k in ("depth", "over", "square"))
    out = {}
    for name, g in groups(rows).items():
        q = g & (f[:, 2] >= FIT)
        if q.sum() < 12 or (only and name not in only):
            continue
        out[name] = {"wells": int(g.sum()), "kept": int(q.sum()), "squares": len(set(square[q])), "depth": np.percentile(depth[q], [5, 50, 95]), "delay": np.percentile(f[q, 0], [25, 50, 75]), "memory": np.median(f[q, 1]), "slope": slope(f[q, 0], depth[q], over[q], square[q], many),
                     "alone": slope(f[q, 0], depth[q], None, square[q], many), "wave": np.percentile(f[q, 4], [25, 50, 75]), "past": float(np.mean(f[q, 4] > 100)), "wave slope": slope(f[q, 4], depth[q], over[q], square[q], many)}
    return out, f


def noisy(rng, x, seen, share):
    """The made level with noise that lasts some three months, `share` of all its changes, in the months really read."""
    e = lfilter([1.0], [1.0, -0.7], rng.normal(size=len(x) + 50))[50:]
    return np.where(seen, x + e / e.std() * x.std() * np.sqrt(share / (1 - share)), np.nan)


def slab(q, memory, place):
    """Water under even rain in a slab between a river and its divide; `place` 0 at the river, 1 at the divide. A sum of stores, the slowest with `memory`."""
    x = np.repeat(q, PER) / PER
    out = np.zeros(len(x))
    for n in range(1, 16, 2):
        k = np.exp(-STEP * n**2 / memory)
        out += np.sin(n * np.pi / 2 * place) / n * lfilter([1.0], [1.0, -k], x, zi=[k * x.mean() / (1 - k)])[0]
    return out


def world(rows, kind, rate, seed, share=0.25):  # `share` one for all or by well
    """Made-up levels at the real places and months. Memory grows with height over the river, 60 days at the foot to three years, times luck."""
    rng = np.random.default_rng(seed)
    out = []
    for r, much in zip(rows, np.broadcast_to(share, len(rows)), strict=True):
        memory = np.clip(60 * np.exp(rng.normal(0, 0.7)) * (1 + r["over"] / 5), 15, 1500)
        q = r["q"]
        if kind == "slab":
            s = slab(q, memory, rng.uniform(0.1, 1))
        elif kind == "soil":  # the ground's own soil lets water out a month later or sooner than wold's
            s = slab(np.maximum(0.5 * q + 0.5 * np.roll(q, rng.integers(-1, 2)), 0), memory, 1.0)
        elif kind == "late soil":  # and here half of it a month later everywhere
            s = slab(0.5 * q + 0.5 * np.roll(q, 1), memory, 1.0)
        else:
            s = slab(q, memory, 1.0)
        late = rate * r["depth"] / STEP
        if kind == "spread" and late > 1:  # the delay is itself eight stores in a row
            k = np.exp(-8 / late)
            for _ in range(8):
                s = lfilter([1 - k], [1.0, -k], s, zi=[k * s[0]])[0]
        else:
            s = months_of(s, int(round(late))).repeat(PER)
        if kind == "drawn":  # plants drink from the table itself, less by a factor of e for each half metre deeper
            s = s - np.exp(-max(r["depth"], 0) / 0.5) * slab(r["pet"], memory, 1.0)
        out.append(noisy(rng, s.reshape(-1, PER).mean(1), np.isfinite(r["y"]), much))
    return out


def show(v):
    return "{:+.2f} ({:+.2f} to {:+.2f})".format(*v)


def tell(name, t):
    for k, v in t.items():
        print(f"{name:26s} {k:30s} {v['kept']:3d} of {v['wells']:3d} wells, {v['squares']:2d} sq, depth {v['depth'].round(1)}; delay {v['delay'].round()} d, memory {v['memory']:.0f}; days a metre {show(v['slope'])}, height not given {show(v['alone'])}; yearly wave {v['wave'].round()} d late, past 100 d {v['past']:.2f}, a metre {show(v['wave slope'])}", flush=True)


def made_one(kind, rate, share):
    rows = load()
    tell(f"{kind} {rate} d/m noise {share}", table(rows, world(rows, kind, float(rate), 1, float(share)), 200, ("chalk", "limestone", "sandstone", "Dutch sand", "Dutch peaty"))[0])


def made():
    """Four at a time."""
    jobs = [("slab", 0, 0.25), ("soil", 0, 0.25), ("slab", 0, 0.45), ("divide", 0.5, 0.25), ("divide", 2, 0.25), ("spread", 0.5, 0.25), ("spread", 2, 0.25), ("divide", 20, 0.25), ("late soil", 0, 0.25), ("divide", 0.25, 0.25), ("divide", 1, 0.45), ("divide", 5, 0.45)]
    for k in range(0, len(jobs), 4):
        runs = [subprocess.Popen([sys.executable, "-W", "ignore", __file__, "made_one", *map(str, j)], stdout=subprocess.PIPE, text=True) for j in jobs[k : k + 4]]
        for r in runs:
            print(r.communicate()[0], flush=True)


def score():
    rows = load()
    t, f = table(rows)
    tell("wells", t)
    np.savez(OUT / "fits.npz", id=[r["id"] for r in rows], fit=f)


def after_one(what, rate="0"):
    rows = load()
    if what == "found":  # delays planted at the wells the score kept, each with the noise its own level showed
        f = np.load(OUT / "fits.npz")["fit"]
        got = groups(rows)
        for name, least in (("chalk", FIT), ("sandstone", FIT), ("limestone", 0.3), ("Dutch sand", FIT)):
            on = np.flatnonzero(got[name] & (f[:, 2] >= least))
            mine = [rows[i] for i in on]
            depth, over, square = (np.array([r[k] for r in mine]) for k in ("depth", "over", "square"))
            for seed in (1, 2, 3):
                y = world(mine, "divide", float(rate), seed, np.clip(1 - f[on, 2], 0.05, 0.7))
                late = np.array([fitted(r["q"], v)[0] for r, v in zip(mine, y, strict=True)])
                print(f"{name:12s} {len(on):3d} wells, planted {rate}: {show(slope(late, depth, over, square, 200))}; later than 91 d {np.mean(late > 91):.2f}")
        return
    if what == "late":
        f = np.load(OUT / "fits.npz")["fit"]
        for name, g in groups(rows).items():
            q = np.flatnonzero(g & (f[:, 2] >= FIT))
            z = q[f[q, 0] > 91]
            print(f"{name}: {len(z)} of {len(q)} wells wait over 91 d;", [(rows[i]["square"], round(float(rows[i]["depth"]), 1), round(f[i, 0]), round(f[i, 1]), round(f[i, 2], 2), round(f[i, 3], 2)) for i in z], "square, depth, delay, memory, told, told with none")
        return
    keys = ("chalk", "sandstone", "limestone", "Dutch sand", "Dutch peaty")
    draw = lambda r, v: drawn_on(r["q"], r["pet"], v)  # noqa: E731
    if what == "planted":
        for rate in (0.0, 2.0, 5.0):
            y = world(rows, "drawn", rate, 2, 0.3)
            tell(f"drawn on, {rate} d/m", table(rows, y, 200, ("chalk", "Dutch sand"))[0])
            tell(f"  draw let in, {rate} d/m", table(rows, y, 200, ("chalk", "Dutch sand"), draw)[0])
        return
    if what == "draw":
        t, f = table(rows, only=keys, fit=draw)
        tell("draw let in", t)
        np.savez(OUT / "fits_draw.npz", fit=f)
        return
    depth, over, square = (np.array([r[k] for r in rows]) for k in ("depth", "over", "square"))
    f = np.array([fitted(r["q"], r["y"]) for r in rows])
    for name, g in groups(rows).items():
        print(f"{name}: share told, 5 to 95 % {np.percentile(f[g, 2], [5, 25, 50, 75, 95]).round(2)}")
        for least in (0.3, 0.5, 0.7):
            q = g & (f[:, 2] >= least)
            if q.sum() >= 12:
                print(f"   told {least} or more: {q.sum():3d} wells, days a metre {show(slope(f[q, 0], depth[q], over[q], square[q]))}; at the ends of the delays {np.mean((f[q, 0] < -58) | (f[q, 0] > 300)):.2f}")
        q = g & (f[:, 2] >= FIT)
        for a, b in ((-9, 0.75), (0.75, 1.25), (1.25, 2), (2, 5), (5, 20), (20, 40), (40, 200)):
            z = q & (depth >= a) & (depth < b)
            if z.sum() >= 5:
                print(f"   {a} to {b} m: {z.sum():3d} wells, delay {np.percentile(f[z, 0], [25, 50, 75]).round()} d, memory {np.median(f[z, 1]):.0f}")
        z = q & (depth > 5)
        if z.sum() >= 12:
            print(f"   deeper than 5 m: {z.sum():3d} wells, days a metre {show(slope(f[z, 0], depth[z], over[z], square[z]))}")


def after():
    jobs = [["planted"], ["draw"], ["looks"], ["late"], *(["found", v] for v in ("0", "0.5", "2", "5"))]
    for k in range(0, len(jobs), 4):
        runs = [subprocess.Popen([sys.executable, "-W", "ignore", __file__, "after_one", *w], stdout=subprocess.PIPE, text=True) for w in jobs[k : k + 4]]
        for r in runs:
            print(r.communicate()[0], flush=True)


def one(name):
    english() if name == "england" else dutch(name)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    globals()[sys.argv[1]](*sys.argv[2:])
