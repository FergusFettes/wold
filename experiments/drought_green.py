"""Does ground over near water stay greener in a drought? (drought_green.yaml). The wells and their levels are read from the dutch-table worktree, named by DUTCH.

uv run python experiments/drought_green.py look      # greenness alone: days, checks of the images, spread. No level
uv run python experiments/drought_green.py wells     # wells by cover, ground and depth. No greenness
uv run python experiments/drought_green.py score     # the two set together
uv run python experiments/drought_green.py after     # looks chosen with the score in sight"""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
from drought_green_get import FARM, FEWEST, ORDINARY, OUT, ROUGH, WOOD

DUTCH = Path(os.environ.get("DUTCH", Path.home() / "wkt/wold-dutch-table"))
COVER = {"farm grass": FARM, "heath and rough grass": ROUGH, "wood": WOOD}
DRY = (2018, 2022)
NEAR_M = 1.5


def green():
    """Greenness, (near infrared - red) / (near infrared + red), by well, drought's weeks and year: mean over clear days of the mean over the cells of the well's cover. Days beside it."""
    c, cells, scenes = np.load(OUT / "cover.npz"), np.load(OUT / "cells.npz"), {r["id"]: r for r in json.load(open(OUT / "scenes.json"))}
    n = len(c["id"])
    count = np.stack([np.bincount(c["owner"][c["kind"] == k], minlength=n) for k in COVER.values()], 1)
    kind = np.where(count.max(1) >= FEWEST, np.array(list(COVER.values()))[count.argmax(1)], 0)
    red, nir = cells["red"], cells["nir"]
    ok = (red > 0) & (nir > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(ok, (nir - red) / (nir + red), np.nan)
    owner, own = c["owner"][cells["point"]], c["kind"][cells["point"]]
    out, days = {}, {}
    row = [scenes[s] for s in cells["scene"]]
    for dry in DRY:
        for year in (dry, *ORDINARY):
            q = np.array([dry in r["for"] and int(r["time"][:4]) == year for r in row])
            total, many = np.full(n, np.nan), np.zeros(n, int)
            for i in np.flatnonzero(kind):
                p = (owner == i) & (own == kind[i])
                seen = v[np.ix_(q, p)]
                day = np.array([x.mean() for x in seen if np.isfinite(x).all() and len(x)])
                if len(day):
                    total[i], many[i] = day.mean(), len(day)
            out[dry, year], days[dry, year] = total, many
    return kind, out, days


def drop(kind, out, days, fewest=2):
    """Drought's greenness less the same weeks' mean of ordinary years, each drought set about the middle of its cover, and the mean of the droughts there are. One counts with `fewest` clear days in it and a day in each of two ordinary years. And greenness of ordinary years alone."""
    got, plain = [], []
    for dry in DRY:
        o = np.stack([np.where(days[dry, y] >= 1, out[dry, y], np.nan) for y in ORDINARY])
        base = np.where(np.isfinite(o).sum(0) >= 2, np.nanmean(o, 0), np.nan)
        got.append(np.where(days[dry, dry] >= fewest, out[dry, dry], np.nan) - base)
        plain.append(base)
    got = np.stack(got)
    level = np.full_like(got, np.nan)
    for k in COVER.values():
        q = kind == k
        level[:, q] = got[:, q] - np.nanmedian(got[:, q], 1, keepdims=True)
    return np.nanmean(level, 0), np.nanmean(np.where(np.isfinite(got), plain, np.nan), 0), got


def levels():
    sys.path.insert(0, str(DUTCH / "experiments"))
    import dutch_table as t

    d, seen = t.ready()
    rules = t.left_out(d)
    dry_only = rules["dry tube"] & ~np.any([v for k, v in rules.items() if k != "dry tube"], 0)
    each = np.nanmean(np.where(np.isfinite(d["seen"][..., t.SUMMER]), d["seen"][..., t.SUMMER], np.nan), -1)
    droughts = np.nanmean(each[:, [y - t.YEARS[0] for y in DRY]], 1)
    rain = (d["pr"] - d["ev"])[:, [y - t.FIRST for y in DRY]][..., 3:8].sum(-1).mean(1)  # mm, April to August of the two droughts
    ground = np.where(np.isin(d["soil"], t.CLAY), "clay", np.where(d["soil"] == "peaty", "peaty", "sand and other"))
    heavy = np.isin(d["own_texture"], ["sandy_loam", "loam", "clay_loam", "silt_loam"])
    return {"id": d["id"], "ok": d["ok"], "dry tube": dry_only, "summer": seen["summer"], "droughts": droughts, "over": np.minimum(d["over_any"], 5), "over_main": np.minimum(np.nan_to_num(d["over_main"], nan=5.0), 5), "ground": ground, "texture": np.where(ground == "peaty", "peaty", np.where(heavy, "loam", "sand")),
            "half": d["half"], "square": d["square"], "rain": rain, "foot": d["screen_bottom_m"], "soil": d["soil"]}


def rho(a, b, given=None):
    """Rank order; with `given`, what is left once the ranks of those columns are taken off by lines."""
    a, b = rankdata(a), rankdata(b)
    if given is not None:
        x = np.column_stack([np.ones(len(a)), *given])
        a, b = (v - x @ np.linalg.lstsq(x, v, rcond=None)[0] for v in (a, b))
    s = a.std() * b.std()
    return float(((a - a.mean()) * (b - b.mean())).mean() / s) if s > 0 else np.nan


def drawn(f, square, many=1000):
    """The value, and its nine-in-ten range over whole squares drawn again."""
    names, r = np.unique(square), np.random.default_rng(0)
    at = {s: np.flatnonzero(square == s) for s in names}
    v = [f(np.concatenate([at[s] for s in r.choice(names, len(names))])) for _ in range(many)]
    return (f(np.arange(len(square))), *np.nanquantile(v, (0.05, 0.95)))


def said(x, depth, half, ridge=1e-3):
    """Depth foretold by a least-squares line set on the other half of the squares."""
    out = np.full(len(depth), np.nan)
    for h in ("fit", "check"):
        a, b = half != h, half == h
        mean, sd = x[a].mean(0), np.maximum(x[a].std(0), 1e-9)
        z = np.column_stack([np.ones(len(x)), (x - mean) / sd])
        w = np.linalg.solve(z[a].T @ z[a] + ridge * np.eye(z.shape[1]), z[a].T @ np.minimum(depth[a], 4))
        out[b] = z[b] @ w
    return out


def show(v):
    return "{:+.2f} ({:+.2f} to {:+.2f})".format(*v)


def look():
    kind, out, days = green()
    cells, scenes = np.load(OUT / "cells.npz"), {r["id"]: r for r in json.load(open(OUT / "scenes.json"))}
    c = np.load(OUT / "cover.npz")
    wood = c["kind"][cells["point"]] == WOOD
    row = [scenes[s] for s in cells["scene"]]
    kinds = sorted({(r["base"] or "", str(r["taken_off"]), r["time"][:4]) for r in row})
    print("making of the image, year: scenes, middle red and near infrared over wood")
    for k in kinds:
        q = np.array([((r["base"] or "", str(r["taken_off"]), r["time"][:4])) == k for r in row])
        a, b = cells["red"][q][:, wood], cells["nir"][q][:, wood]
        print(" ", k, q.sum(), np.round(np.nanmedian(np.where(a > 0, a, np.nan)), 4), np.round(np.nanmedian(np.where(b > 0, b, np.nan)), 4))
    d, plain, each = drop(kind, out, days)
    for name, k in COVER.items():
        q = kind == k
        print(name, q.sum(), "wells;", np.isfinite(d[q]).sum(), "with days enough; days a window", {f"{a}/{b}": np.median(days[a, b][q]) for a, b in days}, "\n   ordinary greenness", np.nanpercentile(plain[q], [5, 50, 95]).round(2), "browning, 2018 then 2022", *(np.nanpercentile(e[q], [5, 25, 50, 75, 95]).round(2) for e in each), "the two droughts agree", round(rho(*each[:, q & np.isfinite(each).all(0)]), 2))


def wells():
    kind, d = np.load(OUT / "cover.npz"), levels()
    n = len(d["id"])
    count = np.stack([np.bincount(kind["owner"][kind["kind"] == k], minlength=n) for k in COVER.values()], 1)
    mine = np.where(count.max(1) >= FEWEST, np.array(list(COVER.values()))[count.argmax(1)], 0)
    for name, k in COVER.items():
        for g in ("sand and other", "peaty", "clay"):
            q = (mine == k) & d["ok"] & (d["ground"] == g)
            if q.sum():
                print(f"{name:22s} {g:15s} {q.sum():3d} wells, {len(set(d['square'][q])):2d} squares; fit {(q & (d['half'] == 'fit')).sum()}; summer depth {np.percentile(d['summer'][q], [5, 25, 50, 75, 95]).round(2)}, within {NEAR_M} m {np.mean(d['summer'][q] < NEAR_M):.2f}; loamy {np.mean(d['texture'][q] == 'loam'):.2f}; dry tubes left out {((mine == k) & d['dry tube'] & (d['ground'] == g)).sum()}")


def one(name, q, d, x, plain, depth, farm):
    """One line of the table: rank orders with depth, what is left once height and soil are given, and foretelling across halves."""
    sq, y = d["square"][q], depth[q]
    v = {"drop": -x[q], "height": d["over"][q], "ordinary": -plain[q]}
    loam, peat = (d["texture"][q] == "loam").astype(float), (d["texture"][q] == "peaty").astype(float)
    own = [v for v in (loam, peat, farm[q].astype(float)) if 0 < v.mean() < 1]
    print(f"\n{name}: {q.sum()} wells, {len(set(sq))} squares, within {NEAR_M} m {np.mean(y < NEAR_M):.2f}")
    if q.sum() < 20:
        print("   too few")
        return
    for k, a in v.items():
        print(f"   {k:10s} rank order with depth {show(drawn(lambda i: rho(a[i], y[i]), sq))}")  # noqa: B023
    given = lambda i, *more: [rankdata(v["height"][i]), *(o[i] for o in own), *(rankdata(m) for m in more)]  # noqa: E731, B023
    print(f"   drop, height and soil given    {show(drawn(lambda i: rho(v['drop'][i], y[i], given(i)), sq))}")
    print(f"   and ordinary greenness given   {show(drawn(lambda i: rho(v['drop'][i], y[i], given(i, v['ordinary'][i])), sq))}")
    print(f"   and the droughts' rain given   {rho(v['drop'], y, given(np.arange(len(y)), d['rain'][q])):+.2f}")
    soil = np.column_stack(own) if own else np.zeros((q.sum(), 1))
    arms = {"always the commoner": None, "soil": soil, "height": v["height"][:, None], "ordinary": v["ordinary"][:, None], "drop": v["drop"][:, None], "height, soil": np.column_stack([v["height"], soil]), "height, soil, drop": np.column_stack([v["height"], soil, v["drop"]])}
    right, miss = {}, {}
    for k, a in arms.items():
        if a is None:
            s = np.where(d["half"][q] == "fit", *(np.median(y[d["half"][q] == h]) if (d["half"][q] == h).any() else np.nan for h in ("check", "fit")))
        else:
            s = said(a, y, d["half"][q])
        right[k], miss[k] = ((s < NEAR_M) == (y < NEAR_M)).astype(float), np.abs(s - y)
        print(f"   {k:22s} right on within {NEAR_M} m {right[k].mean():.2f}, mean miss {miss[k].mean():.2f} m")
    a, b = "height, soil, drop", "height, soil"
    print(f"   drop adds to height and soil: right {show(drawn(lambda i: (right[a] - right[b])[i].mean(), sq))}, miss {show(drawn(lambda i: (miss[a] - miss[b])[i].mean(), sq))} m")


def score():
    kind, out, days = green()
    x, plain, _ = drop(kind, out, days)
    d = levels()
    assert (d["id"] == np.load(OUT / "cover.npz")["id"]).all()
    use, farm, grass, clay = d["ok"] & np.isfinite(x), kind == FARM, np.isin(kind, (FARM, ROUGH)), d["ground"] == "clay"
    tell = lambda name, q: one(name, use & q, d, x, plain, d["summer"], farm)  # noqa: E731
    tell("GRASS, farm and rough, no clay beneath: THE MARK", grass & ~clay)
    for name, k in COVER.items():
        tell(f"{name}, no clay beneath", (kind == k) & ~clay)
    tell("grass on sandy topsoil, no clay, no peat", grass & ~clay & (d["texture"] == "sand"))
    tell("grass over clay", grass & clay)
    tell("wood over clay", (kind == WOOD) & clay)


def after():
    kind, out, days = green()
    x, plain, each = drop(kind, out, days)
    d = levels()
    clay, grass, wood = d["ground"] == "clay", np.isin(kind, (FARM, ROUGH)), kind == WOOD
    groups = {"grass": grass & ~clay, "grass on sand": grass & ~clay & (d["texture"] == "sand"), "rough grass": (kind == ROUGH) & ~clay, "wood": wood & ~clay, "wood on sand": wood & ~clay & (d["texture"] == "sand")}

    def left(name, green_, y, ok, over):
        q = ok & np.isfinite(green_) & np.isfinite(y)
        own = [v for v in ((d["texture"][q] == "loam") * 1.0, (d["texture"][q] == "peaty") * 1.0, (kind[q] == FARM) * 1.0) if 0 < v.mean() < 1]
        a, b, h = -green_[q], y[q], over[q]
        print(f"   {name:34s} {q.sum():3d} wells: by itself {show(drawn(lambda i: rho(a[i], b[i]), d['square'][q], 400))}; height and soil given {show(drawn(lambda i: rho(a[i], b[i], [rankdata(h[i]), *(o[i] for o in own)]), d['square'][q], 400))}; height {rho(h, b):+.2f}")

    for name, g in groups.items():
        print(name)
        left("both droughts", x, d["summer"], g & d["ok"], d["over"])
        for i, y in enumerate(DRY):
            left(f"{y} alone", each[i], d["summer"], g & d["ok"], d["over"])
        left("depth in the droughts themselves", x, d["droughts"], g & d["ok"], d["over"])
        left("height over water 3 m or wider", x, d["summer"], g & d["ok"], d["over_main"])
        deep = np.where(d["dry tube"], 9.0, d["summer"])
        left("dry tubes as the deepest", x, deep, g & (d["ok"] | d["dry tube"]), d["over"])
        left("spring greenness's stand-in: ordinary", plain, d["summer"], g & d["ok"], d["over"])
        q = g & d["ok"] & np.isfinite(x)
        got = [rho(-x[q & (d["square"] != s)], d["summer"][q & (d["square"] != s)], [rankdata(d["over"][q & (d["square"] != s)])]) for s in set(d["square"][q])]
        print(f"   height given, each square left out {min(got):+.2f} to {max(got):+.2f}; spread of the drop, 5 to 95 %, {np.percentile(x[q], [5, 95]).round(3)}")
    q = grass & ~clay & d["ok"] & np.isfinite(x)
    print("grass, change less its cover's middle, and summer depth, by topsoil")
    for t in ("sand", "loam", "peaty"):
        for near in (True, False):
            r = q & (d["texture"] == t) & ((d["summer"] < NEAR_M) == near)
            if r.any():
                print(f"   {t:6s} water {'within' if near else 'below '} {NEAR_M} m: {r.sum():3d} wells, change {np.median(x[r]):+.3f}")
    r = q & (d["texture"] != "sand")
    print("rank order of topsoil (loam or peat) with greenness kept", round(rho(r[q] * 1.0, x[q]), 2), "; with depth", round(rho(r[q] * 1.0, d["summer"][q]), 2))
    for name, g in (("farm", (kind == FARM) & ~clay), ("farm over clay", (kind == FARM) & clay), ("rough over clay", (kind == ROUGH) & clay)):
        g = g & d["ok"] & np.isfinite(x)
        print(f"{name}: {g.sum()} wells, change and depth {rho(-x[g], d['summer'][g]):+.2f}, change in 2018 and 2022 {np.nanmedian(each[0][g]):+.2f} {np.nanmedian(each[1][g]):+.2f}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    globals()[sys.argv[1]]()
