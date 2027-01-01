"""What holds a peaty top under 40 cm where the soil below drains? (thin_top.yaml). Grows nothing.

By SCRIPT=thin_top.py, as bases_mark.py, then WHAT LAND (leak/2's land.npz, its soils.npz beside it):
terms  wold's own law at 10 to 80 cm of peat on Welsh fifths of this kind, from the saved ends of two draws
rest   how much of the same ground wold leaves with 10 to 40 cm of peat (added after the first two had run)
who    why Wales would lose most, and what Scotland and England lose by each thing a process could act through
Soil data (c) Cranfield University (LandIS), Open Licence, and James Hutton Institute, OGL v3; only for looking."""

import contextlib
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import peat_part

ROOT = Path(__file__).parents[1]
DRAWS, LIKE, CURE = ("d0031", "d0083"), ("spare", "summer", "warm", "slope"), 0.38
AT = np.array([0.1, 0.2, 0.4, 0.8])


def setting(paths, land):
    sys.path.insert(0, paths[0])
    import whole_sample as ws

    s, g, n = ws.setting(*paths[1:7])[1:4]
    z = dict(np.load(land))
    where = {v: i for i, v in enumerate(zip(z["row"], z["col"], strict=True))}
    at = np.array([where.get(tuple(v), -1) for v in s.g.at])
    on = s.known & (at >= 0)
    peat_part.only_building(*s.g.at[on].T)
    share = np.load(land.replace("land", "soils"))["share"][at].astype(float)
    like = {k: z[k][at].astype(float) for k in LIKE}
    on &= like["spare"] >= 400
    runs = {d: [np.load(ROOT / f"out/leak-rivals/clay/full-{d}.loam-{k}.npz") for k in range(3)] for d in DRAWS}
    return s, g, n, on, share, like, z["block"][at], runs


@contextlib.contextmanager
def law(u):
    """The growth law under one draw, as whole_range.one sets it."""
    import reading
    import whole_range as wr

    from wold.history import peat

    w = {k: float(v) for k, v in wr.values(u).items()}
    moss = peat.PLANTS[0][0] * w["moss_level"]
    whole = moss + peat.PLANTS[1][0]
    with contextlib.ExitStack() as held:
        for a, b in {"DENSITY": w["density"], "OXIC": w["air_rot"], "BOG_ROOTS": tuple(x / whole for x in peat.BOG_ROOTS), "PLANTS": ((moss / whole, w["moss_rot"], peat.PLANTS[0][2]), (peat.PLANTS[1][0] / whole, w["other_rot"], w["other_warmth"]))}.items():
            held.enter_context(patch.object(peat, a, b))
        held.enter_context(reading.cores_law(w["moss_slope"]))
        made = peat.made
        held.enter_context(patch.object(peat, "made", lambda t: made(t) * whole))
        yield w, partial(peat.thicken, rot=w["old_rot"])


def terms(paths, land):
    s, g, n, on, share, like, _, runs = setting(paths, land)
    from wold.history import peat

    drains = share[:, 1:3].sum(1) / np.maximum(1 - share[:, 0], 0.01)
    kind = on & s.wales & (drains >= 0.5) & (share[:, 0] < 0.05)
    mid = lambda v: "{:.3g} ({:.3g} to {:.3g})".format(*np.quantile(v, (0.5, 0.25, 0.75)))  # noqa: E731
    for d in DRAWS:
        deep, start, water = (np.stack([r[k][n] for r in runs[d]]) for k in ("deep", "start", "season"))
        i, k = np.nonzero(kind[:, None] & g["there"][n] & (deep >= 0.4).all(0))
        every = (kind[:, None] & g["there"][n]).sum()
        j = n[i] if np.asarray(n).dtype != bool else np.flatnonzero(n)[i]
        tas, pr, sun = (g[a][j].astype(float) for a in ("tas", "pr", "sun"))
        year, way, tan = tas.mean(1), g["way"][j, k], g["tan"][j, k]
        h1, t0 = deep.mean(0)[i, k], start.mean(0)[i, k]
        with law(np.load(Path(paths[9]) / f"{d}.npz")["u"]) as (w, grow):
            spare = (pr.sum(1) * (1 + (w["rain"] - 1) * np.clip(g["elevation"][j] / 300, 0, 1)) - w["thirst_bog"] * sun.sum(1)) / 365.25
            side = 1000 * w["side_under"] * w["depth"] * (tan / (2 * way) + np.pi**2 * w["depth"] / (16 * way**2))
            print(f"{d}: {kind.sum()} squares, {every} fifths, deep bog on {len(i)}; degrees {mid(np.degrees(np.arctan(g['slope'][j, k])))}; year's warmth {mid(year)}; 10 cm passed for good {mid(t0)} years ago; today {mid(h1)} m, water {mid(100 * water.mean(0)[i, k])} cm down in the growing season")
            print(f"  water to lose, mm a day: {mid(spare)}; the soil below would take {w['leak']:.2f} straight down and {mid(side)} downhill")
            step = lambda h, wet, empty, years=1: grow(np.full(len(j), h)[None] if np.isscalar(h) else h[None], np.broadcast_to(wet, len(j))[None], year, years, months=tas, exposed=np.broadcast_to(empty, len(j))[None]).reshape(-1)  # noqa: E731
            wash = w["washed"] / w["density"]
            lo, hi = np.zeros(len(j)), np.full(len(j), 0.6)
            for _ in range(30):
                m = (lo + hi) / 2
                h = np.full(len(j), 0.1)
                for _ in range(40):
                    h = np.maximum(step(h, m, 0.0, t0 / 40) - wash / 1000 * t0 / 40, 0)
                lo, hi = np.where(h > h1, m, lo), np.where(h > h1, hi, m)
            print(f"  one steady water depth joining both ends: {mid(100 * m)} cm")
            h, past = np.full(len(j), 0.1), {0.2: np.full(len(j), np.nan), 0.4: np.full(len(j), np.nan)}
            for a in range(0, 11_600, 50):
                h = np.maximum(step(h, m, 0.0, 50) - wash / 20, 0)
                for c, v in past.items():
                    v[np.isnan(v) & (h >= c)] = a + 50
            print("  years from 10 cm: to 20 cm", mid(past[0.2]), "; to 40 cm", mid(past[0.4]))
            gain = 1000 * step(0.0, m, 0.0)
            warm = peat.warmth(year)
            for c in AT:
                wet, air = 1000 * c * w["old_rot"] * warm, 1000 * c * (w["air_rot"] - w["old_rot"]) * warm
                foot = float(peat.passes(c, w["thin_days"], w["deep_days"]))
                stop = (gain - wet - wash) / air
                lo, hi = np.zeros(len(j)), np.full(len(j), 2.0)
                for _ in range(30):
                    x = (lo + hi) / 2
                    up = 1000 * step(0.0, x, 0.0) > wet + wash
                    lo, hi = np.where(up, x, lo), np.where(up, hi, x)
                print(f"  {100 * c:.0f} cm: gains {mid(gain)} mm a year, rots {mid(wet)}, washes {wash:.3f}; foot lets down {foot:.2f} mm a day at most, {mid(100 * np.minimum(foot, w['leak'] + side) / spare)} % of the water to lose; growth stops if empty {mid(100 * stop)} % of months, or with water {mid(100 * x)} cm down")
            for c in (0.1, 0.2, 0.3, 0.4):
                print(f"  to rest at {100 * c:.0f} cm old peat must rot {mid((gain - wash) / (1000 * c * w['old_rot'] * warm))} times as fast as it does under water")
    for leak in (0.7, 1.2, 2.4, 4.8):
        z = np.load(Path(paths[0]).parent / f"out/reading-R2-{leak}.npz")
        deep, empty = z["deep"][n], 100 * z["empty"][n]
        q = kind[:, None] & g["there"][n]
        bog = q & (deep >= 0.4)
        print(f"one leak of {leak} mm a day, same squares: deep bog on {100 * bog.sum() / q.sum():.0f} % of fifths; months with an empty layer there {mid(empty[bog]) if bog.sum() > 9 else 'too few'} %, where wold has under 10 cm {mid(empty[q & (deep < 0.1)]) if (q & (deep < 0.1)).sum() > 9 else 'too few'} %")


def rest(paths, land):
    s, g, n, on, share, like, _, runs = setting(paths, land)
    drains = share[:, 1:3].sum(1) / np.maximum(1 - share[:, 0], 0.01)
    kind = on & (drains >= 0.5) & (share[:, 0] < 0.05)
    of = {d: [r["deep"][n] for r in runs[d]] for d in DRAWS} | {f"one leak of {k}": [np.load(Path(paths[0]).parent / f"out/reading-R2-{k}.npz")["deep"][n]] for k in (0.7, 1.2, 2.4, 4.8)}
    for name, who_ in (("Wales", s.wales), ("England", s.england), ("Scotland", s.scots)):
        q = (kind & who_)[:, None] & g["there"][n]
        for d, v in of.items():
            h = np.concatenate([a[q] for a in v])
            print(f"{name}, {(kind & who_).sum()} squares, {d}: under 10 cm {100 * (h < 0.1).mean():.0f} %, 10 to 40 cm {100 * ((h >= 0.1) & (h < 0.4)).mean():.0f}, 40 cm or more {100 * (h >= 0.4).mean():.0f}")


def foretold(x, y, weight, block):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    guess = np.zeros(len(y))
    for a, b in GroupKFold(10).split(x, groups=block):
        guess[b] = HistGradientBoostingRegressor(max_iter=80, learning_rate=0.08, max_leaf_nodes=8, min_samples_leaf=30, random_state=0).fit(x[a], y[a], sample_weight=weight[a]).predict(x[b])
    return guess


def who(paths, land):
    s, g, n, on, share, like, block, runs = setting(paths, land)
    nations = {"Wales": s.wales, "England": s.england, "Scotland": s.scots}
    bare, drains = 1 - share[:, 0], share[:, 1:3].sum(1)
    steep, there = g["slope"][n], g["there"][n]
    for d in DRAWS:
        cut = np.where(s.scots, 0.5, 0.4)[:, None]
        fifth = np.mean([r["deep"][n] >= cut for r in runs[d]], 0) * s.free[:, None] / 5
        grown = fifth.sum(1)
        over = np.maximum(grown - share[:, 0], 0)
        print(d)
        for name, who_ in nations.items():
            q = on & who_
            a = (over * drains / np.maximum(bare, 0.01))[q].mean()
            print(f"  {name}: {q.sum()} squares; wold's bog {100 * grown[q].mean():.1f} points, mapped peat {100 * share[q, 0].mean():.1f}, off mapped peat {100 * over[q].mean():.1f} = {100 * over[q].sum() / grown[q].sum():.0f} % of its bog; bare ground that drains, plain {100 * drains[q].sum() / bare[q].sum():.0f} %, where that bog lies {100 * a / over[q].mean():.0f} %; so {100 * a:.1f} points, {100 * a / grown[q].mean():.0f} % of its bog; slope of its bog {np.degrees(np.arctan(np.average(steep[q], weights=fifth[q] + 1e-12))):.1f} degrees, July {np.average(like['warm'][q], weights=grown[q]):.1f}, water {np.average(like['spare'][q], weights=grown[q]):.0f} mm")
        x = np.column_stack([like[k] for k in LIKE])
        y, w = over / np.maximum(grown, 1e-9), np.where(on, grown, 0)
        f = np.flatnonzero(on)
        height = g["elevation"][n].astype(float)
        orders = {"steepest fifths": np.where(there, steep, -1.0), "driest summer": -like["summer"][:, None] * np.ones(5), "warmest July": like["warm"][:, None] * np.ones(5), "least water to spare": -like["spare"][:, None] * np.ones(5)}
        for text, cols in (("learned, four things", x), ("learned, and height", np.column_stack([x, height]))):
            v = np.full(len(on), -np.inf)
            v[f] = foretold(cols[f], y[f], w[f] + 1e-6, block[f])
            orders[text] = v[:, None] * np.ones(5)
        v = np.full(len(on), -np.inf)
        v[f] = (share[:, 0] < 0.05)[f] * 1.0 + drains[f]
        orders["told by the soil map itself, by square"] = v[:, None] * np.ones(5)
        for text, v in orders.items():
            a = on & s.wales
            wa, va = fifth[a].ravel(), v[a].ravel()
            o = np.argsort(-va, kind="stable")
            at = va[o][np.searchsorted(np.cumsum(wa[o]) / wa.sum(), CURE)]
            lost = {k: 100 * (fifth[on & q] * (v[on & q] >= at)).sum() / fifth[on & q].sum() for k, q in nations.items()}
            wrong = {k: 100 * (np.minimum(grown, share[:, 0])[on & q] * ((fifth * (v >= at)).sum(1) / np.maximum(grown, 1e-9))[on & q]).sum() / np.minimum(grown, share[:, 0])[on & q].sum() for k, q in nations.items()}
            ok = lost["Scotland"] <= 19 and lost["England"] <= 25
            print(f"  {text}: Wales loses {lost['Wales']:.0f} %, England {lost['England']:.0f}, Scotland {lost['Scotland']:.0f}; of bog wold has right, {wrong['Wales']:.0f}, {wrong['England']:.0f}, {wrong['Scotland']:.0f} %; {'passes' if ok else 'fails'}")


if __name__ == "__main__":
    paths, (what, land) = sys.argv[1:11], sys.argv[11:13]
    {"terms": terms, "rest": rest, "who": who}[what](paths, land)
