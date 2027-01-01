"""How much deep peat have England's wet hills, and does any order of thin_top.py's `who` pass once that is England's bar? (summer_bar.yaml). Grows nothing.

By SCRIPT=summer_bar.py, as bases_mark.py, then LANDIS LAND (leak/2's land.npz, its peat.npz and soils.npz beside it).
Soil data (c) Cranfield University (LandIS), Open Licence, and James Hutton Institute, OGL v3; only for looking."""

import contextlib
import io
import re
import sys

import hill_peat
import numpy as np
import thin_top as tt
import wales_alone as wa
from wet_clay import group, mapped, table


def units(landis):
    sub = {r["SERIES"]: group(r["SUBGROUP"]) for r in table(landis, "SOILSERIES")}
    part = {}
    for r in table(landis, "NATMAPassociations"):
        a, b = part.get(r["MUSID"], (0, 0))
        part[r["MUSID"]] = a + r["SERIES_PC"] * (sub.get(r["SERIES"]) == 0), b + r["SERIES_PC"]
    return {k: a / max(b, 1) for k, (a, b) in part.items()}


def boxes(landis, x, y, half):
    import shapely

    return mapped(landis, shapely.box(x - half, y - half, x + half, y + half))


def holes(z, landis, name):
    """Places of holes on England's hill squares, whether 40 cm of peat is told, whether a peat soil is named."""
    at = {(a, b): i for i, (a, b) in enumerate(zip(z["row"], z["col"], strict=True))}
    key = "AUGERID" if name == "AUGER" else "NSI_ID"
    top, foot = ("UPPER_DEPTH", "LOWER_DEPTH") if name == "AUGER" else ("UPPERDEPTH", "LOWERDEPTH")
    peat, out = {}, []
    for r in hill_peat.rows(landis, f"{name}profile", "build"):
        if "peat" in (r["TEXTURE"] or "").lower():
            peat[r[key]] = peat.get(r[key], 0) + r[foot] - r[top]
    for r in hill_peat.rows(landis, f"{name}site", "build"):
        if r["EASTING"] and r["NORTHING"]:
            i = at.get(tuple(int(v) for v in hill_peat.squares(float(r["EASTING"]), float(r["NORTHING"]))))
            if i is not None and z["nation"][i] == "England":
                named = str(r.get("SUBGROUP") or "").strip()
                out.append((float(r["EASTING"]), float(r["NORTHING"]), i, peat.get(r[key], 0) >= 40, named.startswith("10")))
    return np.array(out, float)


def factor(z, landis, wet, peaty):
    rng, on = np.random.default_rng(1801), (z["spare"] >= 1000) == wet
    hills = np.flatnonzero((z["nation"] == "England") & on)
    area = {}
    for q in boxes(landis, z["col"][hills] * 1000.0 + 500, (1229 - z["row"][hills]) * 1000.0 + 500, 500):
        for u, a in q.items():
            area[u] = area.get(u, 0) + a
    whole = sum(area.values())
    got = {}
    for name in ("NSI", "AUGER"):
        h = holes(z, landis, name)
        h = h[on[h[:, 2].astype(int)]]
        near = boxes(landis, h[:, 0], h[:, 1], 150)
        map_ = np.array([sum(peaty.get(u, 0) * a for u, a in q.items()) / max(sum(q.values()), 1e-9) for q in near])
        main, one = np.array([max(q, key=q.get) if q else "" for q in near]), np.array([len(q) == 1 for q in near])
        block = (h[:, 0] // 20000) * 1000 + h[:, 1] // 20000
        told, either = h[:, 3] > 0, (h[:, 3] > 0) | (h[:, 4] > 0)

        def over(q, v):
            return v[q].sum() / max(map_[q].sum(), 1e-9)

        def weighed(q, v):
            f, a, b = over(q, v), 0, 0
            for u, w in area.items():
                k = q[main[q] == u]
                s = peaty.get(u, 0)
                a, b = a + w * (v[k].sum() + 2 * min(f * s, 1)) / (len(k) + 2), b + w * s
            return a / b

        q = np.arange(len(h))
        if name == "NSI":
            ways = {"as dug": lambda q: over(q, told)}
            first = ways["as dug"]
        else:
            ways = {"by depth": lambda q: over(q, told), "depth or name": lambda q: over(q, either), "weighed by unit": lambda q: weighed(q, either), "one unit near": lambda q: over(q[one[q]], either), "more than one": lambda q: over(q[~one[q]], either)}
            first = ways["depth or name"]
        if name == "AUGER":  # a way for which the soil map foretells under one hole tells nothing (added after the first run)
            ways = {k: v for k, v in ways.items() if not (k == "one unit near" and map_[one].sum() < 1 or k == "more than one" and map_[~one].sum() < 1)}
        f = {k: v(q) for k, v in ways.items()}
        again = np.log([max(first(wa.drawn(block, q, rng)), 0.02) for _ in range(500)])
        deep = (told if name == "NSI" else either).sum()
        err, lo, hi = max(again.std(), 1 / np.sqrt(max(deep, 1))), min(f.values()), max(f.values())
        lean = np.log(hi / lo) / 3.29
        mostly = np.array([peaty.get(u, 0) >= 0.5 for u in main])
        ground = sum(a for u, a in area.items() if peaty.get(u, 0) >= 0.5) / whole
        print(f"  {name}: {len(h)} holes, {int(told.sum())} with 40 cm told, {int(either.sum())} with that or a peat soil named, soil map foretells {map_.sum():.1f}; F " + ", ".join(f"{k} {v:.2f}" for k, v in f.items()) + f"; middle {np.sqrt(lo * hi):.2f}, error x{np.exp(np.hypot(err, lean)):.2f}")
        print(f"    on units mostly peat: {100 * mostly.mean():.0f} % of holes, {100 * ground:.0f} % of ground, deep there {100 * either[mostly].mean() if mostly.any() else np.nan:.0f} %, by the map {100 * map_[mostly].mean() if mostly.any() else np.nan:.0f}; off them deep {100 * either[~mostly].mean():.1f} %, by the map {100 * map_[~mostly].mean():.1f}; soil map at the holes {100 * map_.mean():.0f} %, over the hills {100 * sum(peaty.get(u, 0) * a for u, a in area.items()) / whole:.0f} %")
        got[name] = np.log(lo * hi) / 2, np.hypot(err, lean)
    m, e = np.array(list(got.values())).T
    w = e**-2 / (e**-2).sum()
    mid, err = (w * m).sum(), (e**-2).sum() ** -0.5
    low, high = np.exp(mid - 1.645 * err), np.exp(mid + 1.645 * err)
    print(f"  together F {np.exp(mid):.2f} ({low:.2f} to {high:.2f}); high taken {max(high, 1):.2f}; weight of the pits {w[0]:.2f}")
    return low, np.exp(mid), max(high, 1.0)


def main(*a):
    paths, (landis, land) = a[:10], a[10:12]
    z, peaty = wa.ground(land, paths[4]), units(landis)
    f = {}
    for wet in (True, False):
        print("England's hills over 1,000 mm to spare" if wet else "England's hills, 400 to 1,000 mm")
        f[wet] = factor(z, landis, wet, peaty)
    s, g, n, on, share, like, block, runs = tt.setting(paths, land)
    e = on & s.england
    wet = like["spare"] >= 1000
    truth = [100 * (share[:, 0] * np.where(wet, f[True][j], f[False][j]))[e].mean() for j in range(3)]
    for text, q in (("all 400 mm up", e), ("over 1,000 mm", e & wet)):
        v = [100 * (share[:, 0] * np.where(wet, f[True][j], f[False][j]))[q].mean() for j in range(3)]
        print(f"{text}: {q.sum()} squares; soil map {100 * share[q, 0].mean():.1f} %, England's map {100 * s.deep[q].mean():.1f}; true share low {v[0]:.1f}, middle {v[1]:.1f}, high {v[2]:.1f}")
    with contextlib.redirect_stdout(io.StringIO()) as said:
        tt.who(paths, land)
    passed = {}
    for line in said.getvalue().splitlines():
        if line in tt.DRAWS:
            cut = np.where(s.scots, 0.5, 0.4)[:, None]
            grown = 100 * (np.mean([r["deep"][n] >= cut for r in runs[line]], 0) * s.free[:, None] / 5).sum(1)
            bars = [100 * (grown[e].mean() - t) / grown[e].mean() for t in truth]
            print(f"{line}: wold has {grown[e].mean():.1f} points in England; it may lose {bars[0]:.0f} % at the low, {bars[1]:.0f} at the middle, {bars[2]:.0f} at the high")
        elif m := re.match(r"  (.+): Wales loses (\d+) %, England (\d+), Scotland (\d+)", line):
            name, en, sc = m[1], int(m[3]), int(m[4])
            ok = [sc <= 19 and en <= b for b in bars]
            passed.setdefault(name, []).append(ok)
            print(f"  {name}: England loses {en} %, Scotland {sc}; low {'passes' if ok[0] else 'fails'}, middle {'passes' if ok[1] else 'fails'}, high {'passes' if ok[2] else 'fails'}")
    for name, v in passed.items():
        print(f"{name}: {'passes' if all(x[1] for x in v) else 'fails'}{', firm' if all(x[2] for x in v) else ''}")
    z = like | {"block": block}
    three, sc, w = ("spare", "summer", "slope"), on & s.scots, on & s.wales
    q, t = np.flatnonzero(w), np.flatnonzero(sc)
    rng, gaps = np.random.default_rng(1802), []
    for k in range(101):
        a_, b_ = (q, t) if not k else (wa.drawn(block, q, rng), wa.drawn(block, t, rng))
        gaps.append((like["warm"][a_] - wa.taught(z, like["warm"], b_, a_, three)).mean())
    print(f"July: Wales {like['warm'][w].mean():.1f}, Scotland {like['warm'][sc].mean():.1f}; Wales over like Scottish ground by water, summer and slope {gaps[0]:+.2f} ({np.quantile(gaps[1:], 0.05):+.2f} to {np.quantile(gaps[1:], 0.95):+.2f}) degrees")
    print("Wales beside Scotland at like water, summer, slope and July:")
    print("  soil map:", wa.share(z, 100 * share[:, 0], w, sc))
    for d in tt.DRAWS:
        cut = np.where(s.scots, 0.5, 0.4)[:, None]
        grown = 100 * (np.mean([r["deep"][n] >= cut for r in runs[d]], 0) * s.free[:, None] / 5).sum(1)
        o = q[np.argsort(-like["warm"][q], kind="stable")]
        line = like["warm"][o][np.searchsorted(np.cumsum(grown[o]) / grown[o].sum(), tt.CURE)]
        hot = like["warm"] >= line
        print(f"  {d}, wold:", wa.share(z, grown, w, sc), f"; after the July order, which cuts from {line:.1f} degrees:", wa.share(z, grown * ~hot, w, sc))
        print("    where it cuts: " + "; ".join(f"{k} {(v & hot).sum()} squares of {v.sum()}, wold {grown[v & hot].mean():.0f} %, map {100 * share[v & hot, 0].mean():.0f}" for k, v in (("Wales", w), ("England", e), ("Scotland", sc))))
        print("    left as they are, colder: " + "; ".join(f"{k} wold {grown[v & ~hot].mean():.0f} %, map {100 * share[v & ~hot, 0].mean():.0f}" for k, v in (("Wales", w), ("England", e), ("Scotland", sc))))


if __name__ == "__main__":
    main(*sys.argv[1:])
