"""Do holes already open on cold wet Welsh hills bear out the soil map or wold? (cold_wales.yaml). Grows nothing.

By SCRIPT=cold_wales.py, as bases_mark.py, then WHAT LANDIS LAND (leak/2's land.npz, its peat.npz and soils.npz beside it):
count  holes, blocks of ground and what map and wold foretell there. Reads no depth
power  could these holes tell map from wold? Made-up holes
look   the depths, by the rule
Soil data (c) Cranfield University (LandIS), Open Licence; only for looking."""

import sys

import hill_peat
import numpy as np
import peat_part
import summer_bar as sb
import thin_top as tt
import wales_alone as wa

COLD = 14.0


def squares(paths, land):
    """Cold wet building squares: the judged ones, with wold's own share of deep bog in both draws, and all others, with the share learned from the judged by water, summer, July and slope."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold

    s, g, n, on, share, like, block, runs = tt.setting(paths, land)
    grown = np.column_stack([(np.mean([r["deep"][n] >= 0.4 for r in runs[d]], 0) * s.free[:, None] / 5).sum(1) for d in tt.DRAWS])
    z = wa.ground(land, paths[4])
    x, xz, teach = np.column_stack([like[k] for k in tt.LIKE]), np.column_stack([z[k] for k in tt.LIKE]), np.flatnonzero(on & (s.wales | s.england))
    fit = lambda q, d: HistGradientBoostingRegressor(max_iter=80, learning_rate=0.08, max_leaf_nodes=8, min_samples_leaf=30, random_state=0).fit(x[q], grown[q, d])  # noqa: E731
    out = {}
    for name, who in (("Wales", s.wales), ("England", s.england)):
        cold = np.flatnonzero(on & who & (like["warm"] < COLD))
        guess = np.zeros(len(teach))
        for a, b in GroupKFold(10).split(teach, groups=block[teach]):
            guess[b] = fit(teach[a], 0).predict(x[teach[b]])
        k = np.isin(teach, cold)
        print(f"{name}: wold on {len(cold)} cold judged squares {100 * grown[cold].mean(0).round(3)} %, learned on blocks left out {100 * guess[k].mean():.0f}, by square off by {100 * np.sqrt(np.mean((guess[k] - grown[teach[k], 0]) ** 2)):.0f} points")
        q = np.flatnonzero((z["nation"] == name) & (z["spare"] >= 400) & (z["warm"] < COLD))
        peat_part.only_building(z["row"][q], z["col"][q])
        say = np.clip(np.column_stack([fit(teach, d).predict(xz[q]) for d in (0, 1)]), 0, 1)
        of = {(int(z["row"][i]), int(z["col"][i])): (z["deep"][i] / 100, *v, False) for i, v in zip(q, say, strict=True)}
        out[name] = of | {tuple(int(v) for v in s.g.at[i]): (share[i, 0], *grown[i], True) for i in cold}
    return out


def places(landis, name, of):
    """Every hole on those squares: id, place, and what wold foretells there."""
    key, out = "AUGERID" if name == "AUGER" else "NSI_ID", []
    for r in hill_peat.rows(landis, f"{name}site", "build"):
        if r["EASTING"] and r["NORTHING"]:
            x, y = float(r["EASTING"]), float(r["NORTHING"])
            v = of.get(tuple(int(a) for a in hill_peat.squares(x, y)))
            if v is not None:
                out.append((r[key], x, y, *v[1:], r.get("SURVEY_DATE"), str(r.get("SUBGROUP") or "").strip().startswith("10")))
    return out


def told(landis, h, peaty):
    near = sb.boxes(landis, np.array([a[1] for a in h]), np.array([a[2] for a in h]), 150)
    m = np.array([sum(peaty.get(u, 0) * a for u, a in q.items()) / max(sum(q.values()), 1e-9) for q in near])
    return m, np.array([max(q, key=q.get) if q else "" for q in near]), np.array([len(q) == 1 for q in near])


def ground(h, km):
    return np.array([int(a[1] // (1000 * km)) * 1000 + int(a[2] // (1000 * km)) for a in h])


def count(paths, landis, land):
    peaty = sb.units(landis)
    for nation, of in squares(paths, land).items():
        v = np.array(list(of.values()))
        print(f"{nation}: {len(v)} cold squares, {int(v[:, 3].sum())} judged; over them the map {100 * v[:, 0].mean():.0f} %, wold {100 * v[:, 1].mean():.0f} and {100 * v[:, 2].mean():.0f}")
        for name in ("NSI", "AUGER"):
            h = places(landis, name, of)
            if not h:
                print(f"  {name}: no holes")
                continue
            m, _, _ = told(landis, h, peaty)
            n1, n20 = (np.unique(ground(h, k), return_counts=True)[1] for k in (1, 20))
            print(f"  {name}: {len(h)} holes on {len(n1)} squares (most on one {n1.max()}) in {len(n20)} blocks of 20 km, {sum(a[5] for a in h)} holes on judged squares, holes a block {sorted(n20.tolist(), reverse=True)}; foretold deep at them: map {100 * m.mean():.0f} %, wold {100 * np.mean([a[3] for a in h]):.0f} and {100 * np.mean([a[4] for a in h]):.0f}")


def drawn(b, rng, many):
    """Whole blocks of ground again, as weights a hole."""
    u, w = np.unique(b, return_inverse=True)
    return rng.multinomial(len(u), np.full(len(u), 1 / len(u)), many)[:, w]


def power(paths, landis, land, many=400):
    """Made-up holes on the real places, if the map or wold is right, each block of 20 km and each square with its own luck: how often the rule speaks, and how often falsely."""
    peaty, rng = sb.units(landis), np.random.default_rng(1901)
    for nation, of in squares(paths, land).items():
        h = places(landis, "AUGER", of) + places(landis, "NSI", of)
        m, _, _ = told(landis, h, peaty)
        w, line = np.array([a[3] for a in h]), 0
        line, far, near = (m.mean() + w.mean()) / 2, np.unique(ground(h, 20), return_inverse=True)[1], np.unique(ground(h, 1), return_inverse=True)[1]
        for km in (5, 10, 20):
            b = ground(h, km)
            for truth, t in (("map", m), ("wold", w)):
                t, said = np.clip(t, 0.02, 0.98), []
                for _ in range(many):
                    p = 1 / (1 + (1 - t) / t * np.exp(rng.normal(0, 0.5, far.max() + 1)[far] + rng.normal(0, 1, near.max() + 1)[near]))
                    p = np.clip(p * t.mean() / p.mean(), 0, 1)  # luck moves peat about and adds none, as hill_peat.made
                    v, k = rng.random(len(p)) < p, drawn(b, rng, 400)
                    lo, hi = np.nanquantile((k * v).sum(1) / np.maximum(k.sum(1), 1), (0.05, 0.95))
                    said.append("map" if hi < line else "wold" if lo > line else "nothing")
                print(f"  {nation}, {len(h)} holes, {len(np.unique(b))} blocks of {km} km, {truth} right: " + ", ".join(f"says {k} {100 * np.mean(np.array(said) == k):.0f} %" for k in ("map", "wold", "nothing")))


def look(paths, landis, land):
    peaty, rng = sb.units(landis), np.random.default_rng(1902)
    for nation, of in squares(paths, land).items():
        v = np.array(list(of.values()))
        over_map, over_wold = v[:, 0].mean(), v[:, 1:3].mean()
        at = np.array(list(of))
        area = {}
        for q in sb.boxes(landis, at[:, 1] * 1000.0 + 500, (1229 - at[:, 0]) * 1000.0 + 500, 500):
            for u, a in q.items():
                area[u] = area.get(u, 0) + a
        for name in ("AUGER", "NSI"):
            key, top, foot = ("AUGERID", "UPPER_DEPTH", "LOWER_DEPTH") if name == "AUGER" else ("NSI_ID", "UPPERDEPTH", "LOWERDEPTH")
            peat, end, last = {}, {}, {}
            for r in hill_peat.rows(landis, f"{name}profile", "build"):
                k, is_peat = r[key], "peat" in (r["TEXTURE"] or "").lower()
                if r[foot] is None or r[top] is None:
                    continue
                if is_peat:
                    peat[k] = peat.get(k, 0) + r[foot] - r[top]
                if r[foot] >= end.get(k, -1):
                    end[k], last[k] = r[foot], is_peat
            h = places(landis, name, of)
            has = np.array([a[0] in end or a[7] for a in h])
            gone, h = int((~has).sum()), [a for a, k in zip(h, has, strict=True) if k]
            m, main, one = told(landis, h, peaty)
            cm, named = np.array([peat.get(a[0], 0) for a in h]), np.array([a[7] for a in h])
            w = np.array([(a[3] + a[4]) / 2 for a in h])
            told_, deep = cm >= 40, (cm >= 40) | named
            cutoff = np.array([0 < peat.get(a[0], 0) < 40 and last.get(a[0], False) for a in h])
            place = lambda q, d: (d[q].mean() - m[q].mean()) / (w[q].mean() - m[q].mean())  # noqa: E731
            every = np.ones(len(h), bool)
            print(f"  {nation}, {name}: {len(h)} holes, {gone} more with nothing told; 40 cm told {told_.sum()}, or a peat soil named {deep.sum()} = {100 * deep.mean():.0f} %; map {100 * m.mean():.0f}, wold {100 * w.mean():.0f} at the same holes; peat under 40 cm to the foot of the log {cutoff.sum()}")
            if name == "AUGER":
                f, a, b = deep.mean() / max(m.mean(), 1e-9), 0, sum(area.values())
                unseen = 0
                for u, c in area.items():
                    k = main == u
                    unseen += c * (not k.any())
                    a += c * (deep[k].sum() + 2 * min(f * peaty.get(u, 0), 1)) / (k.sum() + 2)
                ways = {"by depth alone": place(every, told_), "depth or name": place(every, deep), "weighed by unit": (a / b - over_map) / (over_wold - over_map)}
                ways |= {k: place(q, deep) for k, q in (("one unit near", one), ("more than one", ~one)) if q.sum() >= 10}
                print("    place between map (0) and wold (1): " + ", ".join(f"{k} {x:.2f}" for k, x in ways.items()) + f"; by unit {100 * a / b:.0f} % of these hills are deep, map {100 * over_map:.0f}, wold {100 * over_wold:.0f}; units with no hole {100 * unseen / b:.0f} % of the ground")
                ends = {}
                for km in (5, 10, 20):
                    k = drawn(ground(h, km), rng, 4000)
                    k = k[k.sum(1) > 0]
                    t = k.sum(1)
                    fd, fm, fw = ((k * x).sum(1) / t for x in (deep, m, w))
                    ends[km] = np.quantile((fd - fm) / (fw - fm), (0.05, 0.95)), np.quantile(fd, (0.05, 0.95))
                    print(f"    blocks of {km} km ({len(np.unique(ground(h, km)))}): deep {100 * ends[km][1][0]:.0f} to {100 * ends[km][1][1]:.0f} %, place {ends[km][0][0]:.2f} to {ends[km][0][1]:.2f}")
                lo, hi = ends[5][0]
                print("    BY THE RULE:", "map borne out" if hi < 0.5 and max(ways.values()) < 0.5 else "wold borne out" if lo > 0.5 and min(ways.values()) > 0.5 else "undecided")
            k = drawn(ground(h, 5), rng, 4000)
            k = k[k.sum(1) > 0]
            line = []
            for text, c in {"no peat": (cm == 0) & ~deep, "under 10 cm": (cm > 0) & (cm < 10) & ~deep, "10 to 40": (cm >= 10) & (cm < 40) & ~deep, "40 and over": deep}.items():
                lo, hi = np.quantile((k * c).sum(1) / k.sum(1), (0.05, 0.95))
                line.append(f"{text} {c.sum()} = {100 * c.mean():.0f} % ({100 * lo:.0f} to {100 * hi:.0f})")
            print("    " + "; ".join(line))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"count": count, "power": power, "look": look}[a[10]](a[:10], *a[11:13])
