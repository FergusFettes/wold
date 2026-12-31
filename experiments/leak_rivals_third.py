"""Is the climate signal in today's peat farming, and which rule overgrows Wales (leak_rivals.yaml, third round). Nothing is grown.

LANDIS is the folder of the building borings: counts and fits are told, never a boring. The rest as leak_rivals_deep.py, WOLD_RAW_PATH set.
uv run --with scikit-learn python experiments/leak_rivals_third.py farm OUT STORE COUNTRIES LANDIS     July and dryness on rough, and on never-ploughed ground, beside made-up peat
uv run --with scikit-learn python experiments/leak_rivals_third.py squares OUT STORE COUNTRIES         the same on squares of the peat map
uv run --with scikit-learn python experiments/leak_rivals_third.py wales OUT STORE COUNTRIES LANDIS    Welsh squares beside Scottish ones of like climate"""

import json
import sys
from pathlib import Path

import leak_rivals as lr
import leak_rivals_deep as ld
import numpy as np
import peat_deep

from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS

DRAWS, WET, STEEP_CLASS, HIGH_M, STEEP_DEG = 200, 400, 15, 350, 11
ROUGH = ("rough", "moor", "heath", "bog", "upland", "semi-nat")  # as the outsider's farm.py has them
FARMED = ("arable", "ley", "cereal", "permanent", "grassland", "crop", "root")
MODELS = {"July": ("July",), "dryness": ("dryness",), "both": ("July", "dryness")}


def logit(x, t, w=None, l2=1e-3):
    """Coefficients of a logistic fit, the level first."""
    x, w = np.column_stack([np.ones(len(t)), x]), np.ones(len(t)) if w is None else w / w.mean()
    b, pen = np.zeros(x.shape[1]), np.r_[0, np.full(x.shape[1] - 1, l2)]
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(x @ b, -30, 30)))
        v = w * p * (1 - p)
        step = np.linalg.solve((x * v[:, None]).T @ x + np.diag(pen + 1e-9), x.T @ (w * (t - p)) - pen * b)
        b += np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-7:
            break
    return b


class Points:
    """Places with peat or none, their climate per spread, and the 20 km block each lies in."""

    def __init__(self, out, at, peat, slope):
        with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
            where = {tuple(v): n for n, v in enumerate(z["at"])}
            n = np.array([where.get(tuple(v), -1) for v in at])
            assert (n >= 0).all()
            pr, sun, tas = (z[k][n].astype(float) for k in ("k_pr", "k_sun", "k_tas"))
        self.peat, self.at, self.warm = np.asarray(peat, float), at, tas.max(1)
        less = pr - sun
        self.raw = {"winter": less.sum(1) - less[:, 4:9].sum(1), "dryness": -less[:, 4:9].sum(1), "July": tas[:, 6], "slope": np.sqrt(np.maximum(slope, 0))}
        self.wet = less.sum(1) > WET
        self.sd = {k: v[self.wet].std() for k, v in self.raw.items()}
        self.v = {k: (v - v[self.wet].mean()) / self.sd[k] for k, v in self.raw.items()}
        self.block = np.unique((at[:, 0] // 20) * 100 + at[:, 1] // 20, return_inverse=True)[1]

    def x(self, model, i):
        return np.column_stack([self.v[k][i] for k in (*MODELS[model], "winter", "slope")])

    def fit(self, model, i, w=None, peat=None):
        return logit(self.x(model, i), (self.peat if peat is None else peat)[i], None if w is None else w[i])[1 : 1 + len(MODELS[model])]

    def draws(self, on, seed=1):
        i = np.flatnonzero(on)
        of = [i[self.block[i] == b] for b in np.unique(self.block[i])]
        rng = np.random.default_rng(seed)
        return i, [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS)]


def compare(p, kinds, whole="all"):
    """Each climate's effect on each kind of ground, and its share of that on all ground, the same blocks redrawn for both."""
    rng, blocks = np.random.default_rng(1), np.unique(p.block[p.wet])
    of = {b: np.flatnonzero(p.wet & (p.block == b)) for b in blocks}
    again = [np.concatenate([of[b] for b in rng.choice(blocks, len(blocks))]) for _ in range(DRAWS)]
    every = np.flatnonzero(p.wet)
    for name, on in kinds.items():
        print(f"  {name}: {(on & p.wet).sum()} places, {int(p.peat[on & p.wet].sum())} peat, July in the middle {np.median(p.raw['July'][on & p.wet]):.1f}")
    for model in MODELS:
        base = [p.fit(model, i[kinds[whole][i]]) for i in (every, *again)]
        for name, on in kinds.items():
            if p.peat[on & p.wet].sum() < 20:
                continue
            got = np.array([p.fit(model, i[on[i]]) if p.peat[i[on[i]]].sum() > 5 else np.full(len(MODELS[model]), np.nan) for i in (every, *again)])
            for k, of_ in enumerate(MODELS[model]):
                share = got[:, k] / np.array(base)[:, k]
                lo, hi = np.nanquantile(got[1:, k], (0.05, 0.95))
                a, b = np.nanquantile(share[1:], (0.05, 0.95))
                print(f"    {model + ', ' if model == 'both' else ''}{of_} on {name}: {got[0, k]:+.2f} ({lo:+.2f} to {hi:+.2f}) a spread; {share[0]:.2f} ({a:.2f} to {b:.2f}) of all", flush=True)


def alike(p, kinds, rest):
    """The effect on ground of a kind, beside that on the rest weighted to the same climate: a bent line is then no farming. And peat by July."""
    rng, blocks = np.random.default_rng(1), np.unique(p.block[p.wet])
    of = {b: np.flatnonzero(p.wet & (p.block == b)) for b in blocks}
    sets = [np.flatnonzero(p.wet), *(np.concatenate([of[b] for b in rng.choice(blocks, len(blocks))]) for _ in range(DRAWS))]
    cuts = ((0, 13), (13, 14), (14, 15), (15, 20))

    def rate(on, low, top):
        q = on & p.wet & (p.raw["July"] >= low) & (p.raw["July"] < top)
        return (round(100 * float(p.peat[q].mean()), 1), int(q.sum())) if q.sum() > 20 else "-"

    for name, on in kinds.items():
        for model in ("July", "dryness"):
            got, worth, level = [], 0, []
            for n, i in enumerate(sets):
                a, b = i[on[i]], i[rest[i] & ~on[i]]
                if p.peat[a].sum() < 5 or p.peat[b].sum() < 5:
                    continue
                x = np.column_stack([p.v[k] for k in ("July", "dryness", "winter")])
                x = np.column_stack([x, x**2])
                c = logit(x[np.r_[a, b]], np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[np.full(len(a), 1 / len(a)), np.full(len(b), 1 / len(b))], 1e-2)
                w = np.exp(np.clip(c[0] + x[b] @ c[1:], -5, 5))
                q = np.zeros(len(p.peat))
                q[b] = w
                got.append((p.fit(model, a)[0], p.fit(model, b, q)[0]))
                level.append((100 * p.peat[a].mean(), 100 * np.average(p.peat[b], weights=w)))
                worth = w.sum() ** 2 / (w**2).sum() if n == 0 else worth
            got, level = np.array(got), np.array(level)
            lo, hi = np.quantile(got[1:, 0] - got[1:, 1], (0.05, 0.95))
            low, top = np.quantile(got[1:, 0], (0.05, 0.95))
            print(f"  {name}, {model}: {got[0, 0]:+.2f} ({low:+.2f} to {top:+.2f}); the rest at like climate {got[0, 1]:+.2f}, worth {worth:.0f} places; difference {got[0, 0] - got[0, 1]:+.2f} ({lo:+.2f} to {hi:+.2f}); peat {level[0, 0]:.1f} and {level[0, 1]:.1f} %")
        print("    peat % and places by July under 13, 13 to 14, 14 to 15, over 15:", [rate(on, *c) for c in cuts], "| the rest", [rate(rest & ~on, *c) for c in cuts])


def borings(out, landis, at_ok):
    with open(Path(landis) / "AUGERsite.build.jsonl") as f:
        next(f)
        rows = [json.loads(v) for v in f]
    rows = [q for q in rows if q["EASTING"] and q["SUBGROUP"]]
    at = np.array([(1229 - int(q["NORTHING"]) // 1000, int(q["EASTING"]) // 1000) for q in rows])
    keep = np.array([tuple(v) in at_ok for v in at])
    rows, at = [q for q, k in zip(rows, keep, strict=True) if k], at[keep]
    use = np.array([str(q["LANDUSE"] or "").lower() for q in rows])
    slope = np.array([float(q["SLOPE"]) if str(q["SLOPE"]).isdigit() else np.nan for q in rows])
    return at, np.array([str(q["SUBGROUP"]).startswith("10") for q in rows]), use, slope


def building(out):
    with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        at, slope, ok = z["at"], np.degrees(np.arctan(z["p_slope"][:, 0].astype(float))), np.isfinite(z["k_sun"]).all(1) & np.isfinite(z["k_pr"]).all(1)
    m = np.load(lr.wild_judge.ROOT / "checks/data/peat_map.npz")
    r, c = at.T
    ok &= (m["part"][r, c] == 1) & np.isfinite(slope) & ~((c >= 325) & (c < 355) & (r >= 1230 - 455) & (r < 1230 - 420))
    return at[ok], slope[ok], m["percent"][r, c][ok]


def made(p, rough, i):
    """Peat made by climate alone, with a hidden wetness; rough land picked by climate and that wetness. What share of the effect is left on rough ground?"""
    rng = np.random.default_rng(5)
    for model in ("July", "dryness"):
        x = np.column_stack([np.ones(len(i)), p.x(model, i)])
        truth = logit(x[:, 1:], p.peat[i])
        real = logit(np.column_stack([x[:, 1:], p.peat[i]]), rough[i].astype(float))
        out = {}
        for how in ("by climate and peat", "by climate and hidden wetness", "the wettest are rough"):
            strength = real[-1]
            for step in range(12):
                left, tied = [], []
                for _ in range(8):
                    u = rng.logistic(size=len(i))
                    peat = (x @ truth + u > 0).astype(float)
                    if how == "the wettest are rough":
                        pick = np.argsort(np.argsort(-(x @ truth + u))) < rough[i].sum()
                    else:
                        push = strength * (peat if how == "by climate and peat" else u / 3)
                        q = x[:, 1:] @ real[1:-1] + push
                        a, b = -40.0, 40.0
                        for _ in range(40):  # as much rough land as there is
                            c = (a + b) / 2
                            a, b = (c, b) if (1 / (1 + np.exp(-(q + c)))).sum() < rough[i].sum() else (a, c)
                        pick = rng.random(len(i)) < 1 / (1 + np.exp(-(q + c)))
                    left.append(logit(x[pick, 1:], peat[pick])[1] / logit(x[:, 1:], peat)[1])
                    tied.append(logit(np.column_stack([x[:, 1:], peat]), pick.astype(float))[-1])
                if how != "by climate and hidden wetness" or abs(np.mean(tied) - real[-1]) < 0.1:
                    break
                strength *= np.clip(real[-1] / np.mean(tied), 0.5, 2)
            out[how] = f"{np.mean(left):.2f} (one draw {np.std(left):.2f}), rough goes with peat by {np.mean(tied):.1f}"
        print(f"  made-up peat, {model} wholly true; rough goes with real peat by {real[-1]:.1f} log odds at like climate. Share of the effect left on rough ground:", out)


def farm(out, store, countries, landis):
    at_all, _, _ = building(out)
    at, peat, use, slope = borings(out, landis, {tuple(v) for v in at_all})
    p = Points(out, at, peat, np.nan_to_num(slope, nan=3.0))
    f = lr.fetch(lr.BRITAIN, "open", store, groups=("static",)).fields if "static" in json.loads((Path(store) / "open/manifest.json").read_text())["groups"] else lr.Squares(out, store, countries).f
    high = f["elevation"][at[:, 0], at[:, 1]]
    rough = np.array([any(w in v for w in ROUGH) for v in use])
    farmed = np.array([any(w in v for w in FARMED) for v in use]) & ~rough
    steep, up = slope >= STEEP_CLASS, high >= HIGH_M
    kinds = {"all": np.ones(len(at), bool), "rough": rough, "farmed": farmed, "own slope over 11 degrees": steep, "over 350 m": up, "either, never ploughed": steep | up, "never ploughed, rough or not known to be": (steep | up) & ~farmed,
             "neither": ~steep & ~up, "neither, rough": ~steep & ~up & rough}  # fmt: skip
    print(f"{len(at)} borings, {p.wet.sum()} with over {WET} mm to spare; rank of July and dryness {np.corrcoef(p.v['July'][p.wet], p.v['dryness'][p.wet])[0, 1]:.2f}; spreads", {k: round(v, 1) for k, v in p.sd.items()})
    print("  rough, % of", {k: round(100 * rough[on & p.wet].mean()) for k, on in {"peat": peat, "no peat": ~peat, "never ploughed": steep | up}.items()})
    compare(p, kinds)
    never, every = steep | up, np.ones(len(at), bool)
    alike(p, {"rough": rough, "never ploughed": never, "over 350 m": up}, every)
    alike(p, {"rough, not steep nor high": rough & ~never}, ~never)
    i = np.flatnonzero(p.wet)
    for model in ("July", "dryness"):
        x = p.x(model, i)
        x2 = np.column_stack([x, x**2])
        b = logit(x2, rough[i].astype(float))
        q = 1 / (1 + np.exp(-(b[0] + x2 @ b[1:])))
        w = np.zeros(len(at))
        w[i] = q
        print(f"  all ground weighted to the climate of rough ground, {model}: {p.fit(model, i, w)[0]:+.2f}, for {p.fit(model, i)[0]:+.2f} unweighted")
    made(p, rough, i)


def squares(*paths):
    at, slope, percent = building(paths[0])
    s = lr.Squares(*paths)
    high, scots = s.f["elevation"][at[:, 0], at[:, 1]], ~np.logical_or(*peat_deep.england(at, paths[2]))
    for name, land, up in (("England and Wales", ~scots, HIGH_M), ("Scotland", scots, HIGH_M)):
        p = Points(paths[0], at[land], percent[land] >= 50, slope[land])
        steep, high_ = slope[land] >= STEEP_DEG, high[land] >= up
        print(f"{name}, squares of the peat map")
        compare(p, {"all": np.ones(land.sum(), bool), "steep in the mean": steep, f"over {up} m": high_, "either": steep | high_, "neither": ~steep & ~high_})
        alike(p, {"steep in the mean": steep, f"over {up} m": high_, "either": steep | high_}, np.ones(land.sum(), bool))


def wales(out, store, countries, landis):
    s = ld.Deep(out, store, countries)
    _, none = lr.bare(s)
    tight, w, n = s.tight(none, "mapped"), s.wales & s.known, s.scots & s.known
    v = np.column_stack([s.rain, s.summer, s.g.slope])
    v = (v - v[w].mean(0)) / v[w].std(0)
    warm = (s.g.warm - s.g.warm[w].mean()) / s.g.warm[w].std()
    own, below, down = lr.flows(s.rock, none)
    names = np.where(none > 0, np.array(DRIFT_UNITS)[none], np.array(ROCK_UNITS)[s.rock])
    bogs = {k: s.grown(ld.BOGS[k]) for k in ("working, warmth", "working, sun, streams", "working, sun", "usual, warmth")}

    def like(x, i, j):
        """Weights that give squares j the middle and spread of x on squares i, by a fitted chance of being i."""
        x = np.column_stack([x, x**2])
        k = np.r_[i, j]
        b = logit(x[k], np.r_[np.ones(len(i)), np.zeros(len(j))], np.r_[np.full(len(i), 1 / len(i)), np.full(len(j), 1 / len(j))], 1e-2)
        q = np.exp(np.clip(b[0] + x[j] @ b[1:], -12, 12))
        return q / q.sum()

    i, j = np.flatnonzero(w), np.flatnonzero(n)
    far = lambda x: "rain {:.0f}, dryness {:.0f}, slope {:.1f}, July {:.1f}, tight {:.0f} %".format(*x)  # noqa: E731
    facts = np.column_stack([s.rain, -s.summer, s.g.slope, s.g.warm, 100 * tight])
    arms = {"rain, dryness, slope": v, "and tight": np.column_stack([v, tight]), "and July": np.column_stack([v, tight, warm])}
    print("Wales:", far(facts[i].mean(0)), "| mapped deep %.1f" % (100 * s.deep[i].mean()), "| grown", {k: round(100 * float(b[i].mean()), 1) for k, b in bogs.items()})
    print("Scotland:", far(facts[j].mean(0)), "| mapped deep %.1f" % (100 * s.deep[j].mean()), "| grown", {k: round(100 * float(b[j].mean()), 1) for k, b in bogs.items()})
    rng, of = np.random.default_rng(2), [np.flatnonzero(s.g.block == b) for b in np.unique(s.g.block)]
    draws = [np.concatenate([of[a] for a in rng.integers(len(of), size=len(of))]) for _ in range(200)]
    for name, x in arms.items():
        q = like(x, i, j)
        got = []
        for d in draws:
            a, b = d[w[d]], d[n[d]]
            if len(a) > 50:
                z = like(x, a, b)
                got.append([z @ s.deep[b], z @ s.peaty[b], *(z @ g[b] for g in bogs.values())])
        lo, hi = np.quantile(got, (0.05, 0.95), 0) * 100
        now = [100 * q @ t[j] for t in (s.deep, s.peaty, *bogs.values())]
        print(f"Scotland like Wales by {name}:", far(q @ facts[j]), f"| worth {1 / (q**2).sum():.0f} squares |", "; ".join(f"{k} {a:.1f} ({b:.1f} to {c:.1f})" for k, a, b, c in zip(("mapped deep", "peaty tops", *bogs), now, lo, hi, strict=True)))
    share = {k: 100 * b[i] / len(i) for k, b in bogs.items()}
    print("Welsh bog by share of the square called tight, points of Welsh ground:")
    for a, b in ((0, 0.01), (0.01, 0.5), (0.5, 0.99), (0.99, 1.01)):
        on = (tight[i] >= a) & (tight[i] < b)
        print(f"  {a} to {b}: {on.sum()} squares, mapped deep {100 * s.deep[i][on].sum() / len(i):.1f}, grown", {k: round(float(t[on].sum()), 1) for k, t in share.items()})
    r, c = s.g.at.T
    drain, hollow, lean = (s.f[k][r, c].astype(float) for k in ("part_drain", "part_to_hollow", "part_slope"))
    there = np.isfinite(drain) & np.isfinite(hollow)
    with np.load(s.g.out / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        mild = (z["k_pr"][s.g.square] - z["k_pet"][s.g.square]).sum(1).astype(float)

    def sheds(fall, times=1.0, leak=0.0):
        return 1000 * (own[:, None] * fall + np.minimum(times * below[:, None] * fall, down[:, None])) + leak

    for name, way, spare in (("working, warmth", "lines", mild), ("working, sun", "lines", s.spare), ("working, sun, streams", "mapped", s.spare)):
        fall, need = np.where(there, lean, 0) / (2 * s.way[way][:, None]), spare[:, None] / 365.25
        held = (sheds(fall) < need) & there
        by_drift = held & (down[:, None] < below[:, None] * fall)
        with np.load(s.g.out / ld.BOGS[name]) as z:
            on = (np.nan_to_num(z["bog"][-1].astype(float)) >= np.where(s.scots, 0.5, 0.4)[:, None]) * s.free[:, None]
        for land, k in (("Wales", i), ("Scotland", j)):
            print(f"  {name}, {land}, by fifths and its own ways ({np.median(s.way[way][k]):.0f} m in the middle): tight {100 * held[k].mean():.0f} % of ground, bog on {100 * (on * held)[k].sum() / max(held[k].sum(), 1):.0f} % of tight and {100 * (on * ~held)[k].sum() / (~held)[k].sum():.0f} % of the rest; points of ground: tight by drift {100 * (on * by_drift)[k].mean():.1f}, by rock {100 * (on * (held & ~by_drift))[k].mean():.1f}, not tight {100 * (on * ~held)[k].mean():.1f}")
        print("    tight in Wales, % of ground:", {t: round(100 * float(((v < need) & there)[i].mean())) for t, v in {"as it is": sheds(fall), "rock carries 3 times": sheds(fall, 3), "0.2 mm leaks besides": sheds(fall, leak=0.2), "1 mm": sheds(fall, leak=1.0)}.items()})
    print("by what lies on top, drift else rock; its flow, m2 a day, and way down, m a day:")
    for k in sorted(set(names[i]), key=lambda k: -share["working, sun, streams"][names[i] == k].sum())[:9]:
        on = names[i] == k
        print(f"  {k}: {on.sum()} squares, rock below carries {np.median(below[i][on]):.1f}, drift {np.median(own[i][on]):.2f}, down {np.median(down[i][on]):.3f}; tight {100 * tight[i][on].mean():.0f} %, mapped deep {100 * s.deep[i][on].sum() / len(i):.1f}, grown", {q: round(float(t[on].sum()), 1) for q, t in share.items()})
    at, peat, _, _ = borings(out, landis, {tuple(x) for x in building(out)[0]})
    e, wl = peat_deep.england(at, countries)
    where = {tuple(x): k for k, x in enumerate(at)}
    m = np.load(lr.wild_judge.ROOT / "checks/data/peat_map.npz")["percent"][at[:, 0], at[:, 1]]
    print(f"borings in Wales {wl.sum()} in {len({tuple(x) for x in at[wl]})} squares: peat {100 * peat[wl].mean():.1f} %, the map gives those squares {m[wl].mean():.1f}; England {e.sum()}: {100 * peat[e].mean():.1f} and {m[e].mean():.1f}", len(where) > 0)


if __name__ == "__main__":
    {"farm": farm, "squares": squares, "wales": wales}[sys.argv[1]](*sys.argv[2:])
