"""Bogs over two floors in a row, held against deep peat (error_bars.yaml, second round). Building squares only.

RIVALS is a checkout of exp/leak-rivals, whose leak_rivals_deep.py says what deep peat is; OUT, STORE and COUNTRIES as there. WOLD_RAW_PATH set.
uv run --with scikit-learn python experiments/two_floors.py edge PREPARED.npz RIVALS OUT STORE COUNTRIES             by hand: from how much spare water is deep peat found on loose ground? Nothing grown is read
uv run --with scikit-learn python experiments/two_floors.py score PREPARED.npz RIVALS OUT STORE COUNTRIES ARM.npz ...
uv run --with scikit-learn python experiments/two_floors.py third PREPARED.npz RIVALS OUT STORE COUNTRIES FOLDER          the third round, on every arm-*.npz in FOLDER"""

import sys
from pathlib import Path

import numpy as np

LOOSE = ("gravel and sand", "head and brickearth", "open rock")
BINS = (-900, 200, 400, 600, 800, 1000, 1300, 1700, 9000)


def deep(rivals, *paths):
    sys.path.insert(0, str(Path(rivals) / "experiments"))
    import leak_rivals_deep as ld

    return ld, ld.Deep(*paths)


def own(ground, s):
    """The prepared ground's rows of the judge's squares."""
    g = dict(np.load(ground))
    where = {tuple(v): n for n, v in enumerate(g["at"])}
    return g, np.array([where[tuple(v)] for v in s.g.at])


def edge(ground, rivals, *paths):
    from leak_map import KINDS

    _, s = deep(rivals, *paths)
    g, n = own(ground, s)
    names = list(KINDS)
    spare = (g["pr"] - g["sun"])[n].sum(1)
    loose = np.isin(g["kind"][n], [names.index(k) for k in LOOSE])
    cool = g["tas"][n].max(1) <= 14.5
    for text, on in {"loose ground": loose, "loose, warmest month 14.5 or under": loose & cool, "the rest": ~loose, "hard rock": g["kind"][n] == names.index("hard rock")}.items():
        share = [(int(q.sum()), round(100 * float(s.deep[q].mean()), 1) if q.sum() > 4 else None) for a, b in zip(BINS[:-1], BINS[1:], strict=True) for q in [on & s.known & (spare >= a) & (spare < b)]]
        print(f"{text}: deep peat, % of ground, by spare water {BINS}: {share}")
        q = np.flatnonzero(on & s.known)
        order = q[np.argsort(spare[q])]
        parts = np.cumsum(s.deep[order]) / s.deep[order].sum()
        print(f"  5, 10, 25, 50 % of its deep peat lies under {[round(float(spare[order][np.searchsorted(parts, v)])) for v in (0.05, 0.1, 0.25, 0.5)]} mm; ground: {[round(float(np.quantile(spare[q], v))) for v in (0.05, 0.1, 0.25, 0.5)]}")


def score(ground, rivals, out, store, countries, *arms):
    from leak_map import KINDS

    ld, s = deep(rivals, out, store, countries)
    g, n = own(ground, s)
    v = ld.parts(s)
    j = ld.Judge(s, (s.deep >= 0.5).astype(float), s.known, ld.held(s, "blocks"))
    j.learn("guess", [v["first round's start"], v["July"], v["lived"]])
    where, on = {"all": s.known, **{k: i & s.known for k, i in s.nations.items()}}, s.known
    pct = lambda x: {k: round(100 * float(x[i].mean()), 1) for k, i in where.items()}  # noqa: E731
    print("mapped deep:", pct(s.deep), f"; squares half deep {int(j.t[on].sum())}")
    ties = 1e-6 * np.argsort(np.argsort(s.spare)) / len(s.m)
    show = lambda p: {k: round(float(ld.right(p, j.t, np.flatnonzero(i))), 1) for k, i in where.items()}  # noqa: E731
    print("right in equal amount: the learnt guess", show(j.got["guess"]), "| wettest", show(s.spare))
    for name, path in ld.BOGS.items():
        b = s.grown(path)
        print(f"  saved, {name}: grows {pct(b)}; right {show(b + ties)}")
    warm, spare = g["tas"][n].max(1), (g["pr"] - g["sun"])[n].sum(1)
    plain = np.where(warm <= 14.5, spare, spare - 1e5)
    print("no model at all: the wettest squares with a warmest month of 14.5 or under", show(plain), "| those with 400 mm or more to spare as well, % of squares", pct((warm <= 14.5) & (spare >= 400)))
    names = list(KINDS)
    loose = np.isin(g["kind"][n], [names.index(k) for k in LOOSE])
    for path in arms:
        z = np.load(path)
        d, start = z["deep"][n], z["start"]
        cut = np.where(s.scots, 0.5, 0.4)[:, None]
        b, thin = ((d >= c).mean(1) * s.free for c in (cut, 0.1))
        near, has = g["near"], (g["near"] >= 0).any(1)
        age = np.where(near[..., None] >= 0, start[np.maximum(near, 0)], 0)  # (dated, nine, fifths)
        hit = age > g["near_age"][:, None, None]
        print(f"{Path(path).stem}: deep {pct(b)}; of 0.1 m or more {pct(thin)}; right {show(b + ties)}, lead over the wettest {j_gain(j, b + ties, s.spare)}, over the wettest cool squares {j_gain(j, b + ties, plain)}")
        print(f"   dated peats in time: any fifth {100 * hit.any((1, 2))[has].mean():.0f} %, middle fifth {100 * hit[..., 2].any(1)[has].mean():.0f}; loose ground: bog on {100 * thin[loose & on].mean():.1f} %, deep {100 * b[loose & on].mean():.1f} for {100 * s.deep[loose & on].mean():.1f} mapped; deep where July or August is over 14.5: {100 * b[on & (g['tas'][n].max(1) > 14.5)].mean():.1f} for {100 * s.deep[on & (g['tas'][n].max(1) > 14.5)].mean():.1f}", flush=True)


FAMILIES = {"bare": ("bare-0.3", "bare-1.1", "bare-2.0", "bare-4.0", "bare-10.0", "middle"), "steady": ("steady-0.4", "steady-0.7", "steady-1.1"), "alike": ("alike-0.3", "alike-1.0", "alike-1000.0"), "steady alike": ("steady-alike-0.4", "steady-alike-0.7")}


def third(ground, rivals, out, store, countries, folder):
    """The third round: families of arms beside each other at like amounts of deep bog, and where the arm with bare at 1.1 wins."""
    from leak_map import KINDS

    ld, s = deep(rivals, out, store, countries)
    g, n = own(ground, s)
    on, ties, half = s.known, 1e-6 * np.argsort(np.argsort(s.spare)) / len(s.m), (s.deep >= 0.5).astype(float)
    cut = np.where(s.scots, 0.5, 0.4)[:, None]
    near, has = g["near"], (g["near"] >= 0).any(1)

    def grown(name):
        z = np.load(Path(folder) / f"arm-{name}.npz")
        hit = (np.where(near[..., None] >= 0, z["start"][np.maximum(near, 0)], 0) > g["near_age"][:, None, None]).any((1, 2))[has].mean()
        return (z["deep"][n] >= cut).mean(1) * s.free, 100 * hit

    def one(b, i):  # right and found in one, on ground and not on squares
        i = i[on[i]]
        return 200 * (b[i] * s.deep[i]).sum() / (b[i].sum() + s.deep[i].sum())

    amount, right = lambda b, i: 100 * b[i[on[i]]].mean(), lambda b, i: ld.right(b + ties, half, i[on[i]])
    every = np.arange(len(s.m))
    names = [p.stem.removeprefix("arm-") for p in sorted(Path(folder).glob("arm-*.npz"))]
    got = {k: grown(k) for k in names}
    old = s.grown(ld.BOGS["working, sun, streams"])
    print("arm: deep bog, % of all, England, Wales, Scotland | squares right in equal amount | right and found in one, by ground | dated peats in time")
    for k, (b, hit) in {**got, "saved: working, sun, streams": (old, np.nan)}.items():
        print(f"  {k:28s} " + " ".join(f"{amount(b, np.flatnonzero(q)):5.1f}" for q in (on, *s.nations.values())) + f" | {right(b, every):5.1f} | {one(b, every):5.1f} | {hit:3.0f}")
    main = got["bare-1.1"][0]

    def at(family, i, of, aim):  # a family's score at an amount, by a line between the arms on either side; the nearest arm if it does not reach
        x = sorted((amount(got[k][0], i), of(got[k][0], i)) for k in FAMILIES[family])
        return np.interp(aim, *zip(*x, strict=True))

    print("bare 1.1 less each family at the same amount of deep bog, points:")
    for f in ("steady", "alike", "steady alike"):
        reach = [amount(got[k][0], every) for k in FAMILIES[f]]
        for text, of in {"squares right": right, "right and found": one}.items():
            d = [of(main, i) - at(f, i, of, amount(main, i)) for i in (every, *s.draws)]
            print(f"  {f}, {text}: {d[0]:+.1f} ({np.quantile(d[1:], 0.05):+.1f} to {np.quantile(d[1:], 0.95):+.1f}); its arms grow {min(reach):.1f} to {max(reach):.1f}")
    print("families at 6, 9.5 and 12 % (none is told where it does not reach): " + "; ".join(f"{f} " + ", ".join(f"{at(f, every, right, a):.1f} | {at(f, every, one, a):.1f}" if min(r) <= a <= max(r) else "-" for r in [[amount(got[k][0], every) for k in ks]] for a in (6, 9.5, 12)) for f, ks in FAMILIES.items()))
    kinds, tan, spare = list(KINDS), g["slope"][n].mean(1), (g["pr"] - g["sun"])[n].sum(1)
    more = main - old
    classes = {f"slope {a} to {b}": (tan >= a) & (tan < b) for a, b in ((0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 9))}
    classes |= {f"spare {a} to {b} mm": (spare >= a) & (spare < b) for a, b in ((-900, 400), (400, 700), (700, 1100), (1100, 1700), (1700, 9000))} | {k: g["kind"][n] == j for j, k in enumerate(kinds)}
    print("where bare 1.1 differs from the saved arm (sun, streams): squares; % of ground mapped deep, grown by it, by the saved arm, by steady 0.7; gain in right ground less gain in wrong, points of all ground")
    for k, q in classes.items():
        q = q & on
        if q.sum() > 20:
            good, bad = (np.minimum(main, s.deep) - np.minimum(old, s.deep))[q].sum() / on.sum(), (np.maximum(main - s.deep, 0) - np.maximum(old - s.deep, 0))[q].sum() / on.sum()
            print(f"  {k:26s} {q.sum():5d} {100 * s.deep[q].mean():5.1f} {100 * main[q].mean():5.1f} {100 * old[q].mean():5.1f} {100 * got['steady-0.7'][0][q].mean():5.1f}   right {100 * good:+.2f}, wrong {100 * bad:+.2f}")
    win, lose = on & (more > 0.2) & (half > 0), on & (more > 0.2) & (half == 0)
    print(f"squares where it grows at least a fifth more: {win.sum()} mapped deep, middle slope {np.median(tan[win]):.3f}, spare {np.median(spare[win]):.0f} mm; {lose.sum()} not, {np.median(tan[lose]):.3f}, {np.median(spare[lose]):.0f}")
    by = np.column_stack([tan, spare, g["tas"][n].max(1)])
    from sklearn.ensemble import HistGradientBoostingRegressor

    fold = ld.held(s, "blocks")
    for k in ("bare-1.1", "steady-0.7"):
        b, p = got[k][0], np.zeros(len(tan))
        for f in np.unique(fold):
            p[fold == f] = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=12, random_state=0).fit(by[fold != f], b[fold != f]).predict(by[fold == f])
        print(f"slope, spare water and warmth alone tell {1 - ((b - p)[on] ** 2).mean() / b[on].var():.0%} of what {k} grows, square by square")


def j_gain(j, p, rival):
    j.got["arm"], j.got["wet"] = p, rival
    return j.gain("arm", "wet")


if __name__ == "__main__":
    {"edge": edge, "score": score, "third": third}[sys.argv[1]](*sys.argv[2:])
