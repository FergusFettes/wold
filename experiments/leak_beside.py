"""Does water from beside place hill peat on loose ground, and what tells where deep peat lies: climate, terrain or ground (leak_beside.yaml). Building parts alone; nothing is grown.

Set up as leak_drawn.py `place`.
uv run --with scikit-learn python experiments/leak_beside.py hills OUT STORE COUNTRIES ARMS LANDIS TERRAIN     peat borings for free soils on loose rough ground, at like climate, slope and hollowness
uv run --with scikit-learn python experiments/leak_beside.py squares OUT STORE COUNTRIES ARMS LANDIS TERRAIN   deep peat by square told from climate, then terrain, then ground"""

import sys

import leak_drawn as dr
import leak_pans as lp
import numpy as np
from leak_rivals_fifth import Ground
from sklearn.ensemble import HistGradientBoostingClassifier

from wold.sources.ground import flows

DRAWS, SEEDS, FOLDS = 400, 3, 10


def odds(t, on, flag, like, block, name):
    """How many times as often `t` holds where `flag`, at like `like`; its range, and the least that four draws in five would show."""
    i = np.flatnonzero(on)
    z = [(v - v[i].mean()) / v[i].std() for v in like]
    x = np.column_stack([np.ones(len(t)), *z, *(v * v for v in z), flag])

    def got(j):
        a = j[flag[j]]
        flat = x[a].copy()
        flat[:, -1] = 0
        rate = (1 / (1 + np.exp(-np.clip(flat @ lp.fits(x[j], t[j].astype(float)), -30, 30)))).mean()
        return t[a].mean(), rate, np.log(max(t[a].mean(), 1e-3) / max(rate, 1e-3))

    rng, of = np.random.default_rng(1), [i[block[i] == b] for b in np.unique(block[i])]
    again = np.array([got(np.concatenate([of[k] for k in rng.integers(len(of), size=len(of))]))[2] for _ in range(DRAWS)])
    a, (lo, hi) = got(i), np.nanquantile(again, (0.05, 0.95))
    print(f"    {name}: {100 * a[0]:.0f} % for {100 * a[1]:.0f}, {np.exp(a[2]):.2f} times ({np.exp(lo):.2f} to {np.exp(hi):.2f}); least it could show {np.exp(2.49 * np.nanstd(again)):.2f}; {(flag & on).sum()} and {(~flag & on).sum()}")
    return np.exp(a[2])


def hills(out, store, countries, arms, landis, terrain):
    f = Ground(out, store, countries, arms).f
    b = dr.Borings(out, countries, landis, f)
    over, area, stream, _, tilt, bowl, way = dr.lie(dr.where(b.rows), terrain).T
    base = b.loose & b.rough & (b.peat | (b.what == "free"))
    climate = (b.spare, b.july)
    slopes = {"climate and the boring's slope, as before": b.like, "and the terrain's slope": (*b.like, np.sqrt(tilt)), "and how hollow it is": (*b.like, np.sqrt(tilt), bowl)}
    signs = {"water from beside, any sign": (over <= -5) | (area >= 1) | (stream <= 150), "1 ha or more sheds to it": area >= 1, "2 ha or more": area >= 2, "300 m or more down to where 5 ha gather": way >= 300}
    for title, k in {"over 200 m": base & (b.high >= 200), "under 200 m": base & (b.high < 200)}.items():
        print(f"  {title}")
        for held, like in slopes.items():
            print(f"   held equal: {held}")
            for name, t in signs.items():
                odds(t, k, b.peat, like, b.block, name)
        print("   held equal: climate alone")
        for name, t in {"flat, under 4 degrees by the terrain": tilt < 4, "flat and nothing gathers": (tilt < 4) & (area < 1), "flat and water gathers": (tilt < 4) & (area >= 1), "steeper and water gathers": (tilt >= 4) & (area >= 1), "steeper and nothing gathers": (tilt >= 4) & (area < 1), "300 m or more down to where 5 ha gather": way >= 300}.items():
            odds(t, k, b.peat, climate, b.block, name)
    k, sign = base & (b.high >= 200), signs["water from beside, any sign"]
    big = b.at // 100
    names = np.array([f"{r}_{c}" for r, c in big])
    like = slopes["and how hollow it is"]
    print("  over 200 m, all held equal, each 100 km block left out in turn; and the block alone where it has 10 peats and 10 free soils")
    for n in np.unique(names[k]):
        q = k & (names == n)
        odds(sign, k & ~q, b.peat, like, b.block, f"without {n}")
        if min((q & b.peat).sum(), (q & ~b.peat).sum()) >= 10:
            odds(sign, q, b.peat, like, b.block, f"{n} alone")


def learnt(x, t, fold):
    p = np.zeros(len(t))
    for j in np.unique(fold):
        for seed in range(SEEDS):
            h = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=5.0, max_features=0.5, random_state=seed)
            p[fold == j] += h.fit(x[fold != j], t[fold != j]).predict_proba(x[fold == j])[:, 1] / SEEDS
    return p


def right(p, t):
    return 100 * t[np.argsort(-p, kind="stable")[: int(t.sum())]].mean()


def skill(p, t):
    """Part of the surprise of one share for all that the guess takes away, %."""
    loss = lambda q: -(t * np.log(np.clip(q, 1e-4, 1)) + (1 - t) * np.log(np.clip(1 - q, 1e-4, 1))).mean()  # noqa: E731
    return 100 * (1 - loss(p) / loss(np.full(len(t), t.mean())))


def ladder(title, sets, steps, t, at):
    block = at[:, 0] // 100 * 100 + at[:, 1] // 100
    name = np.unique(block)
    fold = (np.random.default_rng(3).permutation(len(name)) % FOLDS)[np.searchsorted(name, block)]
    small = at[:, 0] // 50 * 100 + at[:, 1] // 50
    rng, of = np.random.default_rng(1), [np.flatnonzero(small == b) for b in np.unique(small)]
    again = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS)]
    print(f"  {title}: {len(t)} squares, {100 * t.mean():.1f} % with peat; {len(name)} blocks of 100 km left out in {len(np.unique(fold))} parts")
    got = {k: learnt(np.column_stack([sets[s] for s in k]), t, fold) for k in {tuple(s) for pair in steps for s in pair if s}}
    for a, less in steps:
        text = f"    {' + '.join(a)}: right {right(got[tuple(a)], t):.1f} %, surprise taken away {skill(got[tuple(a)], t):.1f} %"
        if less:
            d = [np.quantile([m(got[tuple(a)][j], t[j]) - m(got[tuple(less)][j], t[j]) for j in again if t[j].any()], (0.05, 0.95)) for m in (right, skill)]
            text += f"; over {' + '.join(less)}: {right(got[tuple(a)], t) - right(got[tuple(less)], t):+.1f} ({d[0][0]:+.1f} to {d[0][1]:+.1f}) and {skill(got[tuple(a)], t) - skill(got[tuple(less)], t):+.1f} ({d[1][0]:+.1f} to {d[1][1]:+.1f})"
        print(text)


def grounds(f, at, tight):
    rock, drift = (np.nan_to_num(f[k][at[:, 0], at[:, 1]]).astype(int) for k in ("rock_unit", "drift_unit"))
    from leak_rivals import DRIFT_UNITS, LAID

    drift = np.where(np.isin(drift, [DRIFT_UNITS.index(v) for v in LAID]), 0, drift)
    own, below, down = flows(rock, drift)
    one = lambda v: np.column_stack([v == k for k in np.unique(v) if (v == k).sum() >= 40]).astype(float)  # noqa: E731
    return {"gate": tight[:, None], "ground": np.column_stack([tight, np.log10(own + 1e-3), np.log10(below + 1e-3), np.log10(np.minimum(down, 1e3) + 1e-6), one(rock), one(drift)])}


def shapes(at, terrain):
    """Of 16 places in each square: middle and quarters of slope, hollowness, gathering and way down."""
    e, n = at[:, 1] * 1000.0, (1229 - at[:, 0]) * 1000.0
    spots = [(e + a, n + d) for a in (100, 350, 600, 850) for d in (100, 350, 600, 850)]
    v = dr.lie(np.concatenate([np.column_stack(s) for s in spots]), terrain)[:, [0, 1, 2, 4, 5, 6]].reshape(16, len(at), 6)
    return np.concatenate(np.nanquantile(v, (0.25, 0.5, 0.75), 0), 1)


def squares(out, store, countries, arms, landis, terrain):
    g = Ground(out, store, countries, arms)
    d, f = g.d, g.f
    with np.load(lp.Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        where = {tuple(v): n for n, v in enumerate(z["at"])}

        def weather(at):
            i = [where[tuple(v)] for v in at]
            pr, sun, tas = (z[k][i].astype(float) for k in ("k_pr", "k_sun", "k_tas"))
            less = pr - sun
            return np.column_stack([pr.sum(1), less.sum(1), less[:, 4:9].sum(1), np.maximum(less, 0).sum(1), tas[:, 6], tas.mean(1), tas.min(1)])

        climate = weather(d.g.at)
        b = dr.Borings(out, countries, landis, f)
        key, first, of = np.unique(b.at[:, 0] * 1000 + b.at[:, 1], return_index=True, return_inverse=True)
        at = b.at[first]
        south = weather(at)
    tight = g.share(g.held)
    sets = {"climate": climate, "terrain": np.column_stack([shapes(d.g.at, terrain), d.g.slope]), **grounds(f, d.g.at, tight)}
    sets["ground, shuffled"] = sets["ground"][np.random.default_rng(5).permutation(len(tight))]
    c, t, n, gate = ("climate",), ("climate", "terrain"), ("climate", "terrain", "ground"), ("climate", "terrain", "gate")
    steps = [(("ground",), None), (("terrain",), None), (c, None), (t, c), (("climate", "ground"), c), (gate, t), (n, t), (n, ("climate", "ground")), ((*t, "ground, shuffled"), t)]
    hill = d.known & (d.high >= 200)
    for title, k in {"all": d.known, "never ploughed": g.wild, "over 200 m": hill, "England and Wales over 200 m": hill & ~d.scots, "Scotland over 200 m": hill & d.scots}.items():
        ladder(title, {a: v[k] for a, v in sets.items()}, steps, (d.deep[k] >= 0.5).astype(float), d.g.at[k])
    print("  the gate itself: deep peat on half the square or more, where 0.8 or more is tight for 0.2 or less, at like climate and terrain")
    middle = sets["terrain"][:, 6:12]
    for title, k in {"all": d.known, "never ploughed": g.wild, "over 200 m": hill}.items():
        on = k & ((tight >= 0.8) | (tight <= 0.2))
        block = d.g.at[:, 0] // 20 * 1000 + d.g.at[:, 1] // 20
        for held, like in {"climate": (climate[:, 1], climate[:, 4]), "climate and terrain": (climate[:, 1], climate[:, 4], np.sqrt(d.g.slope), np.sqrt(middle[:, 3]), middle[:, 0], np.log(middle[:, 1]))}.items():
            odds(d.deep >= 0.5, on, tight >= 0.8, like, block, f"{title}, {held}")

    mineral = b.told & ~b.peat
    n_ = np.bincount(of, mineral, len(key))
    part = lambda v: np.bincount(of, v & mineral, len(key)) / np.maximum(n_, 1)  # noqa: E731
    soil = np.column_stack([part(b.has(v)) for k, v in dr.SIGNS.items() if k != "grey by its layer's name"])
    s = (n_ >= 3) & (south[:, 1] > 200)
    sets = {"climate": south, "terrain": np.column_stack([shapes(at, terrain), np.bincount(of, b.slope) / np.bincount(of)]), **grounds(f, at, 1 - np.bincount(of, b.loose) / np.bincount(of)), "texture": soil}
    steps = [(c, None), (t, c), (n, t), ((*t, "texture"), t), ((*n, "texture"), n)]
    peat = (b.mapped[first] >= lp.PEAT).astype(float)
    ladder("England and Wales, squares with 3 or more mineral borings told of texture, over 200 mm to spare; a fifth peat or more", {a: v[s] for a, v in sets.items()}, steps, peat[s], at[s])


if __name__ == "__main__":
    {"hills": hills, "squares": squares}[sys.argv[1]](*sys.argv[2:])
