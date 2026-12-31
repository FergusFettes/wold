"""What else but a leak could keep wold's bogs in the wrong places (leak_rivals.yaml). Nothing is grown. Building squares of the peat map alone.

OUT is wold's out folder with the grown bogs, STORE a store such as gb-a1ade48-coast/natural, COUNTRIES the ONS outlines of 2023. out/wild/lived.npz comes from wild_judge.py `lived`.
uv run --with scikit-learn python experiments/leak_rivals.py ground OUT STORE COUNTRIES    ground under the geology map's peat: tight by bare rock, or by the drift beside it
uv run --with scikit-learn python experiments/leak_rivals.py like OUT STORE COUNTRIES [BOGS] mapped peat on slow and fast ground at like rain, slope and warmth; BOGS: a grown file taken for the map, to see what the test can tell
uv run --with scikit-learn python experiments/leak_rivals.py learn OUT STORE COUNTRIES     what adds to rain and slope, on blocks left out
uv run --with scikit-learn python experiments/leak_rivals.py peat OUT STORE COUNTRIES      bog and mapped peat by the depth they are counted from
uv run --with scikit-learn python experiments/leak_rivals.py people OUT STORE COUNTRIES    settled squares lent the peat of empty ones
uv run python experiments/leak_rivals.py clay WELLS STORE UNITS LINES [LEAST]     WOLD_RAW_PATH set. Water sideways in place of a leak, on the clay wells of wet_layer.py; nothing printed is one place's"""

import sys
from pathlib import Path

import numpy as np
import peat_deep
import peat_sample
import wild_judge

from wold.history.guard import BRITAIN, LAID
from wold.sources.ground import DRIFT_UNITS, flows
from wold.store import fetch

DRAWS = 400
GROUPS = ("terrain", "geology", "parts", "ground")


class Squares:
    def __init__(self, out, store, countries):
        q = np.load(peat_sample.PICKED)
        self.g = g = wild_judge.Ground(out, q["square"])
        assert (g.at == q["at"]).all()
        r, c = g.at.T
        import json

        f = {}
        have = json.loads((Path(store) / "open/manifest.json").read_text())["groups"]
        want = {"rock_unit", "drift_unit", "elevation", "texture_first", "site_fraction[class]", "part_slope", "part_drain", "part_to_hollow", "open_water_fraction"}
        for k, bands in have.items():
            if want & {b["field"] for b in bands}:
                f |= fetch(BRITAIN, "open", store, groups=(k,)).fields
        self.f = f
        self.rock, self.drift = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("rock_unit", "drift_unit"))
        self.high = f["elevation"][r, c]
        self.free = np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)
        with np.load(g.out / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
            self.rain, sun = z["k_pr"][g.square].sum(1).astype(float), z["k_sun"][g.square].astype(float)
            self.spare = self.rain - sun.sum(1)
            self.summer = (z["k_pr"][g.square][:, 4:9] - sun[:, 4:9]).sum(1)
        with np.load(g.out / "burns/ways-1225.npz") as z:
            assert (z["at"] == g.at).all()
            self.way = {k: z[k].astype(float) for k in ("lines", "mapped", "hollow")}
        self.m = g.mapped()
        self.england, self.wales = peat_deep.england(g.at, countries)
        self.scots = ~self.england & ~self.wales
        rng, self.of = np.random.default_rng(1), [np.flatnonzero(g.block == b) for b in np.unique(g.block)]
        self.draws = [np.concatenate([self.of[j] for j in rng.integers(len(self.of), size=len(self.of))]) for _ in range(DRAWS)]

    def bog(self, name, deep=0.1):
        with np.load(self.g.out / name) as z:
            b = z["bog"][-1].astype(float)
            b = b if z["bog"].dtype.kind == "f" else b / 100
        return (b >= deep).mean(1) * self.free if b.ndim == 2 and b.shape[1] == 5 else (b.reshape(-1) >= deep) * self.free

    def tight(self, drift, way="mapped", parts=True):
        """Of each square, the share of ground that sheds less than its spare rain by drift and rock (pit_layer.Ground)."""
        own, below, down = (v[:, None] for v in flows(self.rock, drift))
        r, c = self.g.at.T
        drain, hollow, slope = (self.f[k][r, c].astype(float) for k in ("part_drain", "part_to_hollow", "part_slope"))
        there = np.isfinite(drain) & np.isfinite(hollow)
        fall = np.where(there, slope, 0) / (2 * self.way[way][:, None])
        return ((1000 * (own * fall + np.minimum(below * fall, down)) < self.spare[:, None] / 365.25) * there).sum(1) / np.maximum(there.sum(1), 1)


def ranged(s, of, digits=1):
    return "{:.{d}f} ({:.{d}f} to {:.{d}f})".format(of(np.arange(len(s.m))), *np.nanquantile([of(i) for i in s.draws], (0.05, 0.95)), d=digits)


def bare(s):
    """Drift with what was laid since the ice struck out, as every run through history has it."""
    laid = np.isin(s.drift, [DRIFT_UNITS.index(v) for v in LAID])
    return laid, np.where(laid, 0, s.drift)


def beside(s, on):
    """For squares `on`, the drift of the nearest land squares where the map has neither peat nor river or sea mud."""
    from scipy.spatial import cKDTree

    whole, rock = (s.f[k] for k in ("drift_unit", "rock_unit"))
    ok = np.argwhere(np.isfinite(whole) & np.isfinite(rock) & ~np.isin(np.nan_to_num(whole), [DRIFT_UNITS.index(v) for v in LAID]))
    far, k = cKDTree(ok).query(s.g.at[on], k=9)
    return far, np.nan_to_num(whole[ok[k][..., 0], ok[k][..., 1]]).astype(int)


def ground(s):
    peat = s.drift == DRIFT_UNITS.index("peat")
    laid, none = bare(s)
    print(f"{peat.sum()} of {len(peat)} squares are peat on the geology map; {100 * s.m[peat].mean():.0f} % of them mapped as peat by the soil surveys, {100 * s.m[peat].sum() / s.m.sum():.0f} % of all that is")
    far, near = beside(s, peat)
    print(f"nearest squares with other drift or none: {np.median(far[:, 0]):.1f} km in the middle, {np.quantile(far[:, 0], 0.9):.1f} at nine in ten")
    names, n = np.unique(near[:, 0], return_counts=True)
    print("drift of the nearest:", {DRIFT_UNITS[k]: round(100 * v / n.sum()) for k, v in zip(names, n, strict=True)})
    names, n = np.unique(s.rock[peat], return_counts=True)
    from wold.sources.ground import ROCK_UNITS

    print("rock under them:", {ROCK_UNITS[k]: round(100 * v / n.sum()) for k, v in sorted(zip(names, n, strict=True), key=lambda v: -v[1])})
    for way in ("lines", "mapped"):
        t = {"bare rock, as now": s.tight(none, way)}
        got = []
        for j in range(near.shape[1]):
            d = none.copy()
            d[peat] = near[:, j]
            got.append(s.tight(d, way))
        t["the drift of the nine nearest, mean"] = np.mean(got, 0)
        d = none.copy()
        d[peat] = DRIFT_UNITS.index("till")
        t["till"] = s.tight(d, way)
        for region, on in {"all": peat, "England": peat & s.england, "Scotland": peat & s.scots, "Wales": peat & s.wales}.items():
            print(f"  streams {way}, {region}, {on.sum()} squares, tight % of ground:", {k: round(100 * v[on].mean()) for k, v in t.items()}, "| peat by the surveys but not by geology:", round(100 * t["bare rock, as now"][(s.m > 0) & ~peat & {'all': np.ones(len(peat), bool), 'England': s.england, 'Scotland': s.scots, 'Wales': s.wales}[region]].mean()))
        gain = (t["the drift of the nine nearest, mean"] - t["bare rock, as now"])[peat].sum()
        print(f"  streams {way}: ground turned tight {gain:.0f} squares, {100 * gain / len(peat):.1f} points of all ground")


def cells(s, warm=True):
    q = lambda v, n: np.searchsorted(np.quantile(v, np.linspace(0, 1, n + 1)[1:-1]), v)  # noqa: E731
    k = q(s.spare, 10) * 4 + np.searchsorted([2, 5, 10], s.g.slope)
    return k * 5 + np.searchsorted([12.5, 13.5, 14.5, 15.5], s.g.warm) if warm else k


def standard(s, on, off, k, i):
    """Mapped share on `on` over that on `off`, both by the mix of cells of `on`."""
    n = k.max() + 1
    a, am, b, bm = (np.bincount(k[i], (w * v)[i], n) for w, v in ((on, 1.0), (on, s.m), (off, 1.0), (off, s.m)))
    both = (a > 0) & (b > 0)
    want = (a[both] * bm[both] / b[both]).sum()
    return am[both].sum() / a[both].sum(), want / a[both].sum()


def like(s, as_if=None):
    laid, none = bare(s)
    own, below, down = flows(s.rock, none)
    till = np.isin(none, [DRIFT_UNITS.index(v) for v in ("till", "clayey_till", "glaciolacustrine", "lacustrine", "other_diamicton")])
    slow_rock = (none == 0) & (below <= 5)
    fast_rock = (none == 0) & (below > 5)
    gravel = np.isin(none, [DRIFT_UNITS.index(v) for v in ("glaciofluvial_sand_gravel", "river_terrace", "blown_sand", "raised_beach_marine_terrace")])
    sets = {"till and lake clay over bare fast rock": (till, fast_rock), "bare slow rock over bare fast rock": (slow_rock, fast_rock), "till and lake clay over sand and gravel": (till, gravel)}
    use = ~laid & (s.g.slope < 20)
    if as_if:
        s.m = s.bog(as_if)
        print("AS IF the map were wold's own bogs,", as_if)
    for title, keep in {"every square under 20 degrees with no peat or mud on the geology map": use, "of them, 0 to 3 names": use & (s.g.lived <= 3), "England alone": use & s.england, "Scotland alone": use & s.scots}.items():
        print(title)
        for name, (a, b) in sets.items():
            a, b = (a & keep).astype(float), (b & keep).astype(float)
            if min((a * s.m).sum(), (b * s.m).sum()) < 10:
                print(f"  {name}: {a.sum():.0f} and {b.sum():.0f} squares, too few with peat")
                continue
            for warm in (False, True):
                k = cells(s, warm)
                x, y = standard(s, a, b, k, np.arange(len(k)))
                print(f"  {name}, at like rain{', slope and warmth' if warm else ' and slope'}: {a.sum():.0f} and {b.sum():.0f} squares; peat on {100 * x:.0f} for {100 * y:.0f} %; ratio " + ranged(s, lambda i, k=k, a=a, b=b: np.divide(*standard(s, a, b, k, i)), 2))


def learn(s, short=""):
    from sklearn.ensemble import HistGradientBoostingClassifier

    laid, none = bare(s)
    one = lambda v: np.column_stack([v == k for k in np.unique(v)]).astype(float)  # noqa: E731
    own, below, down = flows(s.rock, none)
    ground = np.column_stack([one(s.rock), one(none), np.log10(own + 1e-3), np.log10(below + 1e-3), np.log10(np.minimum(down, 1e3) + 1e-6), s.tight(none), s.tight(none, "lines")])
    base = np.column_stack([s.rain, s.spare, s.summer, s.g.slope, s.way["hollow"], s.way["lines"]])
    lived = np.column_stack([np.log1p(s.g.lived), np.log1p(s.g.far)])
    warm = s.g.warm[:, None]
    grown = np.column_stack([s.bog(v) for v in ("evaporation-peat/working-sun.npz", "evaporation-peat/working-sun-streams.npz", "finer-peat/working-usual.npz", "finer-peat/default-usual.npz")])
    nation = np.column_stack([s.england, s.wales]).astype(float)
    sets = {
        "rain and slope": [base], "+ rock and drift": [base, ground], "+ warmth": [base, warm], "+ settlement": [base, lived], "+ whose map": [base, nation], "+ wold's bogs": [base, grown],
        "+ warmth, settlement": [base, warm, lived], "+ warmth, settlement, rock and drift": [base, warm, lived, ground], "+ warmth, settlement, wold's bogs": [base, warm, lived, grown],
        "+ all but the bogs": [base, warm, lived, ground, nation], "+ all": [base, warm, lived, ground, nation, grown],
    }  # fmt: skip
    if short:  # is it how fast the ground drains, or what it is called?
        speed, names = ground[:, -5:], ground[:, :-5]
        sets = {"rain and slope": [base], "+ warmth, settlement": [base, warm, lived], "+ how fast the ground drains": [base, speed], "+ names of rock and drift": [base, names],
                "+ warmth, settlement, how fast": [base, warm, lived, speed], "+ warmth, settlement, names": [base, warm, lived, names]}  # fmt: skip
    folds = np.random.default_rng(3).permutation(len(s.of)) % 10
    fold = np.empty(len(s.m), int)
    for j, i in zip(folds, s.of, strict=True):
        fold[i] = j
    got = {}
    for name, x in sets.items():
        x, p = np.column_stack(x), np.zeros(len(s.m))
        for j in range(10):
            for seed in range(3):
                h = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=5.0, max_features=0.5, random_state=seed).fit(x[fold != j], s.m[fold != j])
                p[fold == j] += h.predict_proba(x[fold == j])[:, 1] / 3
        got[name] = p

    def right(p, i):
        n = int(s.m[i].sum())
        return 100 * s.m[i][np.argsort(-p[i], kind="stable")[:n]].mean()

    def surprise(p, i):
        q = np.clip(p[i], 1e-4, 1 - 1e-4)
        return -np.mean(s.m[i] * np.log(q) + (1 - s.m[i]) * np.log(1 - q))

    first = got["rain and slope"]
    where = {"all": np.ones(len(s.m), bool), "0 to 3 names, under 20 degrees": (s.g.lived <= 3) & (s.g.slope < 20), "England": s.england, "Scotland": s.scots}
    if short:
        where["no peat or mud on the geology map"] = ~laid
    for title, on in where.items():
        print(f"{title}, {on.sum()} squares, {100 * s.m[on].mean():.1f} % mapped. % right in the mapped amount, learnt on other blocks; more than rain and slope; surprise less than theirs, %")
        for name, p in got.items():
            keep = lambda i, on=on: i[on[i]]  # noqa: E731
            print(f"  {name}: {right(p, np.flatnonzero(on)):.1f}; " + ranged(s, lambda i, p=p: right(p, keep(i)) - right(first, keep(i))) + "; " + ranged(s, lambda i, p=p: 100 * (1 - surprise(p, keep(i)) / surprise(first, keep(i)))))
    a = got["+ warmth, settlement"]
    if short:
        for name in ("how fast", "names"):
            print(f"{name}, on top of warmth and settlement, points right:", ranged(s, lambda i, b=got[f"+ warmth, settlement, {name}"]: right(b, i) - right(a, i)))
        return
    b = got["+ warmth, settlement, rock and drift"]
    print("rock and drift on top of warmth and settlement, points right:", ranged(s, lambda i: right(b, i) - right(a, i)), "| warmth and settlement on top of rock and drift:", ranged(s, lambda i: right(b, i) - right(got["+ rock and drift"], i)))
    print("wold's bogs on top of warmth and settlement:", ranged(s, lambda i: right(got["+ warmth, settlement, wold's bogs"], i) - right(a, i)))


def peat(s):
    d = np.load(peat_deep.OUT)
    print("peat_deep.npz:", {k: d[k].shape for k in d.files})
    for name in ("finer-peat/default-usual.npz", "evaporation-peat/default-sun.npz", "finer-peat/working-usual.npz", "evaporation-peat/working-sun.npz", "evaporation-peat/working-sun-streams.npz"):
        print(name, "bog % of ground from 0.1, 0.3, 0.4, 0.5, 1 m:", {k: [round(100 * float(s.bog(name, v)[on].mean()), 1) for v in (0.1, 0.3, 0.4, 0.5, 1.0)] for k, on in {"all": s.m >= 0, "England": s.england, "Wales": s.wales, "Scotland": s.scots}.items()})
    print("mapped:", {k: (int(on.sum()), round(100 * float(s.m[on].mean()), 1)) for k, on in {"all": s.m >= 0, "England": s.england, "Wales": s.wales, "Scotland": s.scots}.items()})


def people(s):
    k, flat = cells(s), s.g.slope < 20
    empty = ((s.g.lived <= 3) & flat).astype(float)
    n = k.max() + 1

    def lent(i, top=0):
        a, am = np.bincount(k[i], empty[i], n), np.bincount(k[i], (empty * s.m)[i], n)
        rate = np.where(a >= 5, am / np.maximum(a, 1), np.nan)[k[i]]
        full = np.isfinite(rate) & (empty[i] == 0) & flat[i]
        return 100 * np.where(full, rate, s.m[i]).mean(), 100 * full.mean()

    ring = s.g.far <= np.quantile(s.g.far[flat], empty[flat].mean())
    print(f"mapped {100 * s.m.mean():.1f} % of squares. Settled squares lent the peat of empty ones of like rain, slope and warmth: " + ranged(s, lambda i: lent(i)[0]) + f"; squares lent {lent(np.arange(len(k)))[1]:.0f} %")
    for name, on in {"England": s.england, "Wales": s.wales, "Scotland": s.scots}.items():
        i = np.flatnonzero(on)
        print(f"  {name}: {100 * s.m[i].mean():.1f} to {lent(i)[0]:.1f} by its own empty squares")
    empty = (ring & flat).astype(float)
    print("empty by the ring 3 to 7 km off, the square's own ground left out: " + ranged(s, lambda i: lent(i)[0]) + f"; squares lent {lent(np.arange(len(k)))[1]:.0f} %; England {lent(np.flatnonzero(s.england))[0]:.1f}")


def clay(wells, store, units, lines, least="0"):
    """Can water that leaves sideways by furrows stand in for the leak that the clay wells ask for? One tight layer, 0.1 mm a day at 0.5 m.
    `least`: m of water over the layer before a tube is taken to show any. By wet_days.py a film counts, and only a leak ends a film."""
    from dataclasses import replace

    import wet_layer as wl

    from wold.engine import core

    wl.LEAKS, wl.DEPTHS = (1.5, 0.1), (0.5,)
    j = wl.Judge(wells, store, units, lines)
    if float(least):
        core.EMPTY_MM = 1000 * 0.07 * float(least)  # read by wet_days.Side.days alone from here on: the engine is compiled
        j.grid = {k: j.told(k) for k in j.grid}
    arms, s, p = {"leak 1.5, wold's streams": j.grid[1.5, 0.5], "leak 0.1, wold's streams": j.grid[0.1, 0.5]}, j.s, j.s.p
    for k in (None, 0.3, 0.81, 3.0):
        for length in (10.0, 20.0, 50.0):
            full = lambda v, p=p: np.full(p.area.shape, v)  # noqa: E731
            s.p = replace(p, slab_length=full(length), **({} if k is None else {"slab_k": full(k)}))
            arms[f"leak 0.1, {k or 'texture'} m a day, {length:.0f} m"] = j.told((0.1, 0.5))
            s.p = p
    wl.tell(j, j.seen, {"wold as it is": j.wold, **arms})


if __name__ == "__main__":
    if sys.argv[1] == "clay":
        sys.exit(clay(*sys.argv[2:7]))
    {"ground": ground, "like": like, "learn": learn, "peat": peat, "people": people}[sys.argv[1]](Squares(*sys.argv[2:5]), *sys.argv[5:])
