"""Bogs already grown, judged on ground that few people settled (wild_judge.yaml). Nothing is grown. Build squares of the peat map alone.

NAMES is the folder of OS Open Names' csv files; OUT is wold's out folder with the grown bogs.
uv run python experiments/wild_judge.py lived NAMES OUT     entries by square km; once
uv run python experiments/wild_judge.py count OUT           squares, bog and warm bog by class. No mapped peat
uv run python experiments/wild_judge.py made OUT            what the marks say of made-up maps. No mapped peat
uv run python experiments/wild_judge.py score OUT PART      PART: national, sample, places, steep; a minute each
uv run python experiments/wild_judge.py after OUT           looked at after the marks"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import peat_sample

ROOT = Path(__file__).parents[1]
KEPT, LINE, STEEP, DRAWS = ROOT / "out/wild/lived.npz", 14.5, 20.0, 400
CLASSES = {"0": (0, 0), "1 to 3": (1, 3), "4 to 12": (4, 12), "13 or more": (13, 1e9)}
NATIONAL = {"nation-sea-open": "nation-sea-open/out/peat-nation/nation-sea-open.npz", "nation-washes, coast rain": "peat-nation-a1ade48-coast/nation-washes-3.0-lakes.npz"}
SAMPLE = {"usual, warmth": "finer-peat/default-usual.npz", "usual, sun": "evaporation-peat/default-sun.npz", "usual, sun, burns": "evaporation-peat/default-sun-streams.npz",
          "parts, warmth": "finer-peat/working-usual.npz", "parts, sun": "evaporation-peat/working-sun.npz", "parts, sun, burns": "evaporation-peat/working-sun-streams.npz"}  # fmt: skip


def lived(names, _out=None):
    """Postcodes, named roads and settlements by square km, as the naturalist counted them."""
    v = np.zeros((1300, 720))
    for p in Path(names).glob("*.csv"):
        with open(p, encoding="utf-8-sig") as f:
            for q in csv.reader(f):
                x, y = int(float(q[8]) // 1000), int(float(q[9]) // 1000)
                if 0 <= x < 718 and 0 <= y < 1298 and (q[7] in ("Postcode", "Named Road") or q[6] == "populatedPlace"):
                    v[y, x] += 1
    np.savez_compressed(KEPT, lived=v.astype("i4"))


def around(v, half):
    """Sum over the square of 2 half + 1 km round each cell."""
    c = np.pad(v, ((half + 1, half), (half + 1, half))).cumsum(0).cumsum(1)
    w = 2 * half + 1
    return c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]


class Ground:
    """The build squares, by the inputs of the newest national run."""

    def __init__(self, out, only=None):
        self.out = Path(out)
        with np.load(self.out / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
            at = z["at"]
            s = peat_sample.built(at) if only is None else only
            self.square, self.at = s, at[s]
            self.tan, self.warm = z["p_slope"][s, 0].astype(float), z["k_tas"][s].max(1).astype(float)
            pr = z["k_pr"][s].sum(1).astype(float)
            self.spare, sun = pr - z["k_pet"][s].sum(1), pr - z["k_sun"][s].sum(1)
        self.slope = np.degrees(np.arctan(self.tan))
        self.drained = sun - 365_250 * 2.1 * self.tan / (2 * 140)  # pit_layer.py's harder rival
        self.block = peat_sample.block(self.at, 50)
        with np.load(KEPT) as z:
            v = z["lived"].astype(float)
        n, e = 1229 - self.at[:, 0], self.at[:, 1]
        self.lived = around(v, 1)[n, e]
        self.far = (around(v, 7) - around(v, 2))[n, e]  # the ring 3 to 7 km off: the square's own ground is not in it

    def mapped(self):
        with np.load(ROOT / "checks/data/peat_map.npz") as m:
            r, c = self.at.T
            assert (m["part"][r, c] == 1).all()
            return (m["percent"][r, c] >= 50).astype(float)

    def national(self):
        for name, path in NATIONAL.items():
            with np.load(self.out / path) as z:
                yield name, (z["bog"][-1, 0, self.square] >= 10).astype(float)

    def sample(self):
        for name, path in SAMPLE.items():
            with np.load(self.out / path) as z:
                assert (z["square"] == np.arange(len(self.square))).all()  # by place in peat_sample.npz
                b = z["bog"][-1]
            yield name, (b >= 0.1).astype(float) if b.ndim == 1 else np.nan_to_num(b >= 0.1).mean(1)


class Judge:
    """Shares, leads and floors over the squares `on`, whole and for blocks drawn again. Weights are how often a block came up."""

    def __init__(self, g, on, seed=1):
        self.g, self.i = g, np.flatnonzero(on)
        rng, many = np.random.default_rng(seed), g.block.max() + 1
        self.w = np.vstack([np.ones(many), [np.bincount(rng.integers(many, size=many), minlength=many) for _ in range(DRAWS)]])[:, g.block[self.i]].astype("f4")
        self.like = self.alike(g.spare[self.i], g.slope[self.i])

    @staticmethod
    def alike(spare, slope, many=12):
        """Squares of like spare rain and like slope."""
        a = np.searchsorted(np.quantile(spare, np.linspace(0, 1, many + 1)[1:-1]), spare)
        return a * 4 + np.searchsorted([3, 6, 12], slope)

    def share(self, bog, m):
        return (self.w * (bog * m)).sum(1) / np.maximum((self.w * bog).sum(1), 1e-9)

    def rival(self, bog, m, by, among=None):
        """Share mapped of the ground highest in `by`, as much of it as there is bog."""
        o = np.argsort(-by, kind="stable")
        w = self.w[:, o] if among is None else self.w[:, o] * among[o]
        take = np.clip((self.w * bog).sum(1)[:, None] - np.cumsum(w, 1) + w, 0, w)
        return (take * m[o]).sum(1) / np.maximum(take.sum(1), 1e-9)

    def floor(self, bog, m):
        """What the same amount of bog names right if laid by lot among squares of like rain and slope: worked out, not drawn."""
        k = self.like.max() + 1
        got = np.empty(len(self.w))
        for d, w in enumerate(self.w):
            n, b, p = (np.bincount(self.like, w * v, k) for v in (1.0, bog, m))
            got[d] = (b * p / np.maximum(n, 1e-9)).sum() / max(b.sum(), 1e-9)
        return got

    def cut(self, bog, m, hot):
        """Mapped share of the bog the line strips, less that of as much bog stripped from the driest end. Under 0: the line chooses better than rain does."""
        gone = self.w * (bog * hot)
        o = np.argsort(self.g.spare[self.i], kind="stable")
        w = (self.w * bog)[:, o]
        dry = np.clip(gone.sum(1)[:, None] - np.cumsum(w, 1) + w, 0, w)
        amount = np.maximum(gone.sum(1), 1e-9)
        return np.where(gone.sum(1) > 0, (gone * m).sum(1) / amount - (dry * m[o]).sum(1) / amount, np.nan), np.where(gone.sum(1) > 0, (gone * m).sum(1) / amount, np.nan)

    def ratio(self, bog, m, hot, cool):
        """Mapped share on warm bog over that on bog a degree cooler, both by the warm bog's own mix of rain and slope. 1: warmth does nothing."""
        k, got = self.like.max() + 1, np.full(len(self.w), np.nan)
        for d, w in enumerate(self.w):
            a, am, b, bm = (np.bincount(self.like, w * bog * v, k) for v in (hot, hot * m, cool, cool * m))
            both = (a > 0) & (b > 0)
            if both.any():
                want = (a[both] * bm[both] / b[both]).sum()
                got[d] = am[both].sum() / want if want > 0 else np.nan
        return got


def say(v, times=100, digits=1):
    low, high = np.nanquantile(v[1:], (0.05, 0.95)) if np.isfinite(v[1:]).sum() > 20 else (np.nan, np.nan)
    return f"{times * v[0]:+.{digits}f} ({times * low:+.{digits}f} to {times * high:+.{digits}f})"


def tell(j, bog, m, name):
    g, i = j.g, j.i
    b, y, hot = bog[i], m[i], (g.warm[i] > LINE).astype(float)
    cool, near = 1 - hot, ((g.warm[i] > LINE - 1) & (g.warm[i] <= LINE)).astype(float)
    if b.sum() < 20 or y.sum() < 20:
        return print(f"  {name}: {len(i)} squares, {b.sum():.0f} of bog, {y.sum():.0f} mapped: too few")
    right, wet, low = j.share(b, y), j.rival(b, y, g.spare[i]), j.floor(b, y)
    c = b * cool
    right2, wet2, low2 = j.share(c, y), j.rival(c, y, g.spare[i]), j.floor(c, y)
    amount, had = (j.w * b).sum(1), (j.w * y).sum(1)
    most = np.minimum(1, had / amount) - wet
    print(f"  {name}: {len(i)} squares, bog {100 * b.mean():.1f} %, mapped {100 * y.mean():.1f} %; right {100 * right[0]:.1f}, wrong {100 * (1 - right[0]):.1f}, missed {100 * (1 - (b * y).sum() / y.sum()):.1f}")
    print(f"     lead over the wettest {say(right - wet)}, at most {100 * most[0]:+.1f}; over rain less what slope drains {say(right - j.rival(b, y, g.drained[i]))}; over lot among like rain and slope {say(right - low)}")
    if (b * hot).sum() < 10:
        return print(f"     the line strips {(b * hot).sum():.0f}: too few")
    diff, own = j.cut(b, y, hot)
    print(f"     WITH THE LINE LAID OVER: bog {100 * c.mean():.1f} %, right {100 * right2[0]:.1f}, missed {100 * (1 - (c * y).sum() / y.sum()):.1f}; lead {say(right2 - wet2)}, over the wettest cool ground {say(right2 - j.rival(c, y, g.spare[i], cool))}, "
          f"over cool ground less what slope drains {say(right2 - j.rival(c, y, g.drained[i], cool))}, over lot {say(right2 - low2)}; lead gained {say(right2 - wet2 - right + wet)}")  # fmt: skip
    print(f"     what it strips: {(b * hot).sum():.0f} squares, mapped {100 * own[0]:.0f} %; less as much stripped from the driest {say(diff)}; warm over a degree cooler, like rain and slope {say(j.ratio(b, y, hot, near), 1, 2)}")


def classes(v, flat):
    yield "all", flat
    for name, (lo, hi) in CLASSES.items():
        yield name, flat & (v >= lo) & (v <= hi)
    yield "0 to 3", flat & (v <= 3)


def expected(g):
    """How lived-in a square would be by warmth, slope and the ring round it alone, learnt on dry ground, under 150 mm to spare, where no blanket bog can have kept people off."""
    x = np.column_stack([np.ones(len(g.warm)), g.warm, np.minimum(g.slope, 20), np.minimum(g.slope, 20) ** 2, np.log1p(g.far)])
    dry = g.spare < 150
    w = np.linalg.lstsq(x[dry], np.log1p(g.lived[dry]), rcond=None)[0]
    print("log of entries on dry ground by: a constant, degC, slope, slope squared, log of the ring:", w.round(3), f"r2 {1 - np.var(np.log1p(g.lived[dry]) - x[dry] @ w) / np.var(np.log1p(g.lived[dry])):.2f}")
    return x @ w


def fourths(v, like):
    """`v` cut in classes that hold as many squares as the true classes do, emptiest first."""
    rank = np.empty(len(v))
    rank[np.argsort(v, kind="stable")] = np.arange(len(v))
    edges = np.cumsum([((like >= a) & (like <= b)).sum() for a, b in CLASSES.values()])
    return np.array([0, 1, 4, 13])[np.minimum(np.searchsorted(edges, rank, side="right"), 3)]


def count(out):
    for name, g, sets in (("national", Ground(out), Ground.national), ("sample", Ground(out, np.load(peat_sample.PICKED)["square"]), Ground.sample)):
        flat, hot = g.slope < STEEP, g.warm > LINE
        for title, b in sets(g):
            print(f"{name}, {title}: " + "; ".join(f"{k}: {q.sum()} squares, bog {b[q].sum():.0f}, warm bog {b[q & hot].sum():.0f} in {len(set(g.block[q & hot & (b > 0)]))} blocks" for k, q in classes(g.lived, flat)) + f"; steep {(~flat).sum()}")
        remote = fourths(g.far, g.lived)
        print("   squares by class, against class by the ring 3 to 7 km off:", [[int(((remote == a) & (g.lived >= lo) & (g.lived <= hi)).sum()) for lo, hi in CLASSES.values()] for a in (0, 1, 4, 13)])


def made(out):
    """Maps made up: peat by rain and by how lived-in, blocks unlike one another, and warmth doing nothing, or a third, or nearly all. How often would the marks say so?"""
    g = Ground(out)
    bog, flat, hot, rng = dict(g.national())["nation-washes, coast rain"], g.slope < STEEP, g.warm > LINE, np.random.default_rng(2)
    base = np.clip(-1.5 + 0.0018 * g.spare - 0.10 * g.slope, -4, 2) - 0.6 * np.log1p(np.minimum(g.lived, 20)) + 1.2
    js = {k: Judge(g, q) for k, q in classes(g.lived, flat) if k in ("0", "0 to 3", "13 or more")}
    for v in js.values():
        v.w = v.w[:120]
    for title, kept in {"warmth does nothing": 1.0, "leaves two thirds": 0.67, "leaves a third": 0.33, "leaves a tenth": 0.1}.items():
        said = {k: [] for k in js}
        for _ in range(25):
            chance = 1 / (1 + np.exp(-(base + rng.normal(0, 0.8, g.block.max() + 1)[g.block])))
            m = (rng.random(len(base)) < chance * np.where(hot, kept, 1)).astype(float)
            for k, j in js.items():
                y, h = m[j.i], hot[j.i].astype(float)
                near = ((g.warm[j.i] > LINE - 1) & ~hot[j.i]).astype(float)
                a, r = j.cut(bog[j.i], y, h)[0], j.ratio(bog[j.i], y, h, near)
                said[k].append((np.nanquantile(a[1:], 0.95) < 0, np.nanquantile(r[1:], 0.95) < 1, r[0], np.nanquantile(r[1:], 0.95) - np.nanquantile(r[1:], 0.05), r[0] < 0.67))
        print(f"{title}: " + "; ".join(f"{k}: cut beats rain's {np.mean([s[0] for s in v]):.0%}, ratio clear under 1 {np.mean([s[1] for s in v]):.0%}, ratio {np.mean([s[2] for s in v]):.2f}, its range {np.mean([s[3] for s in v]):.2f} wide, under two thirds {np.mean([s[4] for s in v]):.0%}" for k, v in said.items()), flush=True)


def score(out, part):
    if part == "sample":
        g = Ground(out, np.load(peat_sample.PICKED)["square"])
        m, sets = g.mapped(), g.sample()
    else:
        g = Ground(out)
        m, sets = g.mapped(), g.national()
    flat = g.slope < STEEP
    if part == "steep":
        for title, b in sets:
            print(title)
            for k, q in classes(g.lived, ~flat):
                tell(Judge(g, q), b, m, "steep, " + k)
        return
    if part == "places":
        b = dict(sets)["nation-washes, coast rain"]
        for title, v in {"class by the ring 3 to 7 km off": fourths(g.far, g.lived), "class by what dry ground of like warmth, slope and ring holds": fourths(expected(g), g.lived)}.items():
            print(title)
            for k, q in classes(v, flat):
                tell(Judge(g, q), b, m, k)
        return
    js = {k: Judge(g, q) for k, q in classes(g.lived, flat)}
    for title, b in sets:
        print(title)
        for k, j in js.items():
            tell(j, b, m, k)
        if part == "national":
            a, z = js["0"], js["13 or more"]
            both = [j.share(b[j.i], m[j.i]) - j.rival(b[j.i], m[j.i], g.spare[j.i]) for j in (a, z)]
            print("  lead on empty ground less that on settled", say(both[0] - both[1]))


def after(out):
    """After the marks: does the ratio on empty ground hang on the degrees taken, the north against the south, height, the block, or one place?"""
    g = Ground(out)
    m, b = g.mapped(), dict(g.national())["nation-washes, coast rain"]
    with np.load(g.out / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        rain = z["k_pr"][g.square].sum(1)
    north = 1229 - g.at[:, 0] >= 560
    flat, empty = g.slope < STEEP, g.lived == 0

    def one(title, on, bog=b, lo=LINE, hi=99.0, below=1.0):
        j = Judge(g, on)
        i = j.i
        h, c = ((g.warm[i] > lo) & (g.warm[i] <= hi)).astype(float), ((g.warm[i] > lo - below) & (g.warm[i] <= lo)).astype(float)
        y, v = m[i], bog[i]
        r = j.ratio(v, y, h, c)
        plain = [(v * k * y).sum() / max((v * k).sum(), 1) for k in (h, c)]
        print(f"  {title}: warm {(v * h).sum():.0f}, mapped {100 * plain[0]:.0f} %; cooler {(v * c).sum():.0f}, {100 * plain[1]:.0f} %; ratio as it stands {plain[0] / max(plain[1], 1e-9):.2f}, at like rain and slope {say(r, 1, 2)}", flush=True)

    whole = np.ones(len(b))
    for k, q in {"no entries": empty, "0 to 3": g.lived <= 3}.items():
        print(k)
        one("bog, as marked", flat & q)
        one("bog, 14.5 to 15.5 alone", flat & q, hi=15.5)
        one("the naturalist's ground, bog or not: 400 mm to spare, under 12 degrees, to 15.5", q & (g.spare >= 400) & (g.slope < 12), whole, hi=15.5)
        one("north of 560 km", flat & q & north)
        one("south of it", flat & q & ~north)
        one("a line where none is drawn: 13.5", flat & q, lo=13.5, hi=14.5)
        one("a line where none is drawn: 12.5", flat & q, lo=12.5, hi=13.5)
    on = flat & empty & (b > 0) & (g.warm > LINE)
    print("warm bog on empty ground, by 50 km block, south-west corner, km: squares, mapped")
    for k in np.unique(g.block[on]):
        q = on & (g.block == k)
        if q.sum() >= 8:
            print("  ", int(g.at[q, 1].min() // 50 * 50), int((1229 - g.at[q, 0]).min() // 50 * 50), int(q.sum()), int(m[q].sum()), f"rain {np.median(rain[q]):.0f}")


if __name__ == "__main__":
    KEPT.parent.mkdir(parents=True, exist_ok=True)
    globals()[sys.argv[1]](*sys.argv[2:])
