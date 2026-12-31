"""Bogs held against deep peat alone, nation by nation, and what warmth stands for (leak_rivals.yaml, second round). Nothing is grown.

OUT, STORE, COUNTRIES as leak_rivals.py. WOLD_RAW_PATH set for the soil map of Scotland. HOLD is blocks or regions, MAP is map or deep.
uv run --with scikit-learn python experiments/leak_rivals_deep.py target OUT STORE COUNTRIES              how much of each nation is deep peat, and how much bog is grown
uv run --with scikit-learn python experiments/leak_rivals_deep.py sets OUT STORE COUNTRIES                what each saved set of bogs adds to a learnt guess at deep peat
uv run --with scikit-learn python experiments/leak_rivals_deep.py warmth OUT STORE COUNTRIES HOLD MAP     each stand-in for warmth, added first, in order and last"""

import sys

import leak_rivals as lr
import numpy as np
import peat_deep
from peat_missed import scottish_soils

from wold.sources import Raw

BOGS = {"usual, warmth": "finer-peat/default-usual.npz", "usual, sun": "evaporation-peat/default-sun.npz", "usual, sun, streams": "evaporation-peat/default-sun-streams.npz",
        "working, warmth": "finer-peat/working-usual.npz", "working, sun": "evaporation-peat/working-sun.npz", "working, sun, streams": "evaporation-peat/working-sun-streams.npz"}  # fmt: skip
LINE, SEEDS = 14.5, 3


class Deep(lr.Squares):
    def __init__(self, *paths):
        super().__init__(*paths)
        r, c = self.g.at.T
        with np.load(lr.peat_sample.PICKED) as q:
            assert (q["at"] == self.g.at).all()
        m = np.load(lr.wild_judge.ROOT / "checks/data/peat_map.npz")
        assert (m["part"][r, c] == 1).all()
        self.percent = m["percent"][r, c] / 100
        z = np.load(peat_deep.OUT)
        where = {tuple(v): n for n, v in enumerate(z["at"])}
        self.row = np.array([where.get(tuple(v), -1) for v in self.g.at])
        self.cut = {d: np.where(self.row >= 0, z["share"][self.row, k], 0.0) for k, d in enumerate(peat_deep.CUTS)}
        self.ok = ~(self.england & peat_deep.shut(self.g.at))
        soil = scottish_soils(Raw.default(download=False))
        self.peats, self.peaty = (soil[k][r, c] for k in ("peat", "peaty top"))
        self.known = self.ok & (~self.scots | np.isfinite(self.peats))
        self.deep = np.select([self.england, self.wales], [self.cut[0.4], self.percent], np.nan_to_num(self.peats))
        self.nations = {"England": self.england, "Wales": self.wales, "Scotland": self.scots}

    def grown(self, name):
        south, north = (self.bog(name, d) for d in (0.4, 0.5))
        return np.where(self.scots, north, south)


def target(s):
    on, scots = s.known, s.scots
    print(f"{on.sum()} of {len(on)} squares judged; {(~s.ok).sum()} left out for sealed probes, {(scots & ~np.isfinite(s.peats)).sum()} off the soil map")
    share = lambda v: {k: round(100 * float(v[on & i].mean()), 1) for k, i in {**s.nations, "all": on}.items()}  # noqa: E731
    print("half-peat squares on the map as used:", share(s.m), "| by ground:", share(s.percent))
    print("deep by ground:", share(s.deep), "| " + ", ".join(f"{100 * v:.1f}" for v in np.nanquantile([s.deep[i][on[i]].mean() for i in s.draws], (0.05, 0.95))), "by redrawn blocks | squares half deep:", share(s.deep >= 0.5))
    unread = s.england & (s.row < 0)
    for text, v in {"England cut at 0.3": np.where(s.england, s.cut[0.3], s.deep), "England cut at 0.5": np.where(s.england, s.cut[0.5], s.deep), "unread English squares' peat all deep": np.where(unread, s.percent, s.deep),
                    "Scotland's peaty tops half deep": np.where(scots, s.deep + np.nan_to_num(s.peaty) / 2, s.deep), "Scotland's peaty tops by themselves": np.where(scots, np.nan_to_num(s.peaty), 0)}.items():  # fmt: skip
        print(f"  {text}:", share(v))
    for name, path in BOGS.items():
        b = s.grown(path)
        print(f"grown, {name}: deep", share(b), "| of 0.1 m or more", share(s.bog(path)), "| deep, none where the warmest month is over 14.5", share(np.where(s.g.warm > LINE, 0, b)))


def held(s, how):
    from sklearn.cluster import KMeans

    if how == "regions":
        return KMeans(8, n_init=10, random_state=0).fit_predict(s.g.at.astype(float))
    fold, out = np.random.default_rng(3).permutation(len(s.of)) % 10, np.empty(len(s.m), int)
    for j, i in zip(fold, s.of, strict=True):
        out[i] = j
    return out


def learnt(x, t, fold):
    from sklearn.ensemble import HistGradientBoostingClassifier

    x, p = np.column_stack(x), np.zeros(len(t))
    for j in np.unique(fold):
        for seed in range(SEEDS):
            h = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=5.0, max_features=0.5, random_state=seed)
            p[fold == j] += h.fit(x[fold != j], t[fold != j]).predict_proba(x[fold == j])[:, 1] / SEEDS
    return p


def right(p, t, i):
    return 100 * t[i][np.argsort(-p[i], kind="stable")[: int(t[i].sum())]].mean() if t[i].any() else np.nan


class Judge:
    """Points right in equal amount, on squares `on`, by redrawn blocks; and region by region, each in its own amount."""

    def __init__(self, s, t, on, fold):
        self.s, self.t, self.on, self.fold, self.got = s, t, on, fold, {}

    def learn(self, name, x):
        p = np.full(len(self.t), np.nan)
        p[self.on] = learnt([np.asarray(v, float).reshape(len(self.t), -1)[self.on] for v in x], self.t[self.on], self.fold[self.on])
        self.got[name] = p

    def score(self, a, i):
        return right(self.got[a], self.t, i[self.on[i]])

    def gain(self, a, b):
        return lr.ranged(self.s, lambda i: self.score(a, i) - self.score(b, i))

    def inside(self, a, b=None):
        """Each held-out part in its own amount: squares gained of all mapped, in points, and in how many parts it gains or loses."""
        d, n = [], []
        for j in np.unique(self.fold[self.on]):
            i = np.flatnonzero(self.fold == j)
            k = self.t[i[self.on[i]]].sum()
            if k:
                d.append((self.score(a, i) - (self.score(b, i) if b else 0)) * k), n.append(k)
        return f"{np.sum(d) / np.sum(n):.1f}" + (f", up in {np.sum(np.array(d) > 0)} and down in {np.sum(np.array(d) < 0)} of {len(d)}" if b else "")


def parts(s):
    r, c = s.g.at.T
    _, none = lr.bare(s)
    own, below, down = lr.flows(s.rock, none)
    speed = np.column_stack([np.log10(own + 1e-3), np.log10(below + 1e-3), np.log10(np.minimum(down, 1e3) + 1e-6), s.tight(none), s.tight(none, "lines")])
    with np.load(s.g.out / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        t = z["k_tas"][s.g.square].astype(float)
    middle, day = (np.arange(-1, 13) + 0.5) * 365.25 / 12, np.arange(365) + 0.5
    season = np.array([(np.interp(day, middle, np.r_[v[-1], v, v[0]]) > 5).sum() for v in t])
    land = np.nan_to_num(s.f["land_fraction"]) > 0.5
    west = np.cumsum(land, 1)[r, c]
    return {"start": np.column_stack([s.rain, s.g.slope, s.way["hollow"], s.way["lines"]]), "dryness": s.summer, "season": season, "height": s.high, "July": s.g.warm, "west coast": west, "latitude": -r,
            "lived": np.column_stack([np.log1p(s.g.lived), np.log1p(s.g.far)]), "speed": speed, "first round's start": np.column_stack([s.rain, s.spare, s.summer, s.g.slope, s.way["hollow"], s.way["lines"]])}  # fmt: skip


ORDER = ("dryness", "season", "height", "July", "west coast", "latitude")
GROUPS = {"water (dryness)": ORDER[:1], "warmth (season, height, July)": ORDER[1:4], "place (coast, latitude)": ORDER[4:]}


def warmth(s, hold, which):
    v, fold = parts(s), held(s, hold)
    deep = which == "deep"
    j = Judge(s, (s.deep >= 0.5).astype(float) if deep else s.m, s.known if deep else np.ones(len(s.m), bool), fold)
    print(f"held out: {hold}, {len(np.unique(fold))}; {which}, {int(j.t[j.on].sum())} of {j.on.sum()} squares", "| peat squares by part held out:", [int(j.t[j.on & (fold == k)].sum()) for k in np.unique(fold)])
    if hold == "regions":
        print("  their middles, km east and north:", [(round(float(s.g.at[fold == k, 1].mean())), round(1229 - float(s.g.at[fold == k, 0].mean()))) for k in range(8)])
    print("  how the stand-ins go together, rank by rank:", {f"{a} and {b}": round(float(np.corrcoef(*(np.argsort(np.argsort(v[k])) for k in (a, b)))[0, 1]), 2) for n, a in enumerate(ORDER) for b in ORDER[n + 1 :]})

    def tell(text, a, b):
        print(f"  {text}: {j.gain(a, b)} | within each part held out {j.inside(a, b)}", flush=True)

    j.learn("start", [v["start"]])
    j.learn("all", [v["start"], *(v[k] for k in ORDER)])
    every = np.arange(len(s.m))
    print(f"  start {j.score('start', every):.1f} right, within {j.inside('start')}; all six {j.score('all', every):.1f}, within {j.inside('all')}")
    was = "start"
    for n, k in enumerate(ORDER, 1):
        j.learn(f"first {k}", [v["start"], v[k]])
        j.learn(f"last {k}", [v["start"], *(v[q] for q in ORDER if q != k)])
        j.learn(f"to {k}", [v["start"], *(v[q] for q in ORDER[:n])])
        tell(f"{k}, first", f"first {k}", "start")
        tell(f"{k}, in order", f"to {k}", was)
        tell(f"{k}, last", "all", f"last {k}")
        was = f"to {k}"
    for name, g in GROUPS.items():
        j.learn(f"only {name}", [v["start"], *(v[q] for q in g)])
        j.learn(f"no {name}", [v["start"], *(v[q] for q in ORDER if q not in g)])
        tell(f"{name}, first", f"only {name}", "start")
        tell(f"{name}, last", "all", f"no {name}")
    j.learn("dry and warm", [v["start"], *(v[q] for q in ORDER[:4])])
    j.learn("dry", [v["start"], v["dryness"]])
    tell("the warmth group on top of dryness", "dry and warm", "dry")
    a = [v["first round's start"], v["July"], v["lived"]]
    j.learn("round one", a)
    j.learn("round one, speed", [*a, v["speed"]])
    j.learn("round one, place", [*a, v["west coast"], v["latitude"]])
    j.learn("round one, place, speed", [*a, v["west coast"], v["latitude"], v["speed"]])
    j.learn("round one's start", a[:1])
    j.learn("round one's start, speed", [a[0], v["speed"]])
    tell("drainage speed on rain and slope as the first round had them", "round one's start, speed", "round one's start")
    tell("drainage speed on top of warmth and settlement", "round one, speed", "round one")
    tell("drainage speed on top of warmth, settlement and place", "round one, place, speed", "round one, place")
    tell("warmth and settlement on top of drainage speed", "round one, speed", "round one's start, speed")


def sets(s):
    v, j = parts(s), None
    j = Judge(s, (s.deep >= 0.5).astype(float), s.known, held(s, "blocks"))
    base = [v["first round's start"], v["July"], v["lived"]]
    j.learn("guess", base)
    j.got |= {"wettest": s.g.wet if hasattr(s.g, "wet") else s.spare, "harder": s.g.drained}
    where = {"all": s.m >= 0, **s.nations}
    print("deep squares right in equal amount, wettest | less what slope drains | learnt:", {k: [round(right(j.got[a], j.t, np.flatnonzero(on & s.known)), 1) for a in ("wettest", "harder", "guess")] for k, on in where.items()})
    for name, path in BOGS.items():
        b = s.grown(path)
        j.got[name] = b + 1e-6 * np.argsort(np.argsort(j.got["wettest"])) / len(b)  # ties go to the wetter
        j.learn(f"with {name}", [*base, b, s.bog(path)])
        print(f"  {name}: added to the guess {j.gain(f'with {name}', 'guess')}; alone, over the wettest {j.gain(name, 'wettest')}; right, " + ", ".join(f"{k} {right(j.got[name], j.t, np.flatnonzero(on & s.known)):.1f}" for k, on in where.items()), flush=True)


if __name__ == "__main__":
    {"target": target, "sets": sets, "warmth": warmth}[sys.argv[1]](Deep(*sys.argv[2:5]), *sys.argv[5:])
