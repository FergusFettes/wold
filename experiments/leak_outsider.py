"""What decides where wold's bogs stand, and what of cool summers is farming (leak_outsider.yaml). Building squares of the peat map alone.

OUT is wold's out folder, STORE a folder of stores, ARMS the later growths of hill_side.py, hill_drain.py, tight_leak.py and pan_nation.py, KEPT where this keeps its own. WOLD_RAW_PATH set.
uv run --with scikit-learn python experiments/leak_outsider.py grow OUT KEPT PROCESSES [SQUARES]    each fifth of each square on shut and on free ground, by the working rules, sun and streams
uv run --with scikit-learn python experiments/leak_outsider.py direct OUT KEPT PROCESSES SQUARES    a dealt tight map grown outright, beside the same laid together from `grow`
uv run --with scikit-learn python experiments/leak_outsider.py swap OUT KEPT ARMS COUNTRIES [leaks]    the true tight map beside dealt ones; leaks: tight ground lets down 0.2 mm a day
uv run --with scikit-learn python experiments/leak_outsider.py wild OUT KEPT ARMS COUNTRIES         saved bogs on ground never ploughed or little settled, with a learnt guess beside them
uv run --with scikit-learn python experiments/leak_outsider.py borings OUT KEPT ARMS COUNTRIES LANDIS       the national bogs at soil borings, rough ground and farmed
uv run --with scikit-learn python experiments/leak_outsider.py dry OUT KEPT ARMS COUNTRIES LANDIS   summer rain, summer evaporation and July warmth, a mm and a degree at a time
uv run python experiments/leak_outsider.py lime OUT LANDIS                                          depth to lime against spare rain within one till"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bog_set
import numpy as np
import pan_nation
import peat_deep
import peat_ground
import peat_sample
import pit_layer
import thin_floor
from finer_peat import right

from wold.history import peat

ROOT = Path(__file__).parents[1]
SAVED = {"usual, warmth": "finer-peat/default-usual.npz", "usual, sun": "evaporation-peat/default-sun.npz", "usual, sun, streams": "evaporation-peat/default-sun-streams.npz",
         "working, warmth": "finer-peat/working-usual.npz", "working, warmth, streams": "evaporation-peat/working-warmth-streams.npz", "working, sun": "evaporation-peat/working-sun.npz", "working, sun, streams": "evaporation-peat/working-sun-streams.npz"}  # fmt: skip
NATIONAL = {"nation-sea-open": "nation-sea-open/out/peat-nation/nation-sea-open.npz", "nation-washes": "peat-nation-a1ade48-coast/nation-washes-3.0-lakes.npz"}
IN, UNITS, DRAWS = "evaporation-peat/in-sun-streams.npz", "ground-units/units-3.npz", 400
STEEP, HIGH, WARM, FLAT = 11.0, 350.0, 14.5, 3.0  # degrees, m, warmest month in degC, degrees
CHALKY = ("HANSLOPE", "STRETHAM", "FAULKBOURNE", "ASHLEY", "RAGDALE", "BECCLES", "BURLINGHAM")
TILLS = {"chalky till": CHALKY, "red till of the north-west": ("SALOP", "CREWE", "CLIFTON"), "till of Holderness": ("HOLDERNESS",), **{f"  {k.title()} alone": (k,) for k in CHALKY[2:]}}
LIMY, NOT_LIMY = {"slightly calcareous", "calcareous", "very calcareous", "extremely calcareous"}, {"non-calcareous", "very slightly calcareous"}
ROUGH = ("rough", "moor", "heath", "bog", "upland", "semi-nat")


def one(args):
    bog = bog_set.one(args)[1]
    return bog[[-91, -61, -1]]


def fifths(out, k, s, tight, processes):
    """Peat, m, at 9,000 and 6,000 years ago and today, on squares `s`, with the fifths of `tight` shut."""
    path, many = str(Path(out) / IN), tight.shape[1]
    each, far, on, clayey = np.repeat(s, many), np.stack([k["way"].ravel(), k["tan"].ravel()], 1), np.flatnonzero(k["there"].ravel()), np.repeat(k["clayey"], many)
    bits, bog = np.array_split(np.random.default_rng(0).permutation(on), max(4 * processes, len(on) // 500)), np.zeros((3, len(each)), "f4")
    with ProcessPoolExecutor(processes) as pool:
        for i, b in zip(bits, pool.map(one, [(True, path, each[i], None, bog_set.SIDE, bog_set.CLOGS, clayey[i], far[i], tight.ravel()[i]) for i in bits]), strict=True):
            bog[:, i] = b
    return bog.reshape(3, len(s), many)


def ready(out, squares=0):
    q = np.load(peat_sample.PICKED)
    some = np.sort(np.random.default_rng(1).permutation(len(q["at"]))[: squares or None])
    store = str(Path(out) / "gb-68f4a91/natural")
    return some, q["square"][some], bog_set.ready(str(Path(out) / IN), store, store, str(Path(out) / UNITS), q["square"][some])


def grow(out, kept, processes, squares="0"):
    some, s, k = ready(out, int(squares))
    t, got = time.time(), {}
    for name, v in (("shut", True), ("free", False)):
        got[name] = fifths(out, k, s, np.full(k["there"].shape, v), int(processes))
        print(f"{name}: {len(s):,} squares, {time.time() - t:.0f} s so far by {processes}; bog % of fifths {100 * (got[name][-1][k['there']] >= peat.BOG_M).mean():.1f}", flush=True)
    Path(kept).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(kept) / f"swap-{squares}.npz", some=some, square=s, tight=k["tight"], there=k["there"], **got)


def shuffled(block, rng):
    """For each square, the one whose ground it is dealt: each block's own squares in a new order."""
    to = np.arange(len(block))
    for b in np.unique(block):
        i = np.flatnonzero(block == b)
        to[i] = rng.permutation(i)
    return to


def dealt(out, s, slope, block, how, seed):
    """A tight map with the ground dealt anew inside each block of 50 km. `fifths`: the finished map changes squares. `rock`: rock and drift change squares, and the rule is
    worked out again with each square's own slope, rain and stream."""
    to, path = shuffled(block, np.random.default_rng(seed)), str(Path(out) / IN)
    if how == "fifths":
        return peat_ground.tight(path, str(Path(out) / UNITS), s, slope=slope)[to]
    with np.load(path) as z, np.load(Path(out) / UNITS) as u:
        r, c = z["at"][s].T
        rock, drift = (np.where(u[k][r, c] == 255, 0, u[k][r, c]).astype(int)[to] for k in ("rock_unit", "drift_unit"))
        spare, way = (z["k_pr"][s] - z["k_pet"][s]).sum(1)[:, None] / 365.25 / 1000, z["p_to_channel"][s][:, None]
    drift = np.where(np.isin(drift, [peat_ground.DRIFT_UNITS.index(v) for v in peat_ground.LAID]), 0, drift)
    own, below, down = (v[:, None] for v in peat_ground.flows(rock, drift))
    fall = slope / (2 * way)
    return own * fall + np.minimum(below * fall, down) < spare


def slopes(out, at):
    return pan_nation.parts(str(Path(out) / "gb-68f4a91/natural"), at)[2]


def direct(out, kept, processes, squares):
    some, s, k = ready(out, int(squares))
    at = np.load(peat_sample.PICKED)["at"][some]
    z, block = np.load(Path(kept) / f"swap-{squares}.npz"), peat_sample.block(at, 50)
    assert (dealt(out, s, slopes(out, at), np.arange(len(s)), "rock", 0) == k["tight"]).all(), "rock left where it is does not give back the rule's own map"
    tight = dealt(out, s, slopes(out, at), block, "fifths", 1)
    t = time.time()
    a, b = fifths(out, k, s, tight, int(processes)), np.where(tight, z["shut"], z["free"])
    print(f"{len(s)} squares, a dealt map: {(tight != k['tight'])[k['there']].mean():.0%} of fifths change; grown outright in {time.time() - t:.0f} s; furthest from the one laid together {np.abs(a - b).max():.1e} m")


class Squares:
    """The 7,971 building squares, with what each is judged by."""

    def __init__(self, out, kept, countries):
        from peat_missed import scottish_soils

        from wold.sources import Raw

        out = self.out = Path(out)
        q = np.load(peat_sample.PICKED)
        self.at, self.square = q["at"], q["square"]
        r, c = self.at.T
        store = str(out / "gb-a1ade48-coast/natural")
        with np.load(out / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
            s = self.square
            assert (z["at"][s] == self.at).all()
            self.pr, self.sun, self.tas = (z[k][s].astype(float) for k in ("k_pr", "k_sun", "k_tas"))
            self.wet, self.tan = (z["k_pr"][s] - z["k_pet"][s]).sum(1).astype(float), z["p_slope"][s, 0].astype(float)
            self.land = np.column_stack([z[k][s].astype(float).reshape(len(s), -1)[:, 0] for k in ("p_slope", "p_height", "p_to_channel", "p_wetness")])
        self.warm, self.steep = self.tas.max(1), np.degrees(np.arctan(self.tan))
        f = pan_nation.fetch(pan_nation.BRITAIN, "open", store).fields
        self.high, self.free = f["elevation"][r, c].astype(float), np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)
        m = np.load(pan_nation.PEAT)
        assert (m["part"][r, c] == 1).all()
        self.mapped = (m["percent"][r, c] >= 50).astype(float)
        self.england, self.wales = peat_deep.england(self.at, countries)
        self.scots = ~self.england & ~self.wales
        d = np.load(peat_deep.OUT)
        where = {tuple(v): n for n, v in enumerate(d["at"])}
        row = np.array([where.get(tuple(v), -1) for v in self.at])
        soft = Path(kept) / "scots-peats.npy"
        if not soft.exists():
            np.save(soft, scottish_soils(Raw.default(download=False))["peat"][r, c])
        peats = np.load(soft)
        self.deep = np.select([self.england, self.wales], [np.where(row >= 0, d["share"][row, 2], 0.0), m["percent"][r, c] / 100], np.nan_to_num(peats))
        self.known = ~(self.england & peat_deep.shut(self.at)) & (~self.scots | np.isfinite(peats))
        import wild_judge

        with np.load(Path(kept) / "lived.npz") as z:
            v, n = z["lived"].astype(float), 1229 - r
        self.lived = wild_judge.around(v, 1)[n, c]
        self.ring = (wild_judge.around(v, 7) - wild_judge.around(v, 2))[n, c]
        self.block = peat_sample.block(self.at, 50)
        self.of, rng = [np.flatnonzero(self.block == b) for b in np.unique(self.block)], np.random.default_rng(1)
        self.draws = [np.concatenate([self.of[j] for j in rng.integers(len(self.of), size=len(self.of))]) for _ in range(DRAWS)]
        never = (self.steep > STEEP) | (self.high > HIGH)
        self.places = {"all": self.mapped >= 0, "England": self.england, "Wales": self.wales, "Scotland": self.scots, "never ploughed": never, "ploughable": ~never, "0 to 3 names": self.lived <= 3, "4 names or more": self.lived > 3,
                       "warm flats": (self.warm > WARM) & (self.steep < FLAT)}  # fmt: skip

    def share(self, bog, cut=None):
        """Of each square, the part that is bog: `bog` in m by fifths or whole. Without `cut`, deep bog as the soil surveys count it, 0.4 m, in Scotland 0.5."""
        bog = bog.reshape(len(self.at), -1)
        return (bog >= (np.where(self.scots, 0.5, 0.4)[:, None] if cut is None else cut)).mean(1) * self.free

    def ranged(self, of):
        v = np.array([of(i) for i in self.draws])
        return "{:+.1f} ({:+.1f} to {:+.1f})".format(of(np.arange(len(self.at))), *np.nanquantile(v, (0.05, 0.95)))


def later(s, arms, out):
    """Shares of squares under bog by the arms grown since, by what the surveys count and by depth: {name: (share from 0.1 m, share deep)}."""
    g = pit_layer.Ground(str(out / "peat-nation-a1ade48-coast/in-sea-open.npz"), str(out / "gb-a1ade48-coast/natural"), str(Path(arms) / "ways.npz"), s.countries)
    got, high = {}, g.high[:, 0]
    deep = np.where(s.scots, 0.5, 0.4)[:, None]
    for seed in range(3):
        with np.load(Path(arms) / f"sun-working-{seed}.npz") as z:
            pan = z["bog"][:, -1]
        sides = {"6 and 6 m a day": pan}
        for side in ("0.81", "2.2"):
            with np.load(Path(arms) / f"side-{side}-{seed}.npz") as z:
                sides[f"{side} m a day on hills"] = np.where(high[:, None], np.nan_to_num(z["bog"]), pan)
        for name, v in sides.items():
            a, b = (pit_layer.arms(g, (v >= k).astype(float)) for k in (peat.BOG_M, deep))
            for rule in ("tight shut, rest free", "tight leaks 0.2, rest free", "tight leaks 0.2, rest pits 0.2, all hills"):
                got[f"{name}; {rule}; seed {seed}"] = (a[rule], b[rule])
        if (Path(arms) / "hill_drain.npz").exists():
            with np.load(Path(arms) / "hill_drain.npz") as z:
                names, bog = [str(v) for v in z["arms"]], np.nan_to_num(z["bog"][seed])
            for n in names:
                double, soil, side, *warm = n.split(":")
                if soil.startswith("shut"):
                    continue
                shut = ":".join([double, "shut", side, *warm])
                sets = [thin_floor.rules(g, *(None if v is None else v >= k for v in (bog[names.index(shut)] if shut in names else None, bog[names.index(n)], pan[1]))) for k in (peat.BOG_M, deep)]
                for rule in ("tight and pits", "tight shut, pits"):
                    if rule in sets[0]:
                        got[f"hill_drain {n}; {rule}; seed {seed}"] = (sets[0][rule], sets[1][rule])
    return got, g


def place(b, t, by, i):
    """Of the bog on squares `i`: % of ground, % that is peat, the same for the best ground by `by` in equal amount, and twice the overlap over both, %."""
    if b[i].sum() < 1:
        return (100 * b[i].mean(), np.nan, np.nan, np.nan)
    return (100 * b[i].mean(), *right(b[i], t[i], by[i]), 200 * (b[i] * t[i]).sum() / (b[i].sum() + t[i].sum()))


def swap(out, kept, arms, countries, leaks="", dealings="3", more="30"):
    s = Squares(out, kept, countries)
    z, slope = np.load(Path(kept) / "swap-0.npz"), slopes(out, s.at)
    assert (z["square"] == s.square).all()
    if leaks == "plants":  # leak_warmth.py's growth of every fifth on shut ground, litter by plant; free ground, where 0.3 % have bog, as before
        with np.load(Path(kept) / "law-plants.npz") as v:
            under = {"shut": v["bog"][None], "free": z["free"]}
    elif leaks:  # the later growths, with tight ground over a layer that leaks 0.2 mm a day in place of a shut one
        with np.load(Path(arms) / "sun-working-0.npz") as v:
            under = {"shut": v["bog"][pit_layer.TIGHTEST], "free": v["bog"][pit_layer.FREE]}
    else:
        under = {k: z[k] for k in ("shut", "free")}
    lay = lambda tight: np.where(tight, under["shut"][-1], under["free"][-1]) * z["there"]  # noqa: E731
    with np.load(s.out / SAVED["working, sun, streams"]) as v:
        old = v["bog"][-1]
    true = lay(z["tight"])
    print(f"the true map against the saved set: furthest apart {np.abs(true - old).max():.2f} m, fifths that differ on bog {((true >= 0.1) != (old >= 0.1)).mean():.2%}; % of ground {100 * s.share(true, 0.1).mean():.2f} for {100 * s.share(old, 0.1).mean():.2f}")
    judges = {"map, bog from 0.1 m": (s.mapped, 0.1, np.ones(len(s.at), bool)), "deep": ((s.deep >= 0.5).astype(float), None, s.known), "deep, by ground": (s.deep, None, s.known)}
    grown = {how: [lay(dealt(out, s.square, slope, s.block, how, k)) for k in range(int(more))] for how in ("fifths", "rock")}
    for how, v in grown.items():
        t = [dealt(out, s.square, slope, s.block, how, k) for k in range(int(dealings))]
        print(f"{how} dealt: tight % of fifths {[round(100 * float(k[z['there']].mean()), 1) for k in t]} for {100 * z['tight'][z['there']].mean():.1f}; fifths that change {[round(100 * float((k != z['tight'])[z['there']].mean()), 1) for k in t]} %")
    for name, (t, cut, ok) in judges.items():
        print(f"\n{name}: % of ground | right | wettest in equal amount | overlap; dealt, seeds 0 to {int(dealings) - 1}, then the middle and 5 to 95 % of {more}")
        a, d = s.share(true, cut), {how: [s.share(b, cut) for b in v] for how, v in grown.items()}
        for where, here in s.places.items():
            i = np.flatnonzero(here & ok)
            p = np.array(place(a, t, s.wet, i))
            print(f"  {where}, {len(i)} squares, {100 * t[i].mean():.1f} % peat: true {p.round(1).tolist()}")
            for how, v in d.items():
                q = np.array([place(b, t, s.wet, i) for b in v])
                text = f"    {how}: {[w.round(1).tolist() for w in q[: int(dealings)]]}; true less dealt, right {np.median(p[1] - q[:, 1]):+.1f} {np.quantile(p[1] - q[:, 1], (0.05, 0.95)).round(1).tolist()}, overlap {np.median(p[3] - q[:, 3]):+.1f}"
                if where in ("all", "never ploughed", "Scotland", "England"):
                    keep = here & ok
                    gain = lambda i, v=v, keep=keep: place(a, t, s.wet, i[keep[i]])[1] - np.mean([place(b, t, s.wet, i[keep[i]])[1] for b in v[: int(dealings)]])  # noqa: E731
                    text += f"; by blocks {s.ranged(gain)}"
                print(text, flush=True)


def guess(s, t, ok):
    """Learnt from climate and the lie of the land on other blocks of 100 km."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    e = s.pr - s.sun
    x = np.column_stack([s.pr.sum(1), s.sun.sum(1), e.sum(1), e[:, 4:9].sum(1), s.tas.mean(1), s.warm, s.tas.min(1), s.land])
    fold = np.random.default_rng(3).permutation(2000)[peat_sample.block(s.at, 100)] % 8
    p = np.zeros(len(t))
    for j in range(8):
        a, b = (fold != j) & ok, fold == j
        for seed in range(3):
            p[b] += HistGradientBoostingClassifier(max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=5.0, max_features=0.5, random_state=seed).fit(x[a], t[a]).predict_proba(x[b])[:, 1] / 3
    return p


def wild(out, kept, arms, countries):
    s = Squares(out, kept, countries)
    s.countries = countries
    grown = {}
    for name, path in SAVED.items():
        with np.load(s.out / path) as z:
            b = z["bog"][-1]
        grown[name] = (s.share(b, 0.1), s.share(b))
    new, _ = later(s, arms, s.out)
    grown |= new
    for n, (name, t, ok) in enumerate((("map, bog from 0.1 m", s.mapped, np.ones(len(s.at), bool)), ("deep", (s.deep >= 0.5).astype(float), s.known))):
        p = guess(s, t, ok)
        print(f"\n{name}. peat %:", {k: (int((v & ok).sum()), round(100 * float(t[v & ok].mean()), 1)) for k, v in s.places.items()})
        print("  arm: by place, % of ground | right | wettest | guess, in equal amount")
        for arm, both in grown.items():
            b, text = both[n], []
            for where, here in s.places.items():
                i = np.flatnonzero(here & ok)
                a = place(b, t, s.wet, i)
                text.append(f"{where} {a[0]:.1f} | {a[1]:.0f} | {a[2]:.0f} | {place(b, t, p, i)[2]:.0f}")
            print(f"  {arm}: " + "; ".join(text), flush=True)
        print("  surplus on warm flats, points of their ground, 4 names or more and 0 to 3:")
        flat, share = s.places["warm flats"], s.deep if n else s.mapped
        for arm, both in grown.items():
            if "seed" in arm and "seed 0" not in arm:
                continue
            over = lambda i, on, b=both[n]: 100 * float((b - share)[i[on[i]]].mean()) if on[i].any() else np.nan  # noqa: E731
            print(f"    {arm}: " + "; ".join(s.ranged(lambda i, on=on: over(i, on)) for on in (flat & ok & (s.lived > 3), flat & ok & (s.lived <= 3))))


def table(path):
    with open(path) as f:
        next(f)
        return [json.loads(v) for v in f]


class Borings:
    """Borings of the soil survey's building part that stand on building squares of the peat map."""

    def __init__(self, out, landis):
        m = np.load(pan_nation.PEAT)
        with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
            at, k = z["at"], {n: z[n] for n in ("k_pr", "k_sun", "k_tas", "p_slope")}
        square = {tuple(v): n for n, v in enumerate(at) if m["part"][tuple(v)] == 1}
        rows = [(square[q], v) for v in table(Path(landis) / "AUGERsite.build.jsonl") if v["EASTING"] and v["SUBGROUP"] for q in [(1229 - int(v["NORTHING"]) // 1000, int(v["EASTING"]) // 1000)] if q in square]
        self.square, self.at = np.array([v[0] for v in rows]), at[[v[0] for v in rows]]
        self.peat = np.array([str(v["SUBGROUP"]).startswith("10") for _, v in rows]).astype(float)
        use = [str(v["LANDUSE"] or "").lower() for _, v in rows]
        self.rough, self.bog = np.array([any(w in v for w in ROUGH) for v in use]), np.array(["bog" in v for v in use])
        self.pr, self.sun, self.tas = (k[n][self.square].astype(float) for n in ("k_pr", "k_sun", "k_tas"))
        self.steep = np.degrees(np.arctan(k["p_slope"][self.square, 0].astype(float)))
        self.wet = (self.pr - self.sun).sum(1)


def borings(out, _kept, _arms, _countries, landis):
    b = Borings(out, landis)
    warm, block = b.tas.max(1), peat_sample.block(b.at, 50)
    of, rng = [np.flatnonzero(block == v) for v in np.unique(block)], np.random.default_rng(1)
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(DRAWS)]
    print(f"{len(b.peat):,} borings, {b.rough.sum():,} on rough ground; peat {100 * b.peat[b.rough].mean():.1f} % there, {100 * b.peat[~b.rough].mean():.1f} on the rest")
    for name, path in NATIONAL.items():
        with np.load(Path(out) / path) as z:
            peat_cm = z["bog"][-1, 0, b.square]
        for cut in (10, 40):
            bog = (peat_cm >= cut).astype(float)
            for text, on in {"all": warm > 0, "wet, over 400 mm to spare": b.wet > 400, "warm flats": (warm > WARM) & (b.steep < FLAT)}.items():
                told = []
                for k, here in (("farmed", ~b.rough), ("rough", b.rough), ("rough but not called bog", b.rough & ~b.bog)):
                    j = on & here
                    over = lambda i, j=j, bog=bog: 100 * float((bog - b.peat)[i[j[i]]].mean()) if j[i].any() else np.nan  # noqa: E731
                    lo, hi = np.nanquantile([over(i) for i in draws], (0.05, 0.95))
                    told.append(f"{k} {j.sum()}: bog {100 * bog[j].mean():.0f}, peat {100 * b.peat[j].mean():.0f}, over by {over(np.arange(len(bog))):+.0f} ({lo:+.0f} to {hi:+.0f})")
                print(f"{name}, bog from {cut / 100} m, {text}: " + "; ".join(told), flush=True)


def logit(x, y):
    from sklearn.linear_model import LogisticRegression

    m, d = x.mean(0), x.std(0)
    return LogisticRegression(C=100, max_iter=500).fit((x - m) / d, y).coef_[0] / d


def dry(out, kept, _arms, countries, landis):
    """If cool summers mean only less drying, a mm of summer rain must do as much for peat as a mm less evaporation, and July warmth nothing once both are in."""
    s, b = Squares(out, kept, countries), Borings(out, landis)
    sets = {}
    summer = lambda v: v[:, 4:9].sum(1) / 100  # noqa: E731
    for name, t, ok in (("map", s.mapped, s.mapped >= 0), ("deep", (s.deep >= 0.5).astype(float), s.known)):
        x = [s.pr.sum(1) / 100, np.sqrt(s.steep), summer(s.pr), summer(s.sun), s.warm]
        never = s.places["never ploughed"]
        for where, on in {"all": ok, "never ploughed": ok & never, "never ploughed, 0 to 3 names": ok & never & (s.lived <= 3), "ploughable": ok & ~never, "never ploughed, England and Wales": ok & never & ~s.scots, "never ploughed, Scotland": ok & never & s.scots}.items():
            sets[f"{name}, {where}"] = (np.column_stack(x), t, on, s.block)
    x = np.column_stack([b.pr.sum(1) / 100, np.sqrt(b.steep), summer(b.pr), summer(b.sun), b.tas.max(1)])
    wet, block = b.wet > 400, peat_sample.block(b.at, 20)
    for where, on in {"all wet": wet, "rough": wet & b.rough, "rough but not called bog": wet & b.rough & ~b.bog, "farmed": wet & ~b.rough}.items():
        sets[f"borings, {where}"] = (x, b.peat, on, block)
    names, rng = ("rain of the year", "slope", "summer rain", "summer evaporation", "July"), np.random.default_rng(1)
    trials = {"dryness alone": lambda x: np.column_stack([x[:, :2], x[:, 2] - x[:, 3]]), "July alone": lambda x: x[:, [0, 1, 4]], "rain and evaporation apart": lambda x: x[:, :4], "all": lambda x: x}
    labels = {"dryness alone": ("summer rain less evaporation",), "July alone": ("July",), "rain and evaporation apart": names[2:4], "all": names[2:]}
    print("log odds of peat per 100 mm or per degree, beside rain of the year and slope; 5 to 95 % by blocks drawn anew. Summer is May to September")
    for name, (x, t, on, block) in sets.items():
        i = np.flatnonzero(on)
        of = [i[block[i] == v] for v in np.unique(block[i])]
        draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(200)]
        print(f"{name}: {len(i)}, {int(t[i].sum())} peat, rank of dryness and July {np.corrcoef(*(np.argsort(np.argsort(v[i])) for v in (x[:, 2] - x[:, 3], x[:, 4])))[0, 1]:+.2f}, of summer rain and evaporation {np.corrcoef(x[i, 2], x[i, 3])[0, 1]:+.2f}")
        for trial, pick in trials.items():
            v = pick(x)
            many = np.array([logit(v[d], t[d]) for d in draws if 5 < t[d].sum() < len(d) - 5])
            lo, hi = np.quantile(many, (0.05, 0.95), axis=0)
            print(f"  {trial}: " + "; ".join(f"{k} {a:+.2f} ({p:+.2f} to {q:+.2f})" for k, a, p, q in zip(labels[trial], logit(v[i], t[i])[2:], lo[2:], hi[2:], strict=True)), flush=True)


def ahead(wet, depth, met, pairs=True):
    """Rank of depth with wetness, -1 to 1, over `pairs` whose order is known: a hole that ends without lime is only deeper than those met above its foot."""
    first = pairs & met[:, None] & ((depth[:, None] < depth[None]) | ((depth[:, None] == depth[None]) & ~met[None]))
    d = np.sign(wet[None] - wet[:, None])
    return (d * first).sum() / max((first & (d != 0)).sum(), 1)


def lime(out, landis):
    with np.load(Path(out) / "peat-nation-a1ade48-coast/in-sea-open.npz") as z:
        at, spare, winter, tan = z["at"], (z["k_pr"] - z["k_sun"]).sum(1), (z["k_pr"] - z["k_sun"]).clip(0).sum(1), z["p_slope"][:, 0]
    square, holes = {tuple(v): n for n, v in enumerate(at)}, {}
    for v in table(Path(landis) / "AUGERprofile.build.jsonl"):
        holes.setdefault(v["AUGERID"], []).append(v)
    rows = []
    for v in table(Path(landis) / "AUGERsite.build.jsonl"):
        h, name = holes.get(v["AUGERID"], []), str(v["SERIES_NAME"] or "").upper()
        lime_ = [str(k["CARBONATE"]).strip().lower() for k in h]
        if not h or not v["EASTING"] or any(k["UPPER_DEPTH"] is None or k["LOWER_DEPTH"] is None for k in h) or any(k not in LIMY | NOT_LIMY for k in lime_):
            continue
        n = square.get((1229 - int(v["NORTHING"]) // 1000, int(v["EASTING"]) // 1000))
        if n is None:
            continue
        met = [k["UPPER_DEPTH"] for k, c in zip(h, lime_, strict=True) if c in LIMY]
        rows.append((name, n, min(met) if met else max(k["LOWER_DEPTH"] for k in h), bool(met)))
    name, n, depth, met = (np.array(v) for v in zip(*rows, strict=True))
    depth, flat, rng = depth.astype(float), tan[n] < np.tan(np.radians(4)), np.random.default_rng(1)
    print("till: borings under 4 degrees, lime met %, spare rain at a tenth, half and nine tenths, mm; rank of depth to lime with spare rain, and with rain over evaporation in the months that have it; middle depth by thirds of spare rain, cm")
    for till, series in TILLS.items():
        i = np.flatnonzero(np.isin(name, series) & flat)
        if len(i) < 60 or met[i].sum() < 25:
            print(f"{till}: {len(i)} borings, {met[i].sum()} with lime: too few")
            continue
        block = peat_sample.block(at[n[i]], 20)
        of = [i[block == v] for v in np.unique(block)]
        draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(300)]
        told = []
        for w in (spare, winter):
            lo, hi = np.quantile([ahead(w[n[d]], depth[d], met[d]) for d in draws], (0.05, 0.95))
            told.append(f"{ahead(w[n[i]], depth[i], met[i]):+.2f} ({lo:+.2f} to {hi:+.2f})")
        thirds = np.array_split(i[np.argsort(spare[n[i]])], 3)
        deep = lambda j: np.quantile(np.where(met[j], depth[j], 1e9), 0.5, method="higher")  # noqa: E731
        for km in (25, 50):  # looked at after: tills far apart hold different lime
            near = lambda d, km=km: np.hypot(*(at[n[d]][:, None] - at[n[d]][None]).transpose(2, 0, 1)) <= km  # noqa: E731
            lo, hi = np.quantile([ahead(spare[n[d]], depth[d], met[d], near(d)) for d in draws], (0.05, 0.95))
            told.append(f"pairs within {km} km {ahead(spare[n[i]], depth[i], met[i], near(i)):+.2f} ({lo:+.2f} to {hi:+.2f})")
        print(f"{till}: {len(i)} in {len(of)} blocks, {100 * met[i].mean():.0f} %, {np.quantile(spare[n[i]], (0.1, 0.5, 0.9)).round().tolist()}; {' and '.join(told)}; " + ", ".join(f"{spare[n[j]].mean():.0f} mm {'over the hole' if deep(j) > 1e8 else round(float(deep(j)))}" for j in thirds), flush=True)


if __name__ == "__main__":
    {"grow": grow, "direct": direct, "swap": swap, "wild": wild, "borings": borings, "dry": dry, "lime": lime}[sys.argv[1]](*sys.argv[2:])
