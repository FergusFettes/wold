"""The stand-in for error_bars.py's bogs, and everything read from it (error_bars.yaml). Building squares only.

uv run --with scikit-learn --with matplotlib python experiments/error_bars_read.py learn PREPARED.npz ROWS.npz WHOLE.npz MODEL.pkl      and is it good enough? No map read; learn_deep likewise, with ENGLAND.geojson before the file it makes
uv run --with scikit-learn --with matplotlib python experiments/error_bars_read.py ensemble PREPARED.npz MODEL.pkl DEEP.pkl ENGLAND.geojson OUT.npz | sobol, the same     no map read
uv run --with scikit-learn --with matplotlib python experiments/error_bars_read.py hidden OUT.npz              made-up Britains: does the filter keep the hidden leak? No map read
uv run --with scikit-learn --with matplotlib python experiments/error_bars_read.py read PREPARED.npz OUT.npz SOBOL.npz              spread, shares of variance, the marks, one reading"""

import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from error_bars import HILL_M, INPUTS, NAMES, TWO, law, load, ranges, spread, spread_leak

from wold.engine.core import _look
from wold.history import peat
from wold.history.climate import _between

AGES = (0, 6000, 9000)
FEATURES = ("leak", "side", "young", "thin", "depth", "tan", "way", "sy", "k", "spare", "spare_bog", "summer", "rain", "tas", "off", "off_to", "flux", "beside", "warm_now", "warm_6", "warm_9", "wet_6", "wet_9", "dry_9", "growth", "litter", "washed", "t")
DOWN, UP = ("leak", "side", "flux", "beside", "warm_now", "t"), ("spare", "spare_bog")
if TWO:
    FEATURES = (*(k for k in FEATURES if k not in ("thin", "t")), "thin_days", "deep_days", "bare", "full_0.05", "full_0.4", "full_1", "full_3", "t")
    DOWN, UP = (*DOWN, "bare"), (*UP, "thin_days", "deep_days")


def table(g, i, k, v, log_leak, t):
    """The stand-in's inputs, (rows, FEATURES)."""
    n, f = len(i), {}
    high = 1 + (v["rain"] - 1) * np.clip(g["elevation"][i] / HILL_M, 0, 1)
    pr, pet = g["pr"][i].sum(1) * high, g["sun"][i].sum(1)
    f["leak"], f["side"], f["young"], f["depth"] = log_leak, np.log(v["side"]), np.log(v["young"]), v["depth"]
    if TWO:
        f |= {a: np.log(v[a]) for a in ("thin_days", "deep_days", "bare")}
        for h in (0.05, 0.4, 1, 3):
            passes = peat.passes(np.full(n, float(h)), v["thin_days"], v["deep_days"], v["bare"])
            f[f"full_{h}"] = np.log(np.minimum(passes, (h + v["depth"]) / (h / passes + v["depth"] / np.exp(log_leak)))) - np.log(np.maximum(pr - pet * v["thirst_bog"], 20) / 365)
    else:
        f["thin"] = np.log(v["thin"])
    f["tan"], f["way"] = g["tan"][i, k], np.log(g["way"][i, k])
    kinds, code = np.unique(g["texture"], return_inverse=True)
    f["sy"], f["k"] = _look(kinds[:, None], (3,))[:, 0, 0][code][i], np.log(_look(kinds[:, None], (2,))[:, 0, 0])[code][i]
    f["spare"], f["spare_bog"] = pr - pet * v["thirst_ground"], pr - pet * v["thirst_bog"]
    f["summer"] = g["pr"][i][:, 4:9].sum(1) * high - g["sun"][i][:, 4:9].sum(1) * v["thirst_ground"]
    f["rain"], f["tas"] = pr, g["tas"][i].mean(1)
    long = 2 * g["way"][i, k]
    side = 1000 * v["side"] * (np.pi**2 * v["depth"] / (4 * long**2) + g["tan"][i, k] / long) * v["depth"]  # mm a day when full
    f["flux"], f["off"], f["off_to"] = np.log(side), v["past"], v["finer"]
    f["beside"] = np.log(((np.minimum(np.exp(log_leak), v["bare"]) if TWO else np.exp(log_leak)) + side) / np.maximum(f["spare"], 20) * 365)
    for age in AGES:
        warm, wet, dry = ((_between(np.moveaxis(g["change"][0][c], 0, 0), age) * 1.0, _between(g["change"][1][c], age) * 1.0) for c in range(3))
        w = warm[0][:, i] * (1 - v["finer"]) + warm[1][:, i] * v["finer"]
        name = {0: "now", 6000: "6", 9000: "9"}[age]
        f[f"warm_{name}"] = (g["tas"][i].T + w * v["past"]).max(0) - v["warm_limit"]
        if age:
            f[f"wet_{name}"] = v["past"] * np.log((wet[0][:, i] * (1 - v["finer"]) + wet[1][:, i] * v["finer"]).mean(0))
        if age == 9000:
            f["dry_9"] = v["past"] * np.log((dry[0][:, i] * (1 - v["finer"]) + dry[1][:, i] * v["finer"]).mean(0))
    f["growth"], f["litter"], f["washed"], f["t"] = np.log(v["growth"]), np.log(v["litter"]), v["washed"], np.broadcast_to(np.asarray(t, float), n)
    return np.stack([f[c] for c in FEATURES], 1).astype("f4")


TIMES = np.r_[0, np.arange(1000, 12_000, 1000), 11_300, 11_650].astype(float)


def rows(path):
    with np.load(path) as z:
        z = {k: z[k] for k in z.files}
    return z["i"], z["k"], spread(z["u"][:, :-1].astype(float)), np.log(spread_leak(z["u"][:, -1].astype(float))), z["start"].astype(float)


def learn(ground, path, whole, out):
    from sklearn.ensemble import HistGradientBoostingClassifier

    t0, g, rng = time.time(), load(ground), np.random.default_rng(0)
    got = [rows(p) for p in path.split(",")]
    i, k, leak, start = (np.concatenate([q[n] for q in got]) for n in (0, 1, 3, 4))
    v = {a: np.concatenate([q[2][a] for q in got]) for a in NAMES}
    test = np.zeros(len(i), bool)
    test[rng.choice(len(i), len(i) // 10, replace=False)] = True
    x = table(g, i, k, v, leak, 0.0)
    at = np.stack([np.zeros(len(i)), *(rng.uniform(0, 11_700, len(i)) for _ in range(4))])
    X = np.concatenate([np.c_[x[:, :-1], a] for a in at])
    y = np.concatenate([start > a for a in at])
    keep = np.tile(~test, len(at))
    signs = [-1 if c in DOWN else 1 if c in UP else 0 for c in FEATURES]
    m = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.06, max_leaf_nodes=64, min_samples_leaf=50, l2_regularization=2.0, monotonic_cst=signs, early_stopping=True, validation_fraction=0.08, random_state=0)
    m.fit(X[keep], y[keep])
    with open(out, "wb") as f:
        pickle.dump(m, f)
    p = m.predict_proba(x[test])[:, 1]
    print(f"{m.n_iter_} rounds, {time.time() - t0:.0f} s. Rows kept back: right about bog today on {np.mean((p > 0.5) == (start[test] > 0)):.1%} of {test.sum():,}; mean told {p.mean():.3f}, true {(start[test] > 0).mean():.3f}")
    check(g, whole, m)


def scots_wales(g, england):
    """Which squares are in Scotland and which in Wales, by England's outline."""
    from outline import inside

    x, y = g["at"][:, 1] * 1000.0 + 500, (1229 - g["at"][:, 0]) * 1000.0 + 500
    out = ~inside(england, x, y)
    return out & (y > 500_000), out & (y <= 500_000) & (x < 360_000)


def learn_deep(ground, path, whole, england, out):
    """A second stand-in: is today's bog 0.4 m deep, 0.5 in Scotland? For the exploratory mark on deep peat."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    g = load(ground)
    cut = np.where(scots_wales(g, england)[0], 0.5, 0.4)
    x, y = [], []
    for p in path.split(","):
        i, k, v, leak, _ = rows(p)
        x.append(table(g, i, k, v, leak, 0.0)[:, :-1])
        y.append(np.load(p)["deep"] >= cut[i])
    x, y = np.concatenate(x), np.concatenate(y)
    signs = [-1 if c in DOWN else 1 if c in UP else 0 for c in FEATURES[:-1]]
    m = HistGradientBoostingClassifier(max_iter=1500, learning_rate=0.06, max_leaf_nodes=48, min_samples_leaf=40, l2_regularization=2.0, monotonic_cst=signs, early_stopping=True, validation_fraction=0.08, random_state=0).fit(x, y)
    with open(out, "wb") as f:
        pickle.dump(m, f)
    z, d = np.load(whole), []
    for j in range(len(z["i"])):
        i, k = z["i"][j], z["k"][j]
        v = {a: np.full(len(i), b[0]) for a, b in spread(z["u"][j : j + 1, : len(NAMES)]).items()}
        told = m.predict_proba(table(g, i, k, v, np.log(np.clip(z["leak"][j], 0.01, 30)), 0.0)[:, :-1])[:, 1].mean()
        d.append((told, (z["deep"][j] >= cut[i]).mean()))
    d = 100 * np.array(d)
    print(f"deep bog: {m.n_iter_} rounds; 32 whole draws off by {np.sqrt((np.subtract(*d.T) ** 2).mean()):.2f} points, {np.subtract(*d.T).mean():+.2f} in the mean; true shares {np.percentile(d[:, 1], [0, 50, 100]).round(1)}")


def check(g, whole, m):
    with np.load(whole) as z:
        z = {k: z[k] for k in z.files}
    told, true = [], []
    for j in range(len(z["i"])):
        i, k = z["i"][j], z["k"][j]
        v = {a: np.full(len(i), b[0]) for a, b in spread(z["u"][j : j + 1, : len(NAMES)]).items()}
        x = table(g, i, k, v, np.log(np.clip(z["leak"][j], 0.01, 30)), 0.0)
        p = np.stack([m.predict_proba(np.c_[x[:, :-1], np.full(len(x), t)])[:, 1] for t in TIMES])
        told.append([p[0].mean(), np.trapezoid(p.mean(1), TIMES) / p[0].mean(), p[7].mean()])
        s = z["start"][j]
        true.append([(s > 0).mean(), s[s > 0].mean(), (s > 7000).mean()])
    told, true = np.array(told), np.array(true)
    d = told - true
    print(f"32 whole draws kept from learning: share of bog off by {100 * np.sqrt((d[:, 0] ** 2).mean()):.2f} points (root mean square), {100 * d[:, 0].mean():+.2f} in the mean, at most {100 * np.abs(d[:, 0]).max():.2f}; true shares {np.round(100 * np.percentile(true[:, 0], [0, 50, 100]), 1)}")
    big = true[:, 0] > 0.02
    print(f"mean start off by {np.sqrt((d[big, 1] ** 2).mean()):.0f} years, {d[big, 1].mean():+.0f} in the mean, on the {big.sum()} with 2 % of bog or more; begun by 7,000 off by {100 * np.sqrt((d[:, 2] ** 2).mean()):.2f} points")


KIND = ("clayey till", "other till", "gravel and sand", "lake clay", "head and brickearth", "hard rock", "mudstone and coal rock", "soft clay", "open rock")
INS = (*NAMES, *(f"leak, {k}" for k in KIND), "between", "with_slope")
LEAKS = np.arange(len(NAMES), len(INS))
OUT = ("all", "Scotland", "England and Wales", "their low ground", "their hills", "right", "found", "one", "in time", "in time, middle fifth", "start at bases", "start of the middle bog", "start, mean", "deep, all", "deep, England", "deep, Wales", "deep, Scotland")
GRID = np.array([0, 2000, 4000, 6000, 7000, 8000, 9000, 10_000, 11_000, 11_650.0])
MAPPED = "out/mapped.npz"


def unit(u):
    """A whole draw from evens of 0 to 1 in the order of INS."""
    from scipy.special import ndtri

    m = len(NAMES)
    return {a: b[0] for a, b in spread(u[None, :m]).items()}, ndtri(np.clip(u[m : m + 9], 1e-4, 1 - 1e-4)), 0.7 + 0.9 * u[m + 9], 3 + 2 * u[m + 10]


class Britain:
    """The fifths every whole draw is judged on, each soil with its own fixed place in the spread of leaks. Wet squares are taken more often and weighed less."""

    def __init__(self, g, model, deep, england, squares=1500, seed=3):
        rng, self.g, self.model, self.deep = np.random.default_rng(seed), g, model, deep
        on = np.flatnonzero(g["sampled"])
        spare = (g["pr"] - g["sun"]).sum(1)[on]
        odds = np.where(spare > 300, 4.0, 1.0)
        odds = np.minimum(odds * squares / odds.sum(), 1)
        take = rng.random(len(on)) < odds
        self.s, self.w = on[take], 1 / odds[take]
        self.i, self.k = np.repeat(self.s, 5), np.tile(np.arange(5), len(self.s))
        scots, wales = (v[self.s] for v in scots_wales(g, england))
        high = g["elevation"][self.s] >= HILL_M
        self.nations = {"all": scots | True, "England": ~scots & ~wales, "Wales": wales, "Scotland": scots}
        self.of = {"all": scots | True, "Scotland": scots, "England and Wales": ~scots, "their low ground": ~scots & ~high, "their hills": ~scots & high}
        self.free, self.there = g["free"][self.s], g["there"][self.i, self.k].reshape(-1, 5)
        one, two = rng.normal(size=len(g["square"])), rng.normal(size=(len(g["square"]), 5))
        self.eps = (one[:, None] + two) / np.sqrt(2)  # half of the spread is the square's, half the fifth's
        pair = np.argwhere(g["near"] >= 0)
        self.date, self.di, self.dk = np.repeat(pair[:, 0], 5), np.repeat(g["near"][pair[:, 0], pair[:, 1]], 5), np.tile(np.arange(5), len(pair))
        pair = np.argwhere(g["base"] >= 0)
        self.bp, self.bi = pair, g["base"][pair[:, 0], pair[:, 1]]
        self.places = np.unique(g["base_place"], return_inverse=True)[1]
        old = np.array([g["base_age"][self.places == p].mean() for p in range(self.places.max() + 1)])
        self.base_mean = old.mean()
        self.some = rng.random(len(self.i)) < 0.12
        self.i_all, self.k_all = np.r_[self.i, self.di, self.bi], np.r_[self.k, self.dk, np.full(len(self.bi), 2)]
        self.mapped, self.live, self.which, self.shared, self.fixed, self.loose = None, None, int(TWO), 0.0, None, False

    def bogs(self, u):
        """(bog share of each square, P(bog by the date) at the dated squares, start at each base's squares, start among today's bog) of one draw."""
        g, (v, z, between, steep) = self.g, unit(u)
        i, k = self.i_all, self.k_all
        z = np.sqrt(1 - self.shared) * z + np.sqrt(self.shared) * z.mean() * 3  # z.mean() * 3 is one more even-handed draw, the same for every kind
        leak = law(z, between, steep, g["kind"][i], g["slope"][i, k], self.which) + between * self.eps[i, k]
        if self.fixed is not None:
            leak = np.log(self.fixed) + (between * self.eps[i, k] if self.loose else 0.0)
            leak = np.broadcast_to(leak, len(i))
        x = table(g, i, k, {a: np.full(len(i), b) for a, b in v.items()}, np.clip(leak, np.log(0.01), np.log(30)), 0.0)
        n, d = len(self.i), len(self.di)
        x[n : n + d, -1] = g["near_age"][self.date]
        grid = lambda a: [np.c_[a[:, :-1], np.full(len(a), t, "f4")] for t in GRID[1:]]  # noqa: E731
        some = x[:n][self.some]
        rows = np.concatenate([x, *grid(some), *grid(x[n + d :])])
        b, a = len(self.bi), len(x)
        where = np.concatenate([np.arange(a), np.tile(np.flatnonzero(self.some), len(GRID) - 1), np.tile(np.arange(n + d, a), len(GRID) - 1)])
        p, live = np.zeros(len(rows)), np.ones(len(rows), bool) if self.live is None else self.live[where]
        p[live] = self.model.predict_proba(rows[live])[:, 1]
        self.last = p[:a]
        q, on = np.zeros(n), np.ones(n, bool) if self.live is None else self.live[:n]
        q[on] = self.deep.predict_proba(x[:n][on][:, :-1])[:, 1]
        self.deeper = (q.reshape(-1, 5) * self.there).mean(1) * self.free
        soft = p[a : a + 9 * len(some)].reshape(9, -1)
        at_base = np.concatenate([p[None, n + d : a], p[a + 9 * len(some) :].reshape(9, b)])
        share = (p[:n].reshape(-1, 5) * self.there).mean(1) * self.free
        return share, p[n : n + d], at_base, np.concatenate([p[None, :n][:, self.some], soft])

    def read(self, u):
        """OUT for one draw."""
        share, dated, at_base, some = self.bogs(u)
        self.share, w = share, self.w
        out = [100 * (share * w * on).sum() / (w * on).sum() for on in self.of.values()]
        if self.mapped is None:
            out += [np.nan] * 3
        else:
            both, mine, theirs = (share * self.mapped * w).sum(), (share * w).sum(), (self.mapped * w).sum()
            out += [100 * both / max(mine, 1e-9), 100 * both / theirs, 200 * both / (mine + theirs)]
        has = np.zeros(len(self.g["near_age"]), bool)
        has[self.date] = True
        for on in (np.ones(len(dated), bool), self.dk == 2):
            hit = np.zeros(len(has))
            np.maximum.at(hit, self.date[on], dated[on])
            out.append(100 * (hit[has] > 0.5).mean())
        begun = np.where(at_base[0] > 0.5, np.trapezoid(np.minimum(at_base, at_base[0]), GRID, axis=0) / np.maximum(at_base[0], 0.5), np.nan)
        base = np.array([np.nanmedian(q) if np.isfinite(q := begun[self.bp[:, 0] == j]).any() else 0.0 for j in range(len(self.places))])
        out.append(np.mean([base[self.places == p].mean() for p in range(self.places.max() + 1)]))
        ww = (np.repeat(w * self.free, 5) * self.g["there"][self.i, self.k])[self.some]
        curve = (np.minimum.accumulate(some, 0) * ww).sum(1)
        out.append(float(np.interp(-0.5, -curve / max(curve[0], 1e-9), GRID)) if curve[0] > 0 else np.nan)
        out.append(np.trapezoid(curve, GRID) / max(curve[0], 1e-9))
        out += [100 * (self.deeper * w * on).sum() / (w * on).sum() for on in self.nations.values()]
        return np.array(out)


WORK, CORES = None, int(os.environ.get("CORES", "4"))


def _ready(b):
    global WORK
    from threadpoolctl import threadpool_limits

    WORK = b
    threadpool_limits(1)


def _read(u):
    y = WORK.read(u)
    return y, WORK.share.astype("f2")


def many(b, us, cores=CORES):
    if len(us) < 50:
        return tuple(np.stack(v) for v in zip(*((b.read(u), b.share.astype("f2")) for u in us), strict=True))
    with ProcessPoolExecutor(cores, initializer=_ready, initargs=(b,)) as pool:
        return tuple(np.stack(v) for v in zip(*pool.map(_read, us, chunksize=16), strict=True))


def settle(b):
    """Leaves out fifths with no bog over one in twenty by chance in any of 64 draws."""
    top = np.zeros(len(b.i_all))
    for u in draws(64, 5):
        b.bogs(u)
        top = np.maximum(top, b.last)
    b.live = top > 0.05
    return b


# least and most; the sources are in error_bars.yaml
MARKS = {"Scotland": (22, 42), "England and Wales": (2, 8), "their low ground": (0, 5), "their hills": (10, 36), "in time": (85, 100)}


def fits(y, marks=None, base=None, apart=1500):
    """Which draws meet every mark."""
    ok = np.ones(len(y), bool)
    for k, (lo, hi) in (MARKS if marks is None else marks).items():
        ok &= (y[:, OUT.index(k)] >= lo) & (y[:, OUT.index(k)] <= hi)
    if base is not None:
        ok &= np.abs(y[:, OUT.index("start at bases")] - base) <= apart
    return ok


def draws(n, seed):
    from scipy.stats import qmc

    return qmc.Sobol(len(INS), seed=seed).random(n)


def bring(ground, model, deep, england):
    g = load(ground)
    with open(model, "rb") as f, open(deep, "rb") as h:
        return settle(Britain(g, pickle.load(f), pickle.load(h), england))


def ensemble(ground, model, deep, england, out, n=8192):
    """Every whole draw read through the stand-in: as designed, with flows alone behind the leaks, and with half of each kind's error shared by all. No map read."""
    t, b = time.time(), bring(ground, model, deep, england)
    print(f"{b.live.mean():.0%} of fifths can hold bog; {time.time() - t:.0f} s", flush=True)
    u, got = draws(int(n), 11), {}
    for name, which, shared, size in ((("", 1, 0.0, int(n)),) if TWO else (("", 0, 0.0, int(n)), ("_flows", 1, 0.0, int(n) // 4), ("_shared", 0, 0.5, int(n) // 4))):
        b.which, b.shared = which, shared
        got[f"y{name}"], got[f"share{name}"] = many(b, u[:size])
        print(f"{size} draws{name}: {time.time() - t:.0f} s", flush=True)
    b.which, b.shared = int(TWO), 0.0
    for mm in () if TWO else (0.02, 0.28, 1.0, 4.0):
        b.fixed = mm
        got[f"y_{mm}"], got[f"share_{mm}"] = many(b, u[: int(n) // 8])
    print(f"one leak everywhere: {time.time() - t:.0f} s")
    np.savez_compressed(out, u=u, s=b.s, w=b.w, base=b.base_mean, **{f"of_{k}": v for k, v in b.of.items()}, **got)


def sobol(ground, model, deep, england, out, n=1024):
    """Saltelli's design: first and total shares of variance of each input, and of all the leak's together."""
    from scipy.stats import qmc

    b = bring(ground, model, deep, england)
    t, ab = time.time(), qmc.Sobol(2 * len(INS), seed=13).random(int(n))
    first, second = ab[:, : len(INS)], ab[:, len(INS) :]
    mixes = [np.where(np.isin(np.arange(len(INS)), j), second, first) for j in [[j] for j in range(len(INS))] + [LEAKS]]
    y = many(b, np.concatenate([first, second, *mixes]))[0].reshape(len(mixes) + 2, int(n), -1)
    np.savez_compressed(out, y=y)
    print(f"{y.shape[0] * y.shape[1]} draws in {time.time() - t:.0f} s")


def ridge(u, ok):
    """What is left of each input: the middle nine tenths in shares of its range, before and after."""
    for j, name in enumerate(INS):
        q = np.quantile(u[ok, j], (0.05, 0.5, 0.95))
        yield name, q, 1 - (q[2] - q[0]) / 0.9


def hidden(path, truths=40):
    """Made-up Britains: draws of the ensemble itself, whose marks are given to the filter with the real marks' widths. Does what is left keep the hidden leak?"""
    with np.load(path) as z:
        u, y = z["u"], z["y"]
    rng = np.random.default_rng(4)
    middle = u[:, LEAKS[:9]].mean(1)
    full = np.isfinite(y[:, [OUT.index(k) for k in MARKS]]).all(1) & (y[:, 0] > 5) & (y[:, 0] < 30)
    kept, narrow, left, shift = [], [], [], []
    half = {k: (hi - lo) / 2 for k, (lo, hi) in MARKS.items()}
    for j in rng.choice(np.flatnonzero(full), int(truths), replace=False):
        marks = {}
        for k, h in half.items():
            off = y[j, OUT.index(k)] + rng.uniform(-0.8, 0.8) * h
            marks[k] = (off - h, off + h) if k != "in time" else (y[j, OUT.index(k)] - 15, 100)
        ok = fits(y, marks, y[j, OUT.index("start at bases")] + rng.normal() * 700)
        ok[j] = False
        if ok.sum() < 10:
            continue
        lo, hi = np.quantile(middle[ok], (0.05, 0.95))
        kept.append(lo <= middle[j] <= hi)
        wide = np.quantile(u[ok][:, LEAKS[:9]], (0.05, 0.95), axis=0)
        narrow.append(((wide[0] <= u[j, LEAKS[:9]]) & (u[j, LEAKS[:9]] <= wide[1])).mean())
        left.append(ok.mean())
        shift.append((hi - lo) / np.subtract(*np.quantile(middle, (0.95, 0.05))))
    print(f"{len(kept)} made-up Britains; the leak that was hidden (mean of nine kinds) lies in the 5 to 95 % of what is left in {np.mean(kept):.0%}, each kind's own in {np.mean(narrow):.0%}; {np.median(left):.1%} of draws left; what is left spans {np.median(shift):.0%} of the range it had")


PEATS = 1.0  # deviation of the log between peats: twelve tests from 40 to 1,000 days


def spans(y):
    return np.nanpercentile(y, [5, 50, 95], 0)


def place(share, w, mapped):
    """Right, found, and right and found in one, of each draw."""
    both, mine, theirs = (share * mapped * w).sum(1), (share * w).sum(1), (mapped * w).sum()
    return np.stack([100 * both / np.maximum(mine, 1e-9), 100 * both / theirs, 200 * both / (mine + theirs)], 1)


def shares(path, share=None):
    """First and total shares of variance, by Saltelli 2010 and Jansen, with 90 % ranges by redrawn rows."""
    y = np.load(path)["y"]
    keep = [OUT.index(k) for k in ("all", "Scotland", "England and Wales", "in time", "start at bases", "start, mean", "deep, all")]
    names, rng = [*INS, "THE LEAK, all together", "", ""], np.random.default_rng(0)
    for c in keep:
        v = np.nan_to_num(y[..., c])
        a, b, m = v[0], v[1], v[2:]

        def of(q):
            var = np.var(np.r_[a[q], b[q]])
            return np.stack([(b[q] * (m[:, q] - a[q])).mean(1) / var, ((a[q] - m[:, q]) ** 2).mean(1) / 2 / var], 1)

        whole = of(np.arange(len(a)))
        again = np.quantile([of(rng.integers(len(a), size=len(a))) for _ in range(200)], (0.05, 0.95), 0)
        order = np.argsort(-whole[:, 1])[:9]
        print(f"  {OUT[c]}: " + "; ".join(f"{names[j]} {whole[j, 0]:.2f}, {whole[j, 1]:.2f} ({again[0, j, 1]:.2f} to {again[1, j, 1]:.2f})" for j in order))


def learnt(u, y, names=("all", *(k for k in MARKS if k != "in time"))):
    """The amounts as smooth functions of the inputs, from the whole draws: for draws beyond those made."""
    from scipy.spatial.distance import cdist
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel

    fold = np.arange(len(u)) % 10 == 0
    t = np.log1p(y[:, [OUT.index(k) for k in names]])
    mean, sd = t.mean(0), t.std(0)
    gp = GaussianProcessRegressor(RBF(np.full(u.shape[1], 2.0), (0.1, 100)) + WhiteKernel(0.02), n_restarts_optimizer=0, random_state=0, alpha=1e-6)
    few = np.flatnonzero(~fold)[:700]
    gp.fit(u[few], (t[few, 0] - mean[0]) / sd[0])
    far = gp.kernel_.k1.length_scale
    near = lambda v: np.exp(-cdist(v / far, u[~fold] / far, "sqeuclidean") / 2)  # noqa: E731
    weight = np.linalg.solve(near(u[~fold]) + gp.kernel_.k2.noise_level * np.eye((~fold).sum()), (t[~fold] - mean) / sd)
    f = lambda v: np.expm1(np.clip(np.concatenate([near(q) @ weight for q in np.array_split(v, len(v) // 5000 + 1)]) * sd + mean, 0, np.log(101)))  # noqa: E731
    off = f(u[fold]) - np.expm1(t[fold])
    print(f"smooth stand-in for the amounts, on draws kept from it: {np.sqrt((off[:, 0] ** 2).mean()):.2f} points off, of a spread of {np.expm1(t[:, 0]).std():.2f}")
    return names, f


def telling(names, f, marks, truths=60, each=1500, bars=MARKS):
    """How far n readings of the leak on flat ground of some kinds, each on a soil of its own and off by a factor in nine of ten, narrow the national answer: spread left over spread before, over made-up truths.
    A kind's middle and its readings are both normal in the log, so what readings leave of it is known exactly."""
    from scipy.special import ndtr, ndtri

    m, s = ranges(int(TWO))
    rng = np.random.default_rng(6)

    def meets(v):
        return np.all([(v[:, names.index(k)] >= lo) & (v[:, names.index(k)] <= hi) for k, (lo, hi) in bars.items() if k in names], 0) if marks else np.ones(len(v), bool)

    pool = rng.random((20_000, len(INS)))
    y = f(pool)
    ok = meets(y)
    pool, before = pool[ok], y[ok, 0].std()
    truth = pool[rng.choice(len(pool), truths, replace=False)]
    noise = rng.normal(size=(truths, 9))

    def left(kinds, n, factor):
        got, blank = [], rng.random((truths * each, len(INS)))
        for t in range(truths):
            v, on = blank[t * each : (t + 1) * each], [k for k in kinds if isinstance(k, int)]
            for a in (k for k in kinds if isinstance(k, str)):  # a floor of peat: even in the log over its range, and peats differ by PEATS
                at, (lo, hi, _) = NAMES.index(a), INPUTS[a]
                sd = np.sqrt((PEATS**2 + (np.log(factor) / 1.645) ** 2) / n) / np.log(hi / lo)
                seen = truth[t, at] + sd * noise[t, 0]
                a, b = ndtr((0 - seen) / sd), ndtr((1 - seen) / sd)
                v[:, at] = np.clip(seen + sd * ndtri(a + (b - a) * v[:, at]), 0, 1)
            between = 0.7 + 0.9 * truth[t, LEAKS[9]]
            sd = np.sqrt((between**2 + (np.log(factor) / 1.645) ** 2) / n) / s[on]
            seen = ndtri(np.clip(truth[t, LEAKS[on]], 1e-4, 1 - 1e-4)) + sd * noise[t, on]
            v[:, LEAKS[on]] = ndtr(seen / (1 + sd**2) + np.sqrt(sd**2 / (1 + sd**2)) * ndtri(v[:, LEAKS[on]]))
        out = f(blank)
        ok = meets(out).reshape(truths, each)
        for t, q in enumerate(out[:, 0].reshape(truths, each)):
            if ok[t].sum() >= 20:
                got.append((q[ok[t]].var(), ok[t].sum()))
        return np.sqrt(np.mean([a for a, _ in got])) / before

    print(f"  spread of the national answer before: {before:.1f} points (one deviation)")
    for k, name in enumerate(KIND):
        if name in ("hard rock", "other till", "clayey till", "mudstone and coal rock", "open rock"):
            print(f"  {name:24s} one reading, factor 2, 3, 10: " + ", ".join(f"{left([k], 1, x):.2f}" for x in (2, 3, 10)) + "; 3, 10, 30 and 1000 readings at factor 3: " + ", ".join(f"{left([k], n, 3):.2f}" for n in (3, 10, 30, 1000)), flush=True)
    if TWO:
        for a in ("thin_days", "deep_days", "bare"):
            print(f"  {a:24s} one reading, factor 2, 3, 10: " + ", ".join(f"{left([a], 1, x):.2f}" for x in (2, 3, 10)) + "; 3, 10, 30 and 1000 readings at factor 3: " + ", ".join(f"{left([a], n, 3):.2f}" for n in (3, 10, 30, 1000)), flush=True)
        print("  every kind and all three of peat, 1, 10, 1000 readings each at factor 3: " + ", ".join(f"{left([*range(9), 'thin_days', 'deep_days', 'bare'], n, 3):.2f}" for n in (1, 10, 1000)), flush=True)
    two = [KIND.index("hard rock"), KIND.index("other till")]
    for text, on in {"hard rock and other till": two, "every kind": list(range(9))}.items():
        print(f"  {text}, 1, 3, 10, 30, 1000 readings each at factor 3: " + ", ".join(f"{left(on, n, 3):.2f}" for n in (1, 3, 10, 30, 1000)) + "; at factor 10: " + ", ".join(f"{left(on, n, 10):.2f}" for n in (1, 3, 10, 30)), flush=True)


def trade(u, y):
    """Exchange rates: by how much each input must move to undo twice the leak under all ground, along the slope of the log of bog share."""
    m, s = ranges(int(TWO))
    from scipy.special import ndtri

    logs = m + s * ndtri(np.clip(u[:, LEAKS[:9]], 1e-4, 1 - 1e-4))
    v = np.stack(list(spread(u[:, : len(NAMES)]).values()), 1)
    x = np.c_[logs, np.log(v[:, NAMES.index("side")]), v[:, [NAMES.index(k) for k in ("thirst_ground", "thirst_bog", "rain", "warm_limit")]], np.log(v[:, [NAMES.index(k) for k in ("litter", "growth")]])]
    for nation in ("Scotland", "England and Wales"):
        t = y[:, OUT.index(nation)]
        near = (t > np.quantile(t, 0.4)) & (t < 45)
        got = np.linalg.lstsq(np.c_[x[near], np.ones(near.sum())], np.log(t[near]), rcond=None)[0]
        two = got[:9].sum() * np.log(2)
        print(f"  {nation}, {near.sum()} draws: twice the leak everywhere multiplies bog by {np.exp(two):.2f}; undone by " + "; ".join([f"side flow x {np.exp(-two / got[9]):.2f}", f"thirst before bog {100 * -two / got[10]:+.0f} % points", f"rain {100 * -two / got[12]:+.0f} % points", f"warm limit {-two / got[13]:+.1f} degC", f"litter rot x {np.exp(-two / got[14]):.2f}", f"growth x {np.exp(-two / got[15]):.2f}"]))


def read(ground, path, variance):
    g, z = load(ground), dict(np.load(path))
    u, y, w, base = z["u"], z["y"], z["w"], float(z["base"])
    from pathlib import Path

    m = np.load(Path(__file__).parents[1] / "checks/data/peat_map.npz")
    r, c = g["at"][z["s"]].T
    assert (m["part"][r, c] == 1).all()
    mapped = (m["percent"][r, c] >= 50).astype(float)
    where = [OUT.index(k) for k in ("right", "found", "one")]
    names = [k for k in z if k.startswith("y")]
    for k in names:
        z[k][:, where] = place(z[k.replace("y", "share", 1)].astype(float), w, mapped)
    print(f"mapped on these squares {100 * (mapped * w).sum() / w.sum():.1f} %. Bases' mean {base:.0f}")
    for k in names:
        q = spans(z[k])
        print(f"{k or 'as designed'}, {len(z[k])} draws: " + "; ".join(f"{n} {q[1, j]:.1f} ({q[0, j]:.1f} to {q[2, j]:.1f})" for j, n in enumerate(OUT)))
    print("the same draws at one leak everywhere, against 0.02 mm a day:")
    for k in () if TWO else ("y_0.28", "y_1.0", "y_4.0"):
        d = z[k] - z["y_0.02"]
        print(f"  {k[2:]}: " + "; ".join(f"{n} {np.nanmedian(d[:, OUT.index(n)]):+.1f} ({np.nanpercentile(d[:, OUT.index(n)], 5):+.1f} to {np.nanpercentile(d[:, OUT.index(n)], 95):+.1f})" for n in ("all", "Scotland", "England and Wales", "one", "right", "start, mean", "deep, all")))
    print("shares of variance, first and total:")
    shares(variance)
    deep = {"deep, England": (1.5, 5.5), "deep, Wales": (2, 9), "deep, Scotland": (17, 29), "deep, all": (8.3, 12.6)}
    for name in (k for k in ("y", "y_flows", "y_shared") if k in z):
        yy = z[name]
        uu = u[: len(yy)]
        print(f"MARKS on {name}: alone " + ", ".join(f"{k} {fits(yy, {k: v}).mean():.1%}" for k, v in (MARKS | deep).items()) + f", start {fits(yy, {}, base, 1600).mean():.1%}")
        amount = {k: v for k, v in MARKS.items() if k != "in time"}
        for text, ok in {"amounts": fits(yy, amount), "all but in time": fits(yy, amount, base, 1600), "all": fits(yy, None, base, 1600), "deep by nation": fits(yy, deep), "deep by nation and start": fits(yy, deep, base, 1600)}.items():
            print(f"  {text}: {ok.sum()} of {len(ok)} left" + (f"; one {spans(yy[ok])[1, OUT.index('one')]:.1f}, in time {spans(yy[ok])[1, OUT.index('in time')]:.0f} (most {yy[ok][:, OUT.index('in time')].max():.0f})" if ok.sum() else ""))
            if ok.sum() >= 40:
                print("    narrowed: " + "; ".join(f"{n} {q.round(2).tolist()}" for n, q, much in ridge(uu, ok) if much > 0.12 or abs(q[1] - 0.5) > 0.12))
    ok = fits(y, {k: v for k, v in MARKS.items() if k != "in time"})
    kinds(g, z, mapped, ok)
    lean(u, ok)
    print("TRADE")
    trade(u, y)
    m, sd = ranges(int(TWO))
    from scipy.special import ndtri

    for text, q in {"before": slice(None), "after the amounts": ok}.items():
        print(f"LEAK, middle of a kind, mm a day, 5, 50, 95 %, {text}: " + "; ".join(f"{k} " + ", ".join(f"{np.exp(m[j] + sd[j] * ndtri(np.clip(v, 1e-4, 1 - 1e-4))):.2f}" for v in np.quantile(u[q][:, LEAKS[j]], (0.05, 0.5, 0.95))) for j, k in enumerate(KIND) if k in ("hard rock", "other till", "clayey till")))
    rainy = np.argsort(-(g["pr"] - g["sun"])[z["s"]].sum(1))
    print("PLACE at like amount, right and found in one, middle draw:")
    for lo, hi in ((8, 12), (12, 16), (16, 20)):
        half, top = (lo + hi) / 200, np.zeros(len(w))
        top[rainy] = np.cumsum(w[rainy]) <= half * w.sum()
        cells = []
        for k in (q for q in ("y", "y_flows", "y_0.02", "y_0.28", "y_1.0") if q in z):
            q = (z[k][:, 0] >= lo) & (z[k][:, 0] < hi)
            cells.append(f"{k} {np.median(z[k][q, OUT.index('one')]):.1f} ({q.sum()})" if q.sum() > 5 else f"{k} -")
        print(f"  bog on {lo} to {hi} %: " + "; ".join(cells) + f"; the wettest ground {place(top[None], w, mapped)[0, 2]:.1f}")
    for k in () if TWO else ("y_0.02", "y_0.28", "y_1.0", "y_4.0"):
        yy = z[k]
        a = fits(yy, {n: v for n, v in MARKS.items() if n != "in time"})
        print(f"  one leak, {k[2:]}: amounts met {a.mean():.1%}; with start {(a & fits(yy, {}, base, 1600)).mean():.1%}; all marks {fits(yy, None, base, 1600).mean():.1%}; deep by nation {fits(yy, deep).mean():.1%}; in time {fits(yy, {'in time': MARKS['in time']}).mean():.1%}")
    if TWO:
        q = fits(y, {"deep, Scotland": (17, 29)})
        print(f"WALES, deep, where Scotland is 17 to 29: {q.sum()} draws, {np.percentile(y[q, OUT.index('deep, Wales')], [5, 50, 95]).round(1)}, 9 or less in {np.mean(y[q, OUT.index('deep, Wales')] <= 9):.0%}; England {np.percentile(y[q, OUT.index('deep, England')], [5, 50, 95]).round(1)}")
        names, f = learnt(u, y, ("deep, all", "deep, England", "deep, Wales", "deep, Scotland"))
        print("READINGS on deep bog, before the marks")
        telling(names, f, False)
        print("and after deep peat by nation")
        telling(names, f, True, bars=deep)
        return
    names, f = learnt(u, y)
    print("READINGS, before the marks")
    telling(names, f, False)
    print("and after the amounts")
    telling(names, f, True)


def lean(u, ok):
    """The ridge: which way what is left lies, in logs or shares of a range."""
    v = np.c_[u[ok][:, LEAKS[:9]].mean(1) * 3, u[ok][:, : len(NAMES)]]
    names, r = ("leak, all kinds", *NAMES), np.corrcoef(v.T)
    pairs = sorted(((abs(r[i, j]), r[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i)), reverse=True)[:8]
    print("RIDGE, likeness between inputs of the draws that are left (0 before): " + "; ".join(f"{b} with {a} {q:+.2f}" for _, q, a, b in pairs))


def kinds(g, z, mapped, ok):
    """Where the draws that are left disagree: spread by square, and each class of ground's part in the national spread."""
    s, w, share = z["s"], z["w"], z["share"].astype(float)[ok]
    nation = (share * w).sum(1) / w.sum()
    tan, rain, warm = g["slope"][s].mean(1), (g["pr"] - g["sun"])[s].sum(1), g["tas"][s].max(1)
    of = {k: g["kind"][s] == j for j, k in enumerate(KIND)}
    of |= {f"slope {a} to {b}": (tan >= a) & (tan < b) for a, b in ((0, 0.03), (0.03, 0.08), (0.08, 0.15), (0.15, 9))}
    of |= {f"spare water {a} to {b} mm": (rain >= a) & (rain < b) for a, b in ((-900, 200), (200, 500), (500, 900), (900, 1500), (1500, 9000))}
    of |= {f"warmest month {a} to {b}": (warm >= a) & (warm < b) for a, b in ((0, 13), (13, 14.5), (14.5, 16), (16, 30))}
    print("WHERE the draws left disagree: % of ground; spread of a square's share, points; part of the national variance, %; mapped, %")
    for k, on in of.items():
        a = (share[:, on] * w[on]).sum(1) / w.sum()
        print(f"  {k:28s} {100 * w[on].sum() / w.sum():5.1f} {100 * np.average(share[:, on].std(0), weights=w[on]):5.1f} {100 * np.cov(a, nation)[0, 1] / nation.var(ddof=1):5.1f} {100 * np.average(mapped[on], weights=w[on]):5.1f}")


def pair(ground, model, deep, england, path, n=40, check=3, cores=4):
    """Does it place bogs better to know the kind of ground? Draws that meet the amounts, each beside itself with one leak for all Britain that grows as much. The first few are grown in full beside the stand-in."""
    from pathlib import Path

    from error_bars import spread_out

    b, z = bring(ground, model, deep, england), np.load(path)
    m, (r, c) = np.load(Path(__file__).parents[1] / "checks/data/peat_map.npz"), b.g["at"][b.s].T
    assert (m["part"][r, c] == 1).all()
    b.mapped = (m["percent"][r, c] >= 50).astype(float)
    ok = np.flatnonzero(fits(z["y"], {k: v for k, v in MARKS.items() if k != "in time"}))
    pick, rows = np.random.default_rng(8).choice(ok, int(n), replace=False), []
    j, at = OUT.index("all"), [OUT.index(k) for k in ("all", "right", "found", "one", "in time")]
    rng = np.random.default_rng(9)
    some = np.sort(rng.choice(len(b.s), 500, replace=False))
    for q, d in enumerate(pick):
        u = z["u"][d]
        b.fixed = None
        own, got = b.read(u), [None, None]
        shown = [b.share.copy()]
        for way, loose in enumerate((False, True)):
            b.loose, (lo, hi) = loose, np.log((0.02, 12.0))
            for _ in range(7):
                b.fixed = float(np.exp((lo + hi) / 2))
                got[way] = b.read(u)
                lo, hi = ((lo + hi) / 2, hi) if got[way][j] > own[j] else (lo, (lo + hi) / 2)
            shown.append(b.share.copy())
            got[way] = np.r_[got[way][at], b.fixed]
        rows.append(np.r_[own[at], *got])
        if q < int(check):
            v, zed, between, steep = unit(u)
            i, k = np.repeat(b.s[some], 5), np.tile(np.arange(5), len(some))
            leaks = [law(zed, between, steep, b.g["kind"][i], b.g["slope"][i, k]) + between * b.eps[i, k], np.full(len(i), np.log(got[0][5]))]
            for name, leak, told in zip(("own leaks", "one leak"), leaks, shown[:2], strict=True):
                start, _ = spread_out(ground, i, k, {a: np.full(len(i), x) for a, x in v.items()}, np.clip(np.exp(leak), 0.01, 30), np.full(len(i), 9), cores, steps=10, years=10)
                true = ((start > 0).reshape(-1, 5) * b.there[some]).mean(1) * b.free[some]
                w, on = b.w[some], b.mapped[some]
                show = lambda x: f"bog {100 * (x * w).sum() / w.sum():.1f} %, right and found {place(x[None], w, on)[0, 2]:.1f}"  # noqa: B023, E731
                print(f"  grown in full, draw {q}, {name}: {show(true)}; the stand-in {show(told[some])}", flush=True)
    a = np.array(rows)
    print(f"{len(a)} draws that meet the amounts; bog, right, found, in one, in time, middle draw: own leaks {np.median(a[:, :5], 0).round(1)}; one leak {np.median(a[:, 5:10], 0).round(1)}, at {np.percentile(a[:, 10], [5, 50, 95]).round(2)} mm a day; one leak with the soils' spread {np.median(a[:, 11:16], 0).round(1)}, at {np.percentile(a[:, 16], [5, 50, 95]).round(2)}")
    for text, d in {"one leak less own": a[:, 8] - a[:, 3], "one leak with spread less own": a[:, 14] - a[:, 3]}.items():
        print(f"  {text}, right and found: {np.median(d):+.1f} ({np.percentile(d, 5):+.1f} to {np.percentile(d, 95):+.1f}), better in {np.mean(d > 0):.0%}")


if __name__ == "__main__":
    {"learn": learn, "learn_deep": learn_deep, "ensemble": ensemble, "sobol": sobol, "hidden": hidden, "read": read, "pair": pair}[sys.argv[1]](*sys.argv[2:])
