"""A leak that differs from place to place, on the structure of whole_range.yaml (spread_leak.yaml). Building squares only. Paths as whole_range.py; SPREAD a folder for what is grown.

uv run --with scikit-learn python experiments/spread_leak.py sample PREPARED SAMPLE SPREAD TOLD          the ground, with eight fifths for each dated peat, and the 30 sets
uv run --with scikit-learn python experiments/spread_leak.py grow PREPARED SPREAD CORES                  each set at six leaks, and two sets with leaks dealt out
uv run --with scikit-learn python experiments/spread_leak.py {prove,mix,full,verdict} PREPARED RIVALS OUT STORE COUNTRIES FOLDER TENTHS SAMPLE WHOLE POINTS SPREAD
uv run --with scikit-learn python experiments/spread_leak.py dates PREPARED SPREAD                       the proof's two sets on every fifth near a dated peat
uv run --with scikit-learn python experiments/spread_leak.py pits PREPARED SPREAD PITS                   THREE on the squares of the Scottish pits, for pits_scots.py of exp/leak-pans; no pit is read"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import error_bars as eb
import numpy as np
import slope_under as su
import whole_joint as wj
import whole_range as wr
from leak_map import KINDS
from scipy.stats import qmc

from wold.history import peat

NODES = np.array((0.05, 0.2, 0.6, 1.5, 4.0, 12.0))  # mm a day
SPAN = {"middle": (0.36, 5.35, True), "width": (0.7, 2.3, False), "mapped": (0.0, 0.85, False)}
UNDER = (0.10, 0.41)  # mm a day, measured under blanket bog and upland mire
SETS, NEAR, DATED, CORES, DEALS = 30, 14, 8, 6, 4
GRID = np.linspace(np.log(1e-4), np.log(1e5), 800)
MIDDLES = np.array([np.log(a * b) / 2 for _, (a, b) in KINDS.values()])  # of the flows alone
WIDE = {**wj.TWO, "down": UNDER}
T = None


def kinds(g):
    """How far each kind of ground stands from the middle of all ground with over 100 mm to spare, in deviations between kinds."""
    q = g["sampled"] & ((g["pr"] - g["sun"]).sum(1) > 100) & (g["kind"] >= 0)
    w = np.bincount(g["kind"][q], minlength=len(MIDDLES)) / q.sum()
    m = w @ MIDDLES
    return np.append((MIDDLES - m) / np.sqrt(w @ (MIDDLES - m) ** 2), 0.0)  # the last, ground of no kind


def sample(ground, old, folder, told):
    Path(folder).mkdir(exist_ok=True)
    g, z, t = np.load(ground), np.load(old), np.load(told)
    rng, near, rows = np.random.default_rng(920), g["near"], []
    for j in range(len(near)):
        sure = z["at"][z["dated"][z["place"] == j]]
        q = near[j][near[j] >= 0]
        f = np.argwhere(g["there"][q])
        every = [v for v in zip(q[f[:, 0]], f[:, 1], strict=True) if v not in {tuple(a) for a in sure}]
        rest = [every[a] for a in rng.permutation(len(every))[: DATED - len(sure)]]
        rows += [(j, *a, 1.0) for a in sure] + [(j, *a, len(every) / len(rest)) for a in rest]
    rows = np.array(rows)
    one, two = z["at"][z["national"]], z["at"][z["thin"]]
    at, back = np.unique(np.concatenate([one, two, rows[:, 1:3].astype(int)]), axis=0, return_inverse=True)
    a, b = len(one), len(one) + len(two)
    keep = {k: z[k] for k in z.files if k not in ("at", "national", "thin", "dated", "place")}
    np.savez_compressed(Path(folder) / "sample.npz", at=at, national=back[:a], thin=back[a:b], dated=back[b:], place=rows[:, 0].astype(int), stands=rows[:, 3], **keep)
    v = {k: t[f"{k}_0"] if k in wj.FLOOR else np.exp(t[f"{k}_0"]) for k in (*wj.TWO, *wj.FLOOR)}
    o = np.argsort(wj.score(v))
    take, u = list(o[:NEAR]), t["u"]
    x = np.c_[u[:, 1:-1], u[:, -1] >= 0.5]  # all but the leak
    d = np.min([((x - x[j]) ** 2).sum(1) for j in take], 0)
    while len(take) < SETS:  # the rest from the first wave, as unlike one another as can be, four in five with the summer limit on
        ok = np.char.startswith(t["names"].astype(str), "a") & ((u[:, -1] < 0.5) | ((len(take) - NEAR) % 5 == 4))
        take.append(int(np.argmax(np.where(ok, d, -1))))
        d = np.minimum(d, ((x - x[take[-1]]) ** 2).sum(1))
    np.savez(Path(folder) / "sets.npz", u=u[take], names=t["names"][take])
    print(f"{len(at):,} fifths; sets {' '.join(t['names'][take])}; {(u[take][:, -1] >= 0.5).sum()} without the summer limit")


def lean(middle, width, mapped, kind, chance):
    return np.exp(np.log(middle) + width * (np.sqrt(mapped) * kind + np.sqrt(1 - mapped) * chance))


TRIED = ((0, 1.4, 1.7, 0.6), (20, 1.4, 1.7, 0.6))  # set, middle, width, part that goes with the map


def save(job):
    path, *rest = job
    out = wr.one(rest)
    with open(path.with_suffix(".part"), "wb") as f:
        np.savez_compressed(f, **out)
    path.with_suffix(".part").rename(path)


def grow(ground, folder, cores):
    folder, t = Path(folder), time.time()
    at, u, g = np.load(folder / "sample.npz")["at"].T, np.load(folder / "sets.npz")["u"], np.load(ground)
    k, jobs = kinds(g)[g["kind"][at[0]]], []
    for c, *how in TRIED:
        for d in range(DEALS):
            jobs.append((folder / f"dealt-{c:02d}-{d}.npz", "s", u[c], "", at, 0, lean(*how, k, np.random.default_rng([921, d]).normal(size=len(k)))))
    jobs += [(folder / f"s{c:02d}-{j}.npz", "s", u[c], "", at, 0, np.full(len(k), x)) for c in range(SETS) for j, x in enumerate(NODES)]
    jobs = [j for j in jobs if not j[0].exists()]
    with ProcessPoolExecutor(int(cores), initializer=eb.load, initargs=(ground,)) as pool:
        for n, f in enumerate(as_completed([pool.submit(save, j) for j in jobs]), 1):
            f.result()
            if n % 30 == 0 or n == len(jobs):
                print(f"{n} of {len(jobs)} in {time.time() - t:.0f} s", flush=True)


def hats(x):
    """Share of each node in a leak, straight between nodes in its log and level beyond the ends."""
    n = np.log(NODES)
    return np.stack([np.interp(x, n, e) for e in np.eye(len(n))], -1)


def spread(middle, width, mapped, score):
    """Weight of each node for each kind of ground, and the weight of each step of GRID."""
    s = max(width * np.sqrt(1 - mapped), 0.02)
    p = np.exp(-((GRID - (np.log(middle) + width * np.sqrt(mapped) * score[:, None])) ** 2) / (2 * s**2))
    p /= p.sum(1, keepdims=True)
    return p @ hats(GRID), p


class Mix:
    """One set grown at all nodes, read under any spread of leaks."""

    def __init__(self, t, folder, c):
        z = [np.load(Path(folder) / f"s{c:02d}-{j}.npz") for j in range(len(NODES))]
        self.deep, self.start, self.down = (np.stack([a[k] for a in z], -1) for k in ("deep", "start", "down"))
        self.t = t

    def __call__(self, w):
        """`w`: weight of each node for each row grown."""
        t, out = self.t, []
        q = t.nat
        bog = (self.deep[q] >= t.cut[:, None]) * w[q]
        x = bog.sum(1) * t.z["share"]
        late = ~(self.start[t.z["dated"]] > t.g["near_age"][t.z["place"]][:, None])
        miss = np.log(np.maximum((late * w[t.z["dated"]]).sum(1), 1e-9)) * t.z["stands"]
        hit = 1 - np.exp(np.bincount(t.z["place"], miss, minlength=len(t.g["near"])))
        has, th = (t.g["near"] >= 0).any(1), t.z["thin"]
        for j, h in enumerate(t.halves):
            v = {name: 100 * x[f(h)[t.r]].sum() / f(h).sum() for name, f in t.groups.items()}
            a, b = (x[(m & h)[t.r]].sum() / (m & h).sum() for m in t.wet)
            v["slope"] = b / a if a > 1e-3 else np.nan
            i = th[np.ones(len(th), bool) if j == 0 else t.thin_half == j - 1]
            depth = [middle(self.deep[r], w[r] * (self.deep[r] >= peat.BOG_M)) for lo, hi in (su.THIN[0], su.THIN[3]) for r in [i[(t.deg[i] >= lo) & (t.deg[i] < hi)]]]
            v["thinning"] = depth[1] / depth[0]
            r = np.flatnonzero((h & t.s.known)[t.r])
            shared = (x[r] * t.truth[r]).sum()
            all_ = (h & t.s.known).sum()
            f1 = 200 * shared / (x[r].sum() + t.s.deep[h & t.s.known].sum())
            v["place"] = f1 - np.interp(100 * x[r].sum() / all_, *zip(*[a[j] for a in t.line], strict=True))
            v["dates"] = 100 * hit[has & (np.ones(len(has), bool) if j == 0 else t.date_half == j - 1)].mean()
            v["down"] = middle(self.down[q[r]], bog[r] * t.z["share"][r][:, None])
            out.append(v)
        return out

    def ground(self, p, kind):
        """Middle of the ground's own leak under deep bog, and the share of it on ground that leaks over 1 mm a day."""
        b = np.stack([((self.deep[self.t.nat] >= self.t.cut[:, None]) * self.t.z["share"][:, None])[kind[self.t.nat] == c].sum(0) for c in range(-1, len(p) - 1)])[np.r_[1 : len(p), 0]]
        m = ((b @ hats(GRID).T) * p).sum(0)
        if m.sum() <= 0:
            return np.nan, np.nan
        return np.exp(np.interp(0.5, np.cumsum(m) / m.sum(), GRID)), m[GRID > 0].sum() / m.sum()


def middle(x, w, part=0.5):
    x, w = x.ravel(), w.ravel()
    if w.sum() <= 0:
        return np.nan
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][min(np.searchsorted(c, part * c[-1]), len(o) - 1)]


def judged(v, j, t, eight=True):
    """Joint score, and how many marks fail, on the whole (0) or a half."""
    ratio = {k: t.mapped[j][k] / t.mapped[0][k] for k in t.mapped[0]} if j else {}
    p = wj.parts(v, ratio)
    if eight:
        z = (np.log(max(v["down"], 1e-4)) - np.log(np.prod(UNDER)) / 2) / (np.log(UNDER[1] / UNDER[0]) / 2 / 1.645) if np.isfinite(v["down"]) else 3.0
        p["down"] = z**2
    fails = [k for k in p if p[k] > (1.645**2 if k not in wj.FLOOR else 0)]
    return float(sum(p.values())), fails


def told(a):
    import contextlib
    import io

    global T
    ground, rivals, out, store, countries, folder, tenths, _, whole, points, here = a
    with contextlib.redirect_stdout(io.StringIO()):
        T = wr.Told(rivals, out, store, countries, tenths, ground, Path(here) / "sample.npz", points)
    at = np.load(Path(whole).parent / "whole-sample.npz")["at"]  # R0 was grown on round 9's rows, which hold all the nations' fifths
    row = {tuple(v): j for j, v in enumerate(at)}
    back = np.array([row.get(tuple(v), -1) for v in T.z["at"]])
    T.line = sorted([T.placed(np.where(back >= 0, np.load(p)["deep"][back], 0)) for p in Path(whole).glob("r0-*.npz")], key=lambda v: v[0][0])
    T.kind = T.g["kind"][T.z["at"][:, 0]]
    T.score = kinds(T.g)
    return T, here


def prove(*a):
    t, here = told(a)
    k, every = t.score[t.kind], []
    for c, *how in TRIED:
        m, w = Mix(t, here, c), spread(*how, t.score)[0]
        print(f"set {c}, leaks about {how[0]} mm a day, width {how[1]}, part with the map {how[2]}: dealt and grown | the same leaks by weights between nodes")
        for d in range(DEALS):
            x = lean(*how, k, np.random.default_rng([921, d]).normal(size=len(k)))
            z = np.load(Path(here) / f"dealt-{c:02d}-{d}.npz")
            real = Mix.__new__(Mix)
            real.t, real.deep, real.start, real.down = t, *(z[v][:, None] for v in ("deep", "start", "down"))
            t.z["stands"], kept = np.ones(len(t.z["stands"])), t.z["stands"]  # the same eight fifths either way
            one, two = real(np.ones((len(x), 1)))[0], m(hats(np.log(x)))[0]
            t.z["stands"] = kept
            every.append([two[v] - one[v] if v in ("England", "Wales", "Scotland", *wj.FLOOR) else np.log(two[v] / one[v]) for v in one])
            print("  " + ", ".join(f"{v} {one[v]:.2f} | {two[v]:.2f}" for v in one) + f"; joint {judged(one, 0, t)[0]:.1f} | {judged(two, 0, t)[0]:.1f}")
        print("  by weights over all deals: " + ", ".join(f"{v} {b:.2f}" for v, b in m(w[t.kind])[0].items()))
    e = np.array(every)
    print("root mean square, and mean, of weights less grown (slope, thinning, down by log): " + ", ".join(f"{v} {np.sqrt((e[:, j] ** 2).mean()):.2f}, {e[:, j].mean():+.2f}" for j, v in enumerate(one)))


def draws(n=2048):
    u = qmc.Sobol(3, seed=922).random(n)
    return np.stack([lo * (hi / lo) ** x if r else lo + (hi - lo) * x for (lo, hi, r), x in zip(SPAN.values(), u.T, strict=True)], 1)


ONE = np.geomspace(0.05, 12, 60)


def one_set(job):
    c, here = job
    m, rows = Mix(T, here, c), []
    hows = [(x, 0.0, 0.0) for x in ONE] + [tuple(x) for x in draws()]
    for how in hows:
        w, p = spread(*how, T.score) if how[1] else (np.repeat(hats(np.log(how[0]))[None], len(T.score), 0), None)
        v = m(w[T.kind])
        own = m.ground(p, T.kind) if p is not None else (how[0], float(how[0] > 1))
        rows.append([c, *how, *[judged(v[j], j, T)[0] for j in range(3)], *[len(judged(v[j], j, T)[1]) for j in range(3)], judged(v[0], 0, T, False)[0], *own, *[v[0][k] for k in v[0]]])
    return np.array(rows, float)


HEAD = ("set", "middle", "width", "mapped", "s0", "s1", "s2", "f0", "f1", "f2", "seven", "own", "fast")


def mix(*a):
    t, here = told(a)
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        x = np.concatenate(list(pool.map(one_set, [(c, here) for c in range(SETS)])))
    names = list(HEAD) + list(Mix(t, here, 0)(np.ones((len(t.kind), len(NODES))) / len(NODES))[0])
    np.savez_compressed(Path(here) / "mixed.npz", x=x, names=names)
    report(x, names, here)


def report(x, names, here):
    d, made = {k: x[:, j] for j, k in enumerate(names)}, np.sort(wj.simulated() + np.random.default_rng(913).normal(size=1_000_000)[:] ** 2)
    line, sets = np.quantile(made, 0.95), np.load(Path(here) / "sets.npz")["names"]
    one = d["width"] == 0
    marks = names[len(HEAD) :]
    print(f"eight marks: a score of {line:.1f} has chance 0.05. {SETS} sets; one leak at {one.sum() // SETS} values, and {(~one).sum() // SETS:,} spreads")
    for text, q in (("one leak", one), ("a spread", ~one)):
        o = np.flatnonzero(q)
        s1, s2, s0 = d["s1"][o], d["s2"][o], d["s0"][o]
        kept = s1 <= line
        print(f"{text}: meet all eight marks, whole {(d['f0'][o] == 0).sum()}, filter half {(d['f1'][o] == 0).sum()}, test half {(d['f2'][o] == 0).sum()}; fewest marks failed {int(d['f0'][o].min())}")
        print(f"  joint chance 0.05 or more: whole {(s0 <= line).sum()} in {len(set(d['set'][o][s0 <= line]))} sets; filter half {kept.sum()} in {len(set(d['set'][o][kept]))} sets, of them on the test half {(s2[kept] <= line).sum()}; test half, all {(s2 <= line).mean():.3%}")
        b = o[np.argsort(s1)[:1]][0]
        print(f"  best on the filter half: {d['s1'][b]:.1f} (chance {wj.chance(d['s1'][b], made):.3f}), on the test half {d['s2'][b]:.1f} ({wj.chance(d['s2'][b], made):.3f})")
        top = []
        for j in o[np.argsort(s0)]:
            if d["set"][j] not in [d["set"][i] for i in top]:
                top.append(j)
            if len(top) == 8:
                break
        for j in top:
            print(f"  {sets[int(d['set'][j])]} middle {d['middle'][j]:.2f}, width {d['width'][j]:.2f}, mapped {d['mapped'][j]:.2f}: joint {d['s0'][j]:.1f} (chance {wj.chance(d['s0'][j], made):.3f}), halves {d['s1'][j]:.1f}, {d['s2'][j]:.1f}; " + ", ".join(f"{k} {d[k][j]:.2f}" for k in marks) + f"; ground's own leak under deep bog {d['own'][j]:.2f}, over 1 mm a day under {100 * d['fast'][j]:.0f} %")
    best = np.array([[d[s][(d["set"] == c) & q].min() for q in (one, ~one) for s in ("s0", "seven")] for c in range(SETS)])
    gain = best[:, 0] - best[:, 2]
    print(f"gain of a spread on one leak, eight marks: best of all {best[:, 0].min():.1f} to {best[:, 2].min():.1f}; set by set, 5, 50, 95 % {np.quantile(gain, (0.05, 0.5, 0.95)).round(1).tolist()}, over 6.0 (two numbers, 5 %) in {(gain > 6).sum()} of {SETS}; the old seven marks {best[:, 1].min():.1f} to {best[:, 3].min():.1f}")
    q = (~one) & (d["s0"] <= max(line, np.sort(d["s0"][~one])[200]))
    print(f"the {q.sum()} nearest spreads, 5, 50, 95 %: " + "; ".join(f"{k} " + ", ".join(f"{v:.2f}" for v in np.quantile(d[k][q], (0.05, 0.5, 0.95))) for k in ("middle", "width", "mapped", "own", "fast")))
    print("  least joint score by " + "; ".join(f"{k} " + ", ".join(f"to {b:.2f}: {d['s0'][(~one) & (d[k] >= a) & (d[k] < b)].min():.1f}" for a, b in zip(e[:-1], e[1:], strict=True)) for k, e in {"middle": (0.36, 0.7, 1.4, 2.8, 5.36), "width": (0.7, 1.1, 1.5, 1.9, 2.31), "mapped": (0, 0.2, 0.4, 0.6, 0.86)}.items()))
    strict = (d["own"] >= UNDER[0]) & (d["own"] <= UNDER[1]) & ~one
    print(f"  told beside: spreads whose ground itself leaks {UNDER[0]} to {UNDER[1]} under deep bog, {strict.mean():.1%}; their least joint score {d['s0'][strict].min() if strict.any() else np.nan:.1f}")


THREE = {"c0049": (3, 3.3052, 0.9322, 0.8356), "b0054": (12, 3.7168, 0.8743, 0.8384), "c0141": (13, 5.2373, 0.7065, 0.6656)}  # the best spread of the three best sets, by `mix`
BESIDE = {"c0106": (1, None, 0.0, 0.0)}  # the best of one leak on all the ground, at its own leak


def deal(k, how, u, seed):
    """Leaks for rows of kinds `k` standardised as `kinds` of all the ground."""
    middle_, *rest = how
    return lean(wr.values(u)["leak"] if middle_ is None else middle_, *rest, k, np.random.default_rng(seed).normal(size=len(k)))


def dates(ground, folder):
    g, folder = np.load(ground), Path(folder)
    near, u, score = g["near"], np.load(folder / "sets.npz")["u"], kinds(g)
    has = (near >= 0).any(1)
    rows = np.array([(j, q, f) for j in np.flatnonzero(has) for q in near[j][near[j] >= 0] for f in np.flatnonzero(g["there"][q])])
    at, back = np.unique(rows[:, 1:], axis=0, return_inverse=True)
    k, bits = score[g["kind"][at[:, 0]]], np.array_split(np.arange(len(at)), 12)
    with ProcessPoolExecutor(CORES, initializer=eb.load, initargs=(ground,)) as pool:
        for c, *how in TRIED:
            got = []
            for d in range(DEALS):
                x = lean(*how, k, np.random.default_rng([940, d]).normal(size=len(k)))
                start = np.concatenate([z["start"] for z in pool.map(wr.one, [("s", u[c], "", tuple(at[b].T), 0, x[b]) for b in bits])])
                hit = np.zeros(len(near), bool)
                np.logical_or.at(hit, rows[:, 0], start[back.ravel()] > g["near_age"][rows[:, 0]])
                got.append(100 * hit[has].mean())
            print(f"set {c}, all {len(at):,} fifths near a dated peat, leaks dealt, grown: dates {np.round(got, 1).tolist()}, mean {np.mean(got):.1f}", flush=True)


def pits(ground, folder, pits):
    g, pits, u = np.load(ground), Path(pits), np.load(Path(folder) / "sets.npz")["u"]
    score, p, h = kinds(g), np.load(pits / "pits.npz"), eb.load(str(pits / "prepared.npz"))
    i, k = np.nonzero(h["there"][p["row"]])
    at = p["row"][i], k
    for name, (c, *how) in THREE.items():
        for seed in range(3):
            path = pits / f"spread-{name}-{seed}.npz"
            if path.exists():
                continue
            every = np.repeat(score[h["kind"]], 5)  # a leak for each fifth of each square, so that two pits on one square share it
            x = deal(every, how, u[c], [924, seed]).reshape(-1, 5)[at]
            deep = np.full(h["there"][p["row"]].shape, np.nan)
            deep[i, k] = wr.one(("s", u[c], "", at, seed, x))["deep"]
            np.savez_compressed(path, deep=deep, how=np.array(how))
            print(path.name, deep.shape, flush=True)


def full(*a):
    """THREE, and BESIDE, grown on all the ground with leaks dealt out; the seed turns the weather and the deal."""
    ground, here = a[0], Path(a[-1])
    g, u = eb.load(ground), np.load(here / "sets.npz")["u"]
    at = np.nonzero(g["there"] & ((g["pr"] - g["sun"]).sum(1) > 100)[:, None])
    bits, k = np.array_split(np.arange(len(at[0])), 90), kinds(g)[g["kind"][at[0]]]
    with ProcessPoolExecutor(CORES, initializer=eb.load, initargs=(ground,)) as pool:
        for name, (c, *how) in (THREE | BESIDE).items():
            for seed in range(3):
                path = here / f"full-{name}-{seed}.npz"
                if path.exists():
                    continue
                x = deal(k, how, u[c], [923, seed])
                got = {v: np.zeros(g["there"].shape, "f4") for v in ("start", "deep", "season", "down", "leak")}
                got["leak"][at] = x
                for b, z in zip(bits, pool.map(wr.one, [("s", u[c], "", (at[0][b], at[1][b]), seed, x[b]) for b in bits]), strict=True):
                    for v in ("start", "deep", "season", "down"):
                        got[v][at[0][b], at[1][b]] = z[v]
                np.savez_compressed(path, how=np.array(how, float), **got)
                print(path.name, flush=True)


def verdict(*a):
    t, here = told(a)
    made = np.sort(wj.simulated() + np.random.default_rng(913).normal(size=1_000_000) ** 2)
    read, g, s, n = wr.whole(t, a[5], a[8]), t.g, t.s, t.n
    cut, names = np.where(s.scots, 0.5, 0.4)[:, None], [*KINDS]
    for p in sorted(Path(here).glob("full-*.npz")):
        z = np.load(p)
        w = (s.free * s.known)[:, None] * np.ones(5)
        bog, leak, kind = (z["deep"][n] >= cut) * w, z["leak"][n], g["kind"][n]
        v = read(z) | {"down": middle(z["down"][n], bog)}
        x, fails = judged(v, 0, t)
        wet = w * ((g["pr"] - g["sun"])[n].sum(1) >= 700)[:, None] * (leak > 0)
        fast = lambda q: 100 * (q * (leak > 1)).sum() / max(q.sum(), 1e-9)  # noqa: E731
        print(f"  {p.stem[5:]} (middle {z['how'][0]:.2f}, width {z['how'][1]:.2f}, mapped {z['how'][2]:.2f}): joint {x:.1f}, chance {wj.chance(x, made):.3f}, without the eighth {judged(v, 0, t, False)[0]:.1f}; fails {', '.join(fails) or 'none'}; " + ", ".join(f"{k} {y:.2f}" for k, y in v.items()))
        print(f"    ground's own leak, middle: under deep bog {middle(leak, bog):.2f}, on ground over 700 mm {middle(leak, wet):.2f}; over 1 mm a day under {fast(bog):.0f} % and {fast(wet):.0f} %; by kind, ground over 700 mm: " + ", ".join(f"{k} {fast(wet * (kind == j)[:, None]):.0f}" for j, k in enumerate(names) if wet[kind == j].sum() > 0.01 * wet.sum()))


if __name__ == "__main__":
    {"sample": sample, "grow": grow, "prove": prove, "mix": mix, "full": full, "dates": dates, "pits": pits, "verdict": verdict}[sys.argv[1]](*sys.argv[2:])
