"""The last search, under the marks of a Britain never cut or drained (whole_last.yaml). Building squares only. Paths as whole_range.py, then LAST, a folder for what is made here.

uv run --with scikit-learn python experiments/whole_last.py WHAT PREPARED RIVALS OUT STORE COUNTRIES FOLDER TENTHS SAMPLE WHOLE POINTS LAST [PITS]
sunk     water going down under the deep bogs of the 660, which were saved without it
tell     every draw's marks, kept in LAST/told.npz
pick     the fresh wave, by the stand-in on the filter half
grow     it
judge    box and joint, filter half and then test half
full     the best three, all the ground, three seeds
verdict  them, and those of whole_range.yaml
pits     their mean peat on wet Scottish ground at the blind pits' squares; no pit is read
try      the score on made-up values (takes no path)
worth    what a reading is worth on what is left"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import contextlib
import io
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import error_bars as eb
import numpy as np
import whole_range as wr
import whole_stand as ws
from scipy.stats import norm, qmc


CORES, LINE = 6, 14.2  # LINE: the joint score of eight marks that a true model passes in 5 % of cases (spread_leak.yaml)
ASIS = {"England": (1.4, 2.4, 3.4), "Wales": (2.5, 3.3, 4.5)}  # as the ground is today (natural_marks.yaml)
MARKS = {"England": (1.4, 2.6, 4.7), "Wales": (2.5, 3.6, 5.7), "Scotland": (20.0, 25.0, 35.0), **{k: (a, (a * b) ** 0.5, b) for k, (a, b) in {"slope": (0.39, 0.87), "thinning": (0.10, 0.29), "down": (0.10, 0.41)}.items()}}
FLOOR = {"place": (0.0, 1.9), "dates": (60.0, 5.6)}
KEYS = (*MARKS, *FLOOR)
MORE = ("Britain", "store", "start", "start_hill", "depth_wet", "water_10")
OTHER = {"as the marks stand": {}, "Wales as today": {"Wales": ASIS["Wales"]}, "England as today": {"England": ASIS["England"]}, "both as today": ASIS}
T = None


def squares(v, ratio=None, marks=MARKS):
    """Squared misfit of each mark: from its middle, over its own half width on that side / 1.645, in logs; place and dates under their floor alone. So each mark's ends stand at 5 and 95 % and its middle at 50, and a true model's misfits are normal as before."""
    out = {}
    for k, (lo, mid, hi) in marks.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.log(np.asarray(v[k], float)) - np.log(mid * (ratio or {}).get(k, 1.0))
        z = 1.645 * d / np.where(d > 0, np.log(hi / mid), np.log(mid / lo))
        out[k] = np.where(np.isfinite(z), z**2, 9.0)
    for k, (lo, half) in FLOOR.items():
        z = np.minimum(np.asarray(v[k], float) - lo, 0) / (half / 1.645)
        out[k] = np.where(np.isfinite(z), z**2, 9.0)
    return out


def joint(v, ratio=None, marks=MARKS):
    return np.sum(list(squares(v, ratio, marks).values()), 0)


def over(v, ratio=None, marks=MARKS):
    """How far each mark is missed, in its own half widths beyond its end."""
    return {k: np.maximum(np.sqrt(q) / 1.645 - (k not in FLOOR), 0) for k, q in squares(v, ratio, marks).items()}


def ratios(t, h):
    return {k: t.mapped[h][k] / t.mapped[0][k] for k in t.mapped[0]} if h else {}


def told(a):
    with contextlib.redirect_stdout(io.StringIO()):
        t = wr.Told(*a[1:5], a[6], a[0], a[7], a[9], [str(p) for p in Path(a[8]).glob("r0-*.npz")])
    return t


def under(job):
    path, at, rows, to = job
    z = np.load(path)
    out = np.full(len(at[0]), np.nan, "f4")
    if len(rows):
        got = wr.one(("s", z["u"], "", (at[0][rows], at[1][rows]), 0))
        out[rows] = got["down"]
        np.savez_compressed(to, down=out, same=np.mean(np.abs(got["deep"] - z["deep"][rows]) < 0.02))
    else:
        np.savez_compressed(to, down=out, same=1.0)


def sunk(*a):
    t, last, start = told(a), Path(a[10]), time.time()
    at, jobs = t.z["at"].T, []
    for p in sorted(q for c in "abc" for q in Path(a[8]).glob(f"{c}[0-9]*.npz")):
        to = last / f"down-{p.stem}.npz"
        if not to.exists():
            jobs.append((p, at, np.unique(t.nat[np.load(p)["deep"][t.nat] >= t.cut]), to))
    jobs.sort(key=lambda j: -len(j[2]))
    print(f"{len(jobs)} draws, {sum(len(j[2]) for j in jobs):,} fifths under deep bog", flush=True)
    with ProcessPoolExecutor(CORES, initializer=eb.load, initargs=(a[0],)) as pool:
        for n, f in enumerate(as_completed([pool.submit(under, j) for j in jobs]), 1):
            f.result()
            if n % 60 == 0 or n == len(jobs):
                print(f"{n} in {time.time() - start:.0f} s", flush=True)


def marks_of(job):
    path, down = job
    z = dict(np.load(path))
    rows = T(z)
    d = np.load(down)["down"] if down else z["down"]
    bog = (z["deep"][T.nat] >= T.cut) * T.z["share"]
    return z["u"], [[*[rows[h][k] if k != "down" else middle(d[T.nat], bog * (q & T.s.known)[T.r]) for k in KEYS]] for h, q in enumerate(T.halves)], [rows[0][k] for k in MORE]


def middle(x, w):
    return wr.reading.middle(x[w > 0], w[w > 0]) if (w > 0).any() else np.nan


def tell(*a):
    global T
    T, last = told(a), Path(a[10])
    jobs = [(p, last / f"down-{p.stem}.npz") for p in sorted(q for c in "abc" for q in Path(a[8]).glob(f"{c}[0-9]*.npz"))] + [(p, None) for p in sorted(last.glob("d[0-9]*.npz"))]
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        u, y, more = zip(*pool.map(marks_of, jobs), strict=True)
    np.savez_compressed(last / "told.npz", names=[p.stem for p, _ in jobs], u=u, y=y, more=more, ratio=[[ratios(T, h).get(k, 1.0) for k in KEYS] for h in range(3)])
    print(f"{len(jobs)} draws told; regrown fifths within 2 cm of the saved ones, %: {100 * np.mean([np.load(d)['same'] for _, d in jobs if d]):.1f}")


def kept(last):
    z = np.load(Path(last) / "told.npz")
    r = [dict(zip(KEYS, q, strict=True)) for q in z["ratio"]]
    return z["names"], z["u"], [dict(zip(KEYS, z["y"][:, h].T, strict=True)) for h in range(3)], dict(zip(MORE, z["more"].T, strict=True)), r


def teach(job):
    return ws.Stand(*job)


def plain(k, y):
    return np.asarray(y, float) if k in FLOOR else np.log(np.maximum(y, 0.02))


def pick(*a):
    """Taught on the first two waves, and on the filter half alone. Half the candidates lie over the whole ranges, half are crossings of the 30 draws best there."""
    names, u, v, _, r = kept(a[10])
    clean = ~np.char.startswith(names, "c")
    x, rng = ws.warm(u)[clean], np.random.default_rng(930)
    y = {k: v[1][k][clean] for k in KEYS}
    best = np.argsort(joint(y, r[1]))[:30]
    n = 2**17
    cross = np.clip(x[best][rng.integers(30, size=(n, x.shape[1])), np.arange(x.shape[1])] + rng.normal(0, 0.1, (n, x.shape[1])), 0, 1)
    cross[:, -1] = x[best][rng.integers(30, size=n), -1]
    far = np.r_[ws.warm(qmc.Sobol(x.shape[1], seed=931).random(n)), cross]
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        stand = dict(zip(KEYS, pool.map(teach, [(x, plain(k, y[k])) for k in KEYS]), strict=True))
        got = {k: np.concatenate(list(pool.map(ws.apply, [(stand[k], b) for b in np.array_split(far, CORES)]))) for k in KEYS}
    score = joint({k: q if k in FLOOR else np.exp(q) for k, q in got.items()}, r[1])
    near = np.argsort(score)[:600]
    take, d = [near[0]], np.full(600, np.inf)
    for _ in range(149):
        d = np.minimum(d, ((far[near] - far[take[-1]]) ** 2).sum(1))
        take.append(near[np.argmax(d)])
    np.savez(Path(a[10]) / "fresh.npz", u=far[take], score=score[take])
    print(f"by the stand-in, filter half: least joint score {score.min():.1f}, the 600 nearest reach {score[near[-1]]:.1f}; {LINE} or less in {(score[:n] <= LINE).mean():.3%} of the whole ranges and {(score[n:] <= LINE).mean():.1%} of crossings; of the 150 taken {(np.array(take) >= n).sum()} are crossings")


def grow(*a):
    u = np.load(Path(a[10]) / "fresh.npz")["u"]
    wr.run(a[0], a[7], a[10], CORES, [(f"d{j:04d}", q) for j, q in enumerate(u)])


def best(last):
    """Three draws: kept on the filter half and passed on the test half, by the filter's score; then kept and not passed; then the rest. None from the third wave, which was chosen on all the ground."""
    names, _, v, _, r = kept(last)
    s = [joint(v[h], r[h]) for h in range(3)]
    order = np.lexsort((s[1], s[2] > LINE, s[1] > LINE, np.char.startswith(names, "c")))
    return [str(q) for q in names[order[:3]]]


def judge(*a):
    import whole_joint as wj

    names, u, v, more, r = kept(a[10])
    made = np.sort(wj.simulated() + np.random.default_rng(913).normal(size=1_000_000) ** 2)
    wave = np.array([q[0] for q in names])
    for text, other in OTHER.items():
        m = MARKS | other
        s = [joint(v[h], r[h], m) for h in range(3)]
        n = [np.sum([q > 0 for q in over(v[h], r[h], m).values()], 0) for h in range(3)]
        print(f"{text}: " + " | ".join(f"{k} {m[k][0]:.3g}, {m[k][1]:.3g}, {m[k][2]:.3g}" for k in ("England", "Wales", "Scotland")))
        for lab, q in {"first wave": wave == "a", "second": wave == "b", "fresh": wave == "d", "third, chosen on all ground": wave == "c"}.items():
            if q.any():
                k, b = q & (s[1] <= LINE), q & (n[1] == 0)
                print(f"  {lab}, {q.sum()}: filter half joint keeps {k.sum()}, of them the test half passes {(s[2][k] <= LINE).sum()}; box keeps {b.sum()}, passes {(n[2][b] == 0).sum()}. Test half alone, all draws: joint {(s[2][q] <= LINE).sum()}, box {(n[2][q] == 0).sum()}. Whole sample: joint {(s[0][q] <= LINE).sum()}, box {(n[0][q] == 0).sum()}; least joint {s[0][q].min():.1f}, filter {s[1][q].min():.1f}, test {s[2][q].min():.1f}")
    s, f = [joint(v[h], r[h]) for h in range(3)], [over(v[h], r[h]) for h in range(3)]
    print("each mark met, % of draws, first wave, and fresh: " + ", ".join(f"{k} {100 * (f[0][k][wave == 'a'] == 0).mean():.0f}, {100 * (f[0][k][wave == 'd'] == 0).mean() if (wave == 'd').any() else np.nan:.0f}" for k in KEYS))
    for text, o in {"lowest on the filter half, third wave left out": np.argsort(s[1] + 1e3 * (wave == "c"))[:12], "lowest on the whole sample": np.argsort(s[0])[:12]}.items():
        print(text)
        for j in o:
            print(f"  {names[j]}: joint {s[0][j]:.1f} (chance {wj.chance(s[0][j], made):.3f}), halves {s[1][j]:.1f}, {s[2][j]:.1f}; " + ", ".join(f"{k} {v[0][k][j]:.2f}" for k in KEYS) + f"; misses {', '.join(k for k in KEYS if f[0][k][j] > 0) or 'none'} | " + ", ".join(f"{k} {q:.3g}" for k, q in wr.values(u[j]).items()))
    print("the best three: " + ", ".join(best(a[10])))


def full(*a):
    """The best three on all the ground; and water down under the deep bogs of those of whole_range.yaml, saved without it."""
    g, last = eb.load(a[0]), Path(a[10])
    at = np.nonzero(g["there"] & ((g["pr"] - g["sun"]).sum(1) > 100)[:, None])
    bits = np.array_split(np.arange(len(at[0])), 90)
    with ProcessPoolExecutor(CORES, initializer=eb.load, initargs=(a[0],)) as pool:
        for name in best(last):
            u = np.load(next(p for p in (last / f"{name}.npz", Path(a[8]) / f"{name}.npz") if p.exists()))["u"]
            for seed in range(3):
                path = last / f"full-{name}-{seed}.npz"
                if path.exists():
                    continue
                got = {k: np.zeros(g["there"].shape, "f4") for k in ("start", "deep", "season", "down")}
                for b, z in zip(bits, pool.map(wr.one, [("s", u, "", (at[0][b], at[1][b]), seed) for b in bits]), strict=True):
                    for k in got:
                        got[k][at[0][b], at[1][b]] = z[k]
                np.savez_compressed(path, **got)
                print(path.name, flush=True)
        for p in sorted(Path(a[8]).glob("full-*.npz")):
            path, z = last / f"old-{p.stem[5:]}.npz", np.load(p)
            if path.exists():
                continue
            u, row = np.load(p.parent / f"{p.stem[5:-2]}.npz")["u"], np.nonzero(z["deep"] >= 0.4)
            down = np.zeros(z["deep"].shape, "f4")
            cut = np.array_split(np.arange(len(row[0])), 12)
            for b, q in zip(cut, pool.map(wr.one, [("s", u, "", (row[0][b], row[1][b]), int(p.stem[-1])) for b in cut]), strict=True):
                down[row[0][b], row[1][b]] = q["down"]
            np.savez_compressed(path, **{k: z[k] for k in z.files}, down=down)
            print(path.name, flush=True)


def parted(t, a):
    """The marks of each half of the blocks on all the ground, where no sample errs."""
    import slope_under as su

    s, g, n, on = t.s, t.g, t.n, t.s.known
    cut = np.where(s.scots, 0.5, 0.4)[:, None]
    half = t.z["half"]
    at, block = {tuple(v): half[j] for j, v in enumerate(s.g.at)}, {(v[0] // 50, v[1] // 50): half[j] for j, v in enumerate(s.g.at)}
    where = np.array([at.get(tuple(v), block.get((v[0] // 50, v[1] // 50), 0)) for v in g["at"]])
    P, Y, deg = (g["pr"] - g["sun"]).sum(1), g["tas"].mean(1), np.degrees(np.arctan(g["slope"]))
    ok = (g["sampled"] & (P > 900) & (P < 1700) & (Y > 7) & (Y < 9))[:, None] & g["there"]
    near, has = g["near"], (g["near"] >= 0).any(1)

    def found(deep):
        b = (deep[n] >= cut).mean(1) * s.free
        return b, [(100 * b[on & h].mean(), 200 * (b * s.deep)[on & h].sum() / (b[on & h].sum() + s.deep[on & h].sum())) for h in t.halves]

    arms = sorted([found(np.load(Path(a[5]) / f"reading-R0-{x}.npz")["deep"])[1] for x in (0.4, 0.7, 1.2)], key=lambda v: v[0][0])

    def read(z):
        out, (b, put) = [], found(z["deep"])
        w = (s.free * on)[:, None] * (z["deep"][n] >= cut)
        hit = (np.where(near[..., None] >= 0, z["start"][np.maximum(near, 0)], 0) > g["near_age"][:, None, None]).any((1, 2))
        for j in (1, 2):
            h = t.halves[j]
            few = [v for v in t.line if not arms[0][j][0] - 0.5 < v[j][0] < arms[-1][j][0] + 0.5]
            line = sorted([v[j] for v in (*arms, *few)])
            q = ok & (where == j - 1)[:, None] & (z["deep"] >= wr.peat.BOG_M)
            v = {k: 100 * b[f(h)].mean() for k, f in t.groups.items()} | {"slope": b[t.wet[1] & h].mean() / b[t.wet[0] & h].mean(), "thinning": np.exp(su.shape(z["deep"][q], deg[q]))[2]}
            v |= {"down": middle(z["down"][n].ravel(), (w * h[:, None]).ravel()), "place": put[j][1] - np.interp(put[j][0], *zip(*line, strict=True)), "dates": 100 * hit[has & (t.date_half == j - 1)].mean()}
            out.append(v)
        return out

    return read


def verdict(*a):
    import whole_joint as wj

    t, last = told(a), Path(a[10])
    read, halves, n, s = wr.whole(t, a[5], a[8]), parted(t, a), t.n, t.s
    made = np.sort(wj.simulated() + np.random.default_rng(913).normal(size=1_000_000) ** 2)
    cut, w = np.where(s.scots, 0.5, 0.4)[:, None], (s.free * s.known)[:, None] * np.ones(5)
    for p in sorted([*last.glob("full-*.npz"), *last.glob("old-*.npz")]):
        z = np.load(p)
        v = read(z) | {"down": middle(z["down"][n].ravel(), ((z["deep"][n] >= cut) * w).ravel())}
        told_ = []
        for text, other in OTHER.items():
            x = float(joint(v, None, MARKS | other))
            told_.append(f"{text} {x:.1f} (chance {wj.chance(x, made):.3f}; box fails {', '.join(k for k, q in over(v, None, MARKS | other).items() if q > 0) or 'none'})")
        print(f"  {p.stem}: " + ", ".join(f"{k} {v[k]:.2f}" for k in KEYS) + "; joint: " + "; ".join(told_))
        both = halves(z)
        print("    halves of all the ground: " + " | ".join(f"joint {float(joint(v, ratios(t, h))):.1f}: " + ", ".join(f"{k} {v[k]:.2f}" for k in KEYS) + "; most of it " + ", ".join(f"{k} {q:.1f}" for k, q in sorted(squares(v, ratios(t, h)).items(), key=lambda e: -e[1])[:3]) for h, v in enumerate(both, 1)))


def pits(*a):
    """Mean peat of the top metre on wet ground at the squares of the survey's first half of pits, whose reading, 30.3 cm (22.9 to 38.4), is spent. PITS is that folder in exp/leak-pans; it is only read."""
    import pits_scots as ps

    last, own = Path(a[10]), Path(a[11])
    p, h = np.load(own / "pits.npz"), eb.load(str(own / "prepared.npz"))
    i, k = np.nonzero(h["there"][p["row"]])
    for name in best(last):
        u, out = np.load(next(q for q in (last / f"{name}.npz", Path(a[8]) / f"{name}.npz") if q.exists()))["u"], []
        for seed in range(3):
            deep = np.full(h["there"][p["row"]].shape, np.nan)
            deep[i, k] = wr.one(("s", u, "", (p["row"][i], k), seed))["deep"]
            out.append([f(deep, p["free"]) for f in (ps.figure, ps.lessened)])
        low, high = np.array(out).T
        print(f"  {name}: {low.min():.1f} to {low.max():.1f} cm by area, {high.min():.1f} to {high.max():.1f} after the worst loss to drains and spades: " + ("meets" if (low >= 22.9).all() and (high <= 38.4).all() else "does not meet on every seed") + " 22.9 to 38.4")


TIMES = {"England": (1.03, 1.17, 1.57), "Wales": (1.00, 1.08, 1.26)}  # what was cut, drained and worn away: deep peat then over now (natural_marks.yaml)
PLACES, SPREAD = 10, 1.1  # places read, and the deviation of the log leak from one to the next (held.PERCH_SPREAD)


def worth(*a, many=1000):
    names, u, v, more, r = kept(a[10])
    v, x, val = v[0], ws.warm(u), wr.values(u)
    alive = joint(v) <= LINE
    few = alive.sum() < 20
    print(f"{alive.sum()} draws with joint chance 0.05 or more on the whole sample; " + ("fewer than 20, so all draws by nearness" if few else "each counts alike"))

    def weigh(m):
        if few:
            return np.exp(-(np.max(list(over(v, None, m).values()), 0) ** 2) / (2 * ws.NEARNESS**2))
        return (joint(v, None, m) <= LINE) * 1.0

    now = weigh(MARKS)
    asked = np.array([ws.scaled(k, more[k]) for k in ("Britain", "store", "start")])
    print(f"as good as {now.sum() ** 2 / (now**2).sum():.0f} draws. Left of each input, 5, 50, 95 %, and its width over what it was:")

    def part(q, w, at):
        o = np.argsort(q)
        return q[o][np.minimum(np.searchsorted(np.cumsum(w[o]) / w.sum(), at), len(o) - 1)]

    for j, k in enumerate(wr.NAMES):
        print(f"  {k}: " + (f"no limit in {100 * now[x[:, j] >= 0.5].sum() / now.sum():.0f} %" if k == "warm" else ", ".join(f"{b:.3g}" for b in part(val[k], now, (0.05, 0.5, 0.95))) + f" ({np.ptp(part(x[:, j], now, (0.05, 0.95))) / 0.9:.2f})"))
    print("  answers: " + "; ".join(f"{k} " + ", ".join(f"{b:.3g}" for b in part(more[k], now, (0.05, 0.5, 0.95))) for k in MORE))

    names_, cols, errs = [], [], []
    for k, near in ws.READ.items():
        ratio = k == "depth_wet" or (k not in MORE and k != "warm" and wr.INPUTS[k][2])
        z = ws.scaled(k, more[k]) if k in MORE else x[:, -1] if k == "warm" else np.log(val[k]) if ratio else val[k]
        names_.append(k), cols.append(z), errs.append((np.log(near) if ratio else near) / 1.645)
    names_.append(f"leak beside bogs, {PLACES} places"), cols.append(np.log(val["leak"])), errs.append(SPREAD / np.sqrt(PLACES))
    q, errs = np.array(cols), np.array(errs)
    good = np.isfinite(q).all(0) & np.isfinite(asked).all(0)

    at = norm.ppf((np.arange(9) + 0.5) / 9) / 1.645
    gone = {k: np.log(b) + np.where(at > 0, np.log(c / b), np.log(b / lo)) * at for k, (lo, b, c) in TIMES.items()}
    cuts = {"peat cut away, England": ("England",), "peat cut away, Wales": ("Wales",), "peat cut away, both": ("England", "Wales")}
    known = {}
    for text, of in cuts.items():
        ways = np.array(np.meshgrid(*[gone[k] for k in of])).reshape(len(of), -1).T
        known[text] = np.array([weigh(MARKS | {k: tuple(b * np.exp(e) for b in ASIS[k]) for k, e in zip(of, way, strict=True)}) for way in ways])

    def spread(w, d):
        b = w / np.maximum(w.sum(-1, keepdims=True), 1e-300)
        return ((b @ d.T**2) - (b @ d.T) ** 2).clip(0)

    def left(i):
        j0 = i[good[i]]
        i = j0[now[j0] > 0]
        b = now[i] / now[i].sum()
        n = 1 / (np.bincount(i, b) ** 2).sum()
        dq, da = q[:, i] - (q[:, i] @ b)[:, None], asked[:, i] - (asked[:, i] @ b)[:, None]
        vq, va = dq**2 @ b, da**2 @ b
        r2 = ((dq * b) @ da.T) ** 2 / (np.maximum(vq, 1e-12)[:, None] * va)
        r2 = np.clip(1 - (1 - r2) * (n - 1) / max(n - 2, 1), 0, 1) * (vq / (vq + errs**2))[:, None]
        rest = []
        for w in known.values():
            k = j0  # under other ends other draws survive
            p = w[:, k].sum(1)
            rest.append(np.sqrt(p @ spread(w[:, k], asked[:, k]) / max(p.sum(), 1e-300) / va))
        return np.r_[np.sqrt(1 - r2), rest]

    rng, size = np.random.default_rng(932), len(now)
    real, again = left(np.arange(size)), np.array([left(rng.integers(size, size=size)) for _ in range(many)])
    names_ += list(cuts)
    mean, means = np.exp(np.log(np.maximum(real, 1e-3)).mean(1)), np.exp(np.log(np.maximum(again, 1e-3)).mean(2))
    rank = np.argsort(np.argsort(means, 1), 1) + 1
    s = joint(v)
    print("worth of a reading: spread left over spread now, of deep bog in Britain, all its peat, its middle start; their mean (5 to 95 %) | rank (5 to 95 %) | least joint score, lowest, middle, top third of its range")
    for j in np.argsort(mean):
        g3 = []
        if j < len(q):
            third = np.digitize(q[j], np.nanquantile(q[j], (1 / 3, 2 / 3))) if names_[j] in MORE else np.minimum((x[:, wr.NAMES.index(names_[j].split()[0])] * 3).astype(int), 2)
            g3 = [f"{s[third == c].min():.1f}" if (third == c).any() else "-" for c in range(3)]
        print(f"  {names_[j]}: " + ", ".join(f"{b:.2f}" for b in real[j]) + f"; {mean[j]:.2f} ({np.quantile(means[:, j], 0.05):.2f} to {np.quantile(means[:, j], 0.95):.2f}) | {np.quantile(rank[:, j], 0.05):.0f} to {np.quantile(rank[:, j], 0.95):.0f} | {', '.join(g3)}")
    o = np.argsort(mean)
    print("one before the next in so many % of redraws: " + ", ".join(f"{names_[i]} < {names_[j]} {100 * (means[:, i] < means[:, j]).mean():.0f}" for i, j in zip(o[:9], o[1:10], strict=True)))


def attempt():
    """The joint score's middle and ends, and its chance under a true model with two unequal half widths."""
    mid = {k: m[1] for k, m in MARKS.items()} | {"place": 1.0, "dates": 70.0}
    assert joint(mid) == 0
    for k, (lo, _, hi) in MARKS.items():
        for e in (lo, hi):
            assert abs(squares(mid | {k: e})[k] - 1.645**2) < 1e-9
            assert over(mid | {k: e})[k] < 1e-9
    assert abs(over(mid | {"dates": 54.4})["dates"] - 1) < 1e-9
    z = np.random.default_rng(1).normal(size=(400_000, 8))
    v = {k: m[1] * np.exp(np.where(z[:, j] > 0, np.log(m[2] / m[1]), np.log(m[1] / m[0])) * z[:, j] / 1.645) for j, (k, m) in enumerate(MARKS.items())}
    v |= {"place": z[:, 6] * 1.9 / 1.645, "dates": 60 + z[:, 7] * 5.6 / 1.645}
    print(f"  a true model: joint score over {LINE} in {100 * (joint(v) > LINE).mean():.1f} %; passes the box in {100 * np.all([q == 0 for q in over(v).values()], 0).mean():.0f} %; with place and dates on their floors")


if __name__ == "__main__":
    {"sunk": sunk, "tell": tell, "pick": pick, "grow": grow, "judge": judge, "full": full, "verdict": verdict, "pits": pits, "worth": worth, "try": attempt}[sys.argv[1]](*sys.argv[2:])
