"""The last search: every draw with old mudstone as loam, under marks of one yardstick (whole_loam.yaml). Building squares only. Paths as whole_last.py, then SPREAD and LOAM, a folder for what is made here.

uv run --with scikit-learn python experiments/whole_loam.py WHAT PREPARED RIVALS OUT STORE COUNTRIES FOLDER TENTHS SAMPLE WHOLE POINTS LAST SPREAD LOAM
grow     the clay fifths of 810 draws and of 30 sets at six leaks, as loam
prove    three draws and a set grown whole, beside the patchwork
judge    the marks, filter half then test half; the draws for all the ground
full     those, on all the ground, three seeds
whole    the verdict
lean     how far deep peat leans to wet ground (rain_lean.yaml, exp/leak-rivals 944f0b1), and whether a varying leak mends Scotland; no mark
after    what was read after the verdict
rain     deep peat by water to spare, mapped and grown, and what flattens it; no mark"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import spread_leak as sl
import two_leaks as tl
import whole_dates as wd
import whole_last as wl
import whole_range as wr
from scipy.stats import spearmanr

CORES, LINE = 6, wd.LINE
wl.MARKS.update(England=(1.4, 2.7, 6.0), Wales=(0.9, 2.4, 4.7))  # hill_peat.yaml, exp/leak-rivals 950016e
PROVED = ("a0000", "b0075", "d0031")
V = ("start", "deep", "down")
BANDS = (400, 700, 1000, 1500, 2000)  # mm a year to spare; the sixth is all below the first
NATIONS = ("England", "Wales", "Scotland")
T = None


def names_of(last):
    with np.load(Path(last) / "told.npz") as z:
        return z["names"].astype(str), z["u"]


def save(job):
    path, u, i, k, leak = job
    z = wr.one(("s", u, "", (i, k), 0) if leak is None else ("s", u, "", (i, k), 0, np.full(len(i), leak)))
    with open(path.with_suffix(".part"), "wb") as f:
        np.savez_compressed(f, **{v: z[v].astype("f4") for v in V})
    path.with_suffix(".part").rename(path)


def clay(g, at):
    return np.flatnonzero(tl.mudstone(g)[at[:, 0]])


def grow(*a):
    g, to, begun = np.load(a[0]), Path(a[12]), time.time()
    to.mkdir(exist_ok=True)
    one, many = np.load(a[7])["at"], np.load(Path(a[11]) / "sample.npz")["at"]
    i, k = one[clay(g, one)].T
    jobs = [(to / f"{n}.npz", u, i, k, None) for n, u in zip(*names_of(a[10]), strict=True)]
    i, k = many[clay(g, many)].T
    jobs += [(to / f"s{c:02d}-{j}.npz", u, i, k, x) for c, u in enumerate(np.load(Path(a[11]) / "sets.npz")["u"]) for j, x in enumerate(sl.NODES)]
    jobs += [(to / f"proof-{n}.npz", u, *one.T, None) for n, u in zip(*names_of(a[10]), strict=True) if n in PROVED]
    jobs += [(to / "proof-s03-3.npz", np.load(Path(a[11]) / "sets.npz")["u"][3], *many.T, sl.NODES[3])]
    jobs = [j for j in jobs if not j[0].exists()]
    print(f"{len(clay(g, one))} of {len(one)} fifths a draw, {len(clay(g, many))} of {len(many)} a set; {len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(CORES, initializer=tl.loam, initargs=(a[0],)) as pool:
        for n, f in enumerate(as_completed([pool.submit(save, j) for j in jobs]), 1):
            f.result()
            if n % 100 == 0 or n == len(jobs):
                print(f"{n} in {time.time() - begun:.0f} s", flush=True)


def patched(a, name, rows, loam=True):
    """One draw on the sample, (fifths, 1), with its clay fifths put in from LOAM."""
    z = dict(tl.found(a[8], a[10], name))
    if "down" not in z:
        z["down"] = np.load(Path(a[10]) / f"down-{name}.npz")["down"]
    z = {v: np.nan_to_num(np.array(z[v], "f4"))[:, None] for v in V}
    if loam:
        new = np.load(Path(a[12]) / f"{name}.npz")
        for v in V:
            z[v][rows, 0] = new[v]
    return z


def patched_set(a, t, c):
    m, rows = sl.Mix(t, a[11], c), clay(t.g, t.z["at"])
    for j in range(len(sl.NODES)):
        new = np.load(Path(a[12]) / f"s{c:02d}-{j}.npz")
        for v in V:
            getattr(m, v)[rows, j] = new[v]
    return m


def prove(*a):
    g, one, many = np.load(a[0]), np.load(a[7])["at"], np.load(Path(a[11]) / "sample.npz")["at"]
    pairs = {n: patched(a, n, clay(g, one)) for n in PROVED}
    z = {v: np.array(np.load(Path(a[11]) / "s03-3.npz")[v], "f4")[:, None] for v in V}
    for v in V:
        z[v][clay(g, many), 0] = np.load(Path(a[12]) / "s03-3.npz")[v]
    pairs["s03-3"] = z
    for n, z in pairs.items():
        w = np.load(Path(a[12]) / f"proof-{n}.npz")
        bog = z["deep"][:, 0] >= 0.4
        print(f"{n}, {len(bog)} fifths, patchwork less whole: depth within 1 mm on {100 * np.mean(np.abs(z['deep'][:, 0] - w['deep']) < 1e-3):.2f} %, most {np.abs(z['deep'][:, 0] - w['deep']).max():.4f} m; start, most {np.abs(z['start'][:, 0] - w['start']).max():.1f} years; water down under deep bog, most {np.abs(z['down'][bog, 0] - w['down'][bog]).max() if bog.any() else 0:.4f} mm a day")


class Rain:
    """Deep peat, %, by nation and water to spare: on the map, and of the sample's fifths."""

    def __init__(self, t):
        s, self.t = t.s, t
        nation = np.select([s.england, s.wales], [0, 1], 2)
        spare = (t.g["pr"] - t.g["sun"])[t.n].sum(1)
        self.cell = np.where(s.known, nation * 6 + np.digitize(spare, BANDS), -1)
        self.many = np.bincount(self.cell[s.known], minlength=18)
        self.map = self.by(s.deep)
        self.nation, self.log, self.wet = nation, np.log(np.maximum(spare, 1)), s.known & (spare >= BANDS[0]) & (t.z["steep"] >= 0)
        self.all = np.array([self.log[self.wet & (nation == c)].mean() for c in range(3)])
        self.block = np.unique(s.g.at[:, 0] // 50 * 1000 + s.g.at[:, 1] // 50, return_inverse=True)[1]

    def by(self, share):
        q = self.cell >= 0
        return (100 * np.bincount(self.cell[q], share[q], 18) / np.maximum(self.many, 1)).reshape(3, 6)

    def sample(self, bog):
        c = self.cell[self.t.r]
        q = c >= 0
        return (100 * np.bincount(c[q], bog[q], 18) / np.maximum(self.many, 1)).reshape(3, 6)

    def lean(self, v, rows=None):
        """How much more water to spare the ground under deep peat has than all over 400 mm, %: `lean` of rain_lean.py (exp/leak-rivals 944f0b1). `v`: deep peat of each square, or of the sample's fifths where `rows` is given."""
        r = np.arange(len(self.log)) if rows is None else rows
        q = [self.wet[r] & (self.nation[r] == c) for c in range(3)]
        return np.array([100 * np.expm1((self.log[r[k]] * v[k]).sum() / v[k].sum() - m) if v[k].sum() > 0 else np.nan for k, m in zip(q, self.all, strict=True)])

    def tilt(self, y, many=None):
        """Log of the share at 1,500 mm and up over the share at 400 to 1,000, half a point added to both."""
        n = (self.many if many is None else many).reshape(3, 6)
        part = lambda b: (y[..., b] * n[:, b]).sum(-1) / np.maximum(n[:, b].sum(-1), 1)  # noqa: E731
        return np.log(part([4, 5]) + 0.5) - np.log(part([1, 2]) + 0.5)

    def sum(self, y):
        n = self.many.reshape(3, 6)
        return (y * n).sum(-1) / n.sum(-1)

    def ends(self, draws=2000):
        """5 and 95 % of the map's tilt, its 50 km blocks drawn again."""
        rng, q, got = np.random.default_rng(950), self.cell >= 0, []
        n = self.block.max() + 1
        every, deep = (np.bincount(self.block[q] * 18 + self.cell[q], w, n * 18).reshape(n, 18) for w in (None, self.t.s.deep[q]))
        for _ in range(draws):
            b = rng.integers(n, size=n)
            m = every[b].sum(0)
            got.append(self.tilt((100 * deep[b].sum(0) / np.maximum(m, 1)).reshape(3, 6), m))
        return np.quantile(got, (0.05, 0.95), 0)


def one_draw(job):
    name, a = job
    t, rain, rows = T
    out = []
    for loam in (False, True):
        m = tl.Mixed(t, patched(a, name, rows, loam))
        w = np.ones((len(t.z["at"]), 1))
        out.append([[q[k] for k in wl.KEYS] for q in m(w)])
    bog = (m.deep[t.nat, 0] >= t.cut) * t.z["share"]
    return out, rain.sample(bog), rain.lean(bog, t.r)


HOWS = [(x, 0.0, 0.0) for x in sl.ONE] + [tuple(x) for x in sl.draws()]


def one_set(job):
    c, a = job
    t, rain = T[:2]
    m, ys, rains, leans = patched_set(a, t, c), [], [], []
    deep = m.deep[t.nat] >= t.cut[:, None]
    for how in HOWS:
        w = (sl.spread(*how, t.score)[0] if how[1] else np.repeat(sl.hats(np.log(how[0]))[None], len(t.score), 0))[t.kind]
        ys.append([[q[k] for k in wl.KEYS] for q in m(w)])
        bog = (deep * w[t.nat]).sum(1) * t.z["share"]
        rains.append(rain.sample(bog))
        leans.append(rain.lean(bog, t.r))
    return ys, rains, leans


def scores(y, r):
    """(..., 3): whole, filter, test."""
    return np.stack([tl.asked(y, r, h)[0] for h in range(3)], -1)


def by_mark(y, r, h=0):
    return ", ".join(f"{k} {y[h][j]:.2f} ({tl.asked(np.asarray(y), r, h)[1][k]:.1f})" for j, k in enumerate(wl.KEYS))


def judge(*a):
    global T
    names, u = names_of(a[10])
    t = wl.told(a)
    t.z["stands"] = np.ones(len(t.z["dated"]))
    r = [wl.ratios(t, h) for h in range(3)]
    T = t, Rain(t), clay(t.g, t.z["at"])
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        got = list(pool.map(one_draw, [(n, a) for n in names], chunksize=10))
    y, curve, lean = (np.array([v[j] for v in got]) for j in range(3))
    was = np.load(Path(a[10]) / "told.npz")["y"]
    print(f"this reader on the clay as saved, beside told.npz: most apart {np.nanmax(np.abs(y[:, 0] - was)):.3f} of any mark")
    s, wave = scores(y[:, 1], r), np.array([n[0] for n in names])
    for lab, q in {"first wave": wave == "a", "second": wave == "b", "fresh": wave == "d", "third, chosen on all ground": wave == "c"}.items():
        keep = q & (s[:, 1] <= LINE)
        print(f"{lab}, {q.sum()}: filter half keeps {keep.sum()}, of them the test half passes {(s[keep, 2] <= LINE).sum()}; test half alone {(s[q, 2] <= LINE).sum()}; whole {(s[q, 0] <= LINE).sum()}; least whole {s[q, 0].min():.1f}, filter {s[q, 1].min():.1f}, test {s[q, 2].min():.1f}")
    alone = np.array([[tl.asked(y[:, 1], r, h)[1][k] <= (1e-9 if k == "place" else 1.645**2 + 1e-9) for k in wl.KEYS] for h in (1, 2)]).all(0)
    print("draws of 810 that meet each mark alone on both halves: " + ", ".join(f"{k} {v.sum()}" for k, v in zip(wl.KEYS, alone, strict=True)))
    print("nearest ten by the filter half; value (squared misfit) on the whole sample:")
    for j in np.argsort(s[:, 1])[:10]:
        print(f"  {names[j]}: whole, filter, test {', '.join(f'{v:.1f}' for v in s[j])}; {by_mark(y[j, 1], r)}")
    ts, _ = sl.told((*a[:10], a[11]))
    T = ts, Rain(ts)
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        got = list(pool.map(one_set, [(c, a) for c in range(sl.SETS)]))
    ys, curves, leans = (np.array([v[j] for v in got]) for j in range(3))
    rs, one = [wl.ratios(ts, h) for h in range(3)], np.array([h[1] == 0 for h in HOWS])
    ss, label = scores(ys, rs), np.load(Path(a[11]) / "sets.npz")["names"]
    for lab, q in (("one leak", one), ("a leak that varies by place", ~one)):
        keep = ss[:, q, 1] <= LINE
        print(f"30 sets, {lab}, {q.sum()} each: filter half keeps {keep.sum()} in {keep.any(1).sum()} sets, of them the test half passes {(ss[:, q, 2][keep] <= LINE).sum()}; whole {(ss[:, q, 0] <= LINE).sum()}; least whole {ss[:, q, 0].min():.1f}, filter {ss[:, q, 1].min():.1f}, test {ss[:, q, 2].min():.1f}")
    gain = ss[:, one, 0].min(1) - ss[:, ~one, 0].min(1)
    print(f"gain of a varying leak on one leak, set by set, whole: 5, 50, 95 % {np.quantile(gain, (0.05, 0.5, 0.95)).round(1).tolist()}; over 6.0, the price of two numbers, in {(gain > 6).sum()} of 30")
    for c in np.argsort(ss[:, ~one, 1].min(1))[:5]:
        j = np.flatnonzero(~one)[ss[c, ~one, 1].argmin()]
        print(f"  {label[c]}, middle {HOWS[j][0]:.2f}, width {HOWS[j][1]:.2f}, mapped {HOWS[j][2]:.2f}: whole, filter, test {', '.join(f'{v:.1f}' for v in ss[c, j])}; {by_mark(ys[c, j], rs)}")
    picks = [f"{names[j]}" for j in np.argsort(s[:, 1]) if (s[j, 1:] <= LINE).all()]
    sets = []
    for c, j in sorted(np.argwhere((ss[..., 1] <= LINE) & (ss[..., 2] <= LINE)), key=lambda v: ss[v[0], v[1], 1]):
        if c not in [v[0] for v in sets]:
            sets.append((int(c), int(j)))
    print(f"pass both halves: {', '.join(picks) or 'no draw'}; sets {', '.join(f'{label[c]} at {np.round(HOWS[j], 2).tolist()}' for c, j in sets) or 'none'}. All the ground: the first three of each")
    np.savez_compressed(Path(a[12]) / "judged.npz", names=names, u=u, y=y[:, 1], s=s, curve=curve, lean=lean, leans=leans, ys=ys, ss=ss, curves=curves, hows=np.array(HOWS), label=label, picks=np.array(picks[:3], "U8"), sets=np.array(sets[:3]).reshape(-1, 2))


def full(*a):
    q, g, to = np.load(Path(a[12]) / "judged.npz"), np.load(a[0]), Path(a[12])
    at = np.nonzero(g["there"] & ((g["pr"] - g["sun"]).sum(1) > 100)[:, None])
    bits, k = np.array_split(np.arange(len(at[0])), 90), sl.kinds(g)[g["kind"][at[0]]]
    jobs = [(str(n), q["u"][list(q["names"]).index(n)], None) for n in q["picks"]] + [(f"{q['label'][c]}v", np.load(Path(a[11]) / "sets.npz")["u"][c], tuple(q["hows"][j])) for c, j in q["sets"]]
    with ProcessPoolExecutor(CORES, initializer=tl.loam, initargs=(a[0],)) as pool:
        for name, u, how in jobs:
            for seed in range(3):
                path = to / f"full-{name}-{seed}.npz"
                if path.exists():
                    continue
                x = None if how is None else np.full(len(k), how[0]) if not how[1] else sl.deal(k, how, u, [923, seed])
                got = {v: np.zeros(g["there"].shape, "f4") for v in V}
                rest = [("s", u, "", (at[0][b], at[1][b]), seed, *([] if x is None else [x[b]])) for b in bits]
                for b, z in zip(bits, pool.map(wr.one, rest), strict=True):
                    for v in V:
                        got[v][at[0][b], at[1][b]] = z[v]
                np.savez_compressed(path, **got)
                print(path.name, flush=True)


def whole(*a):
    t = wl.told(a)
    read, halves, r, rain = wr.whole(t, a[5], a[8]), wl.parted(t, a), [wl.ratios(t, h) for h in range(3)], Rain(t)
    s, n, cut = t.s, t.n, np.where(t.s.scots, 0.5, 0.4)[:, None]
    for p in sorted(Path(a[12]).glob("full-*.npz")) or [None]:
        if p is None:
            print("no draw came through to all the ground")
            break
        z = dict(np.load(p))
        v = read(z) | {"down": wl.middle(z["down"][n].ravel(), ((z["deep"][n] >= cut) * (s.free * s.known)[:, None]).ravel())}
        y = np.array([[q[k] for k in wl.KEYS] for q in (v, *halves(z))])
        j = scores(y, r)
        print(f"{p.stem}: whole, filter, test {', '.join(f'{v:.1f}' for v in j)}: {'passes' if (j <= LINE).all() else 'fails'}; {by_mark(y, r)}")
        print("    by water to spare: " + line(rain.by((z["deep"][n] >= cut).mean(1) * s.free), rain))


def line(y, rain):
    return "; ".join(f"{n} {v:.1f} % (" + ", ".join(f"{x:.0f}" for x in row) + ")" for n, v, row in zip(NATIONS, rain.sum(y), y, strict=True))


def rain(*a):
    t, q = wl.told(a), np.load(Path(a[12]) / "judged.npz")
    k = Rain(t)
    lo, hi = k.ends()
    print("deep peat, % of squares, by nation: sum (under 400 mm to spare, 400 to 700, to 1,000, to 1,500, to 2,000, over)")
    print("squares: " + "; ".join(f"{n} {', '.join(str(v) for v in row)}" for n, row in zip(NATIONS, k.many.reshape(3, 6), strict=True)))
    print("mapped: " + line(k.map, k))
    print("tilt, log of the share at 1,500 mm and up over that at 400 to 1,000; mapped (5 to 95 %): " + ", ".join(f"{n} {m:.2f} ({x:.2f} to {y:.2f})" for n, m, x, y in zip(NATIONS, k.tilt(k.map), lo, hi, strict=True)))
    cut = np.where(t.s.scots, 0.5, 0.4)[:, None]
    for name in ("d0031", "d0083"):
        y = k.by((np.load(Path(a[1]) / f"out/leak-rivals/clay/full-{name}.loam-0.npz")["deep"][t.n] >= cut).mean(1) * t.s.free)
        print(f"{name} with loam, all the ground: {line(y, k)}; tilt {k.tilt(y).round(2).tolist()}; the sample: tilt {k.tilt(q['curve'][list(q['names']).index(name)]).round(2).tolist()}")
    names, c, total, tilt = q["names"], q["curve"], k.sum(q["curve"]), k.tilt(q["curve"])

    def shaped(c, total, tilt):
        flat = (tilt >= lo) & (tilt <= hi)
        near = (np.abs(np.log((c[..., 2, 1:] + 0.5) / (k.map[2, 1:] + 0.5))) <= np.log(1.5)).all(-1)
        amount = (total[..., 2] >= 20) & (total[..., 2] <= 35)
        return flat, near, amount

    flat, near, amount = shaped(c, total, tilt)
    say = lambda f, n, m: f"tilt as mapped in England {f[..., 0].sum()}, Wales {f[..., 1].sum()}, Scotland {f[..., 2].sum()}, all three {f.all(-1).sum()}; Scotland's tilt and its sum in 20 to 35 % {(f[..., 2] & m).sum()}; all three tilts and that sum {(f.all(-1) & m).sum()}; every Scottish band within 1.5 times of the map {n.sum()}"  # noqa: E731
    print(f"{len(names)} draws: {say(flat, near, amount)}")
    o = np.argsort(np.abs(np.log((c[:, 2, 1:] + 0.5) / (k.map[2, 1:] + 0.5))).max(1))[:8]
    for j in o:
        print(f"  nearest Scottish curve, {names[j]}: {line(c[j], k)}; joint whole {q['s'][j, 0]:.1f}")
    cs, ts, one = q["curves"], k.tilt(q["curves"]), q["hows"][:, 1] == 0
    fs, ns, ms = shaped(cs, k.sum(cs), ts)
    for lab, w in (("one leak", one), ("a varying leak", ~one)):
        print(f"30 sets, {lab}, {w.sum()} each: {say(fs[:, w], ns[:, w], ms[:, w])}; sets with every Scottish band within 1.5 times {ns[:, w].any(1).sum()}")
    d = np.abs(np.log((cs[:, :, 2, 1:] + 0.5) / (k.map[2, 1:] + 0.5))).max(-1)
    for i, j in [np.unravel_index(x, d.shape) for x in np.argsort(d.ravel())[:3]]:
        print(f"  nearest of them, {q['label'][i]} at {q['hows'][j].round(2).tolist()}: {line(cs[i, j], k)}; joint whole {q['ss'][i, j, 0]:.1f}")
    print("a varying leak beside one leak of the same set and the same sum of Scottish bog (10 to 45 %): tilt less tilt, Scotland")
    rows = []
    for i in range(len(cs)):
        x, y = k.sum(cs[i, one])[:, 2], ts[i, one, 2]
        e = np.argsort(x)
        v = k.sum(cs[i, ~one])[:, 2]
        ok = (v > max(10, x.min())) & (v < min(45, x.max()))
        rows += [(i, *h, b - np.interp(z, x[e], y[e])) for h, z, b in zip(q["hows"][~one][ok], v[ok], ts[i, ~one, 2][ok], strict=True)]
    w = np.array(rows)
    print(f"  {len(w)} spreads in {len(set(w[:, 0]))} sets: 5, 50, 95 % {np.quantile(w[:, 4], (0.05, 0.5, 0.95)).round(2).tolist()}; by width, " + ", ".join(f"{x} to {y}: {np.median(w[(w[:, 2] >= x) & (w[:, 2] < y), 4]):+.2f}" for x, y in ((0.7, 1.1), (1.1, 1.6), (1.6, 2.31))) + "; by part with the map, " + ", ".join(f"{x} to {y}: {np.median(w[(w[:, 3] >= x) & (w[:, 3] < y), 4]):+.2f}" for x, y in ((0, 0.3), (0.3, 0.6), (0.6, 0.86))))
    first = np.char.startswith(names, "a") & (total[:, 2] > 5) & (total[:, 2] < 60)
    x, keys = q["u"][first], list(wr.INPUTS)
    print(f"what flattens it, {first.sum()} first-wave draws with 5 to 60 % in Scotland: change of Scotland's tilt as each input goes from its least to its most, in a plane with the sum of bog and its square held; then left free; spread of chance in the plane")
    z = np.log(total[first, 2])
    for hold in (True, False):
        m = np.c_[np.ones(len(x)), x, *([z, z**2] if hold else [])]
        b, *_ = np.linalg.lstsq(m, tilt[first, 2], rcond=None)
        rest = tilt[first, 2] - m @ b
        se = np.sqrt(np.diag(np.linalg.inv(m.T @ m)) * (rest @ rest) / (len(x) - m.shape[1]))
        e = np.argsort(-np.abs(b[1 : 1 + len(keys)] / se[1 : 1 + len(keys)]))
        print(f"  {'sum held' if hold else 'sum free'}, explains {100 * (1 - rest.var() / tilt[first, 2].var()):.0f} %: " + ", ".join(f"{keys[j]} {b[1 + j]:+.2f} ({se[1 + j]:.2f})" for j in e[:10]))
    print(f"  rank tie of Scotland's tilt with its sum of bog {spearmanr(tilt[first, 2], total[first, 2])[0]:+.2f}; with the joint score, all draws {spearmanr(tilt[:, 2], q['s'][:, 0])[0]:+.2f}")
    print("every draw, as above; then tilt and lean, each England, Wales, Scotland; joint whole, filter, test")
    for j, n in enumerate(names):
        print(f"  {n}: {line(c[j], k)}; {', '.join(f'{v:.2f}' for v in tilt[j])}; lean {', '.join(f'{v:.0f}' for v in q['lean'][j])}; {', '.join(f'{v:.1f}' for v in q['s'][j])}")
    print("every set, at its best single leak and at its best varying leak by the filter half")
    for i, n in enumerate(q["label"]):
        for w in (one, ~one):
            j = np.flatnonzero(w)[q["ss"][i, w, 1].argmin()]
            print(f"  {n} {q['hows'][j].round(2).tolist()}: {line(cs[i, j], k)}; {', '.join(f'{v:.2f}' for v in ts[i, j])}; lean {', '.join(f'{v:.0f}' for v in q['leans'][i, j])}; {', '.join(f'{v:.1f}' for v in q['ss'][i, j])}")


LEAN = {"England": (34, 104), "Wales": (7, 50), "Scotland": (0, 14)}  # %, 5 to 95, rain_lean.yaml


def lean(*a):
    """Lean of every draw and every varying leak, and whether any brings Scotland's to its mark. No mark of ours."""
    t, q, last = wl.told(a), np.load(Path(a[12]) / "judged.npz"), Path(a[10])
    k, cut = Rain(t), np.where(t.s.scots, 0.5, 0.4)[:, None]
    print("mapped, by each nation's own map: " + ", ".join(f"{n} {v:.0f}" for n, v in zip(NATIONS, k.lean(t.s.deep), strict=True)) + "; the mark: " + ", ".join(f"{n} {lo} to {hi}" for n, (lo, hi) in LEAN.items()))
    i, f = t.z["at"][t.nat].T
    off, off_v = [], []
    ts, _ = sl.told((*a[:10], a[11]))
    both = np.load(Path(a[11]) / "sample.npz")["at"][ts.nat].T
    paths = [*sorted(last.glob("full-*.npz")), *sorted((Path(a[1]) / "out/leak-rivals/clay").glob("full-*.loam-*.npz")), *sorted(Path(a[11]).glob("full-*.npz")), *sorted((Path(a[5])).glob("reading-R2-*.npz"))]
    for p in paths:
        deep = np.load(p)["deep"]
        if deep.ndim != 2 or deep.shape[1] != 5:
            continue
        true = k.lean((deep[t.n] >= cut).mean(1) * t.s.free)
        got = k.lean((deep[i, f] >= t.cut) * t.z["share"], t.r)
        off.append([true, got]), off_v.append(k.lean((deep[tuple(both)] >= ts.cut) * ts.z["share"], ts.r) - true)
        print(f"  {p.stem}: all the ground {', '.join(f'{v:.0f}' for v in true)}; read from the sample {', '.join(f'{v:.0f}' for v in got)}")
    off = np.array(off)
    d = off[:, 1] - off[:, 0]
    print(f"sample less all the ground, {len(off)} Britains: mean {np.nanmean(d, 0).round(1).tolist()}, root mean square {np.sqrt(np.nanmean(d**2, 0)).round(1).tolist()} (England, Wales, Scotland)")
    total, totals = Rain(t).sum(q["curve"])[:, 2], k.sum(q["curves"])[..., 2]
    one = q["hows"][:, 1] == 0
    low, hows = LEAN["Scotland"][1], q["hows"]
    groups = {"810 draws, one leak": (q["lean"], total, q["s"]), "30 sets, one leak": (q["leans"][:, one], totals[:, one], q["ss"][:, one]), "30 sets, a varying leak": (q["leans"][:, ~one], totals[:, ~one], q["ss"][:, ~one])}
    for lab, (v, m, s) in groups.items():
        x, fair = v[..., 2], (m >= 20) & (m <= 35)
        ok = x <= low
        print(f"{lab}, {x.size}: Scotland's lean {low} or less in {ok.sum()}; with its bog 20 to 35 % {(ok & fair).sum()} of {fair.sum()}; of those its least joint score {s[..., 0][ok & fair].min() if (ok & fair).any() else np.nan:.1f}, least of the worse half {s[..., 1:].max(-1)[ok & fair].min() if (ok & fair).any() else np.nan:.1f}; lean with that bog, least, middle, most {np.round([np.nanmin(x[fair]), np.nanmedian(x[fair]), np.nanmax(x[fair])], 0).tolist() if fair.any() else 'none'}")
        for n, j in (("England", 0), ("Wales", 1)):
            lo, hi = LEAN[n]
            print(f"    {n}'s lean in its mark, with Scotland's bog 20 to 35 %: {((v[..., j] >= lo) & (v[..., j] <= hi) & fair).sum()}; all three {((v[..., 0] >= 34) & (v[..., 0] <= 104) & (v[..., 1] >= 7) & (v[..., 1] <= 50) & ok & fair).sum()}")
    j = np.argsort(np.where((total >= 20) & (total <= 35), q["lean"][:, 2], np.inf))[:5]
    print("least lean among the 810 with that bog: " + "; ".join(f"{q['names'][i]} {q['lean'][i, 2]:.0f}, joint {q['s'][i, 0]:.1f}" for i in j))
    v, m, s, h = q["leans"][:, ~one], totals[:, ~one], q["ss"][:, ~one], hows[~one]
    fair = (m >= 20) & (m <= 35)
    print("varying leaks with that bog, by the spread (one deviation, times): share with a lean of 14 or less, middle lean, and least joint score, all and of those")
    for lo, hi in ((0.7, 1.0), (1.0, 1.3), (1.3, 1.5), (1.5, 2.0), (2.0, 2.31)):
        for a_, b_ in ((0, 0.3), (0.3, 0.6), (0.6, 0.86)):
            g = fair & ((h[:, 1] >= lo) & (h[:, 1] < hi) & (h[:, 2] >= a_) & (h[:, 2] < b_))[None]
            if g.any():
                x = v[..., 2][g]
                least = s[..., 0][g & (v[..., 2] <= low)]
                print(f"  {np.exp(lo):.1f} to {np.exp(hi):.1f} times, {a_} to {b_} of it with the map: {g.sum()} in {g.any(1).sum()} sets; {100 * (x <= low).mean():.0f} %, {np.median(x):.0f}; {s[..., 0][g].min():.1f}, {least.min() if len(least) else np.nan:.1f}")
    print("set by set, with that bog: least lean of one leak, and of a varying leak with its middle, times, and part with the map; joint score there and at the set's best")
    for c, n in enumerate(q["label"]):
        x1 = np.where((totals[c, one] >= 20) & (totals[c, one] <= 35), q["leans"][c, one, 2], np.nan)
        x2 = np.where(fair[c], v[c, :, 2], np.nan)
        if np.isfinite(x2).any():
            b = np.nanargmin(x2)
            print(f"  {n}: {np.nanmin(x1) if np.isfinite(x1).any() else np.nan:.0f}; {x2[b]:.0f} at {h[b, 0]:.2f}, {np.exp(h[b, 1]):.1f}, {h[b, 2]:.2f}; joint {s[c, b, 0]:.1f}, best {s[c, :, 0].min():.1f}")


def after(*a):
    """Read after the verdict, from what was judged: the reader's own error, Wales against Scotland, the draw with Scotland's mapped curve, and the lean of a varying leak at a like sum."""
    global T
    t, q = wl.told(a), np.load(Path(a[12]) / "judged.npz")
    t.z["stands"] = np.ones(len(t.z["dated"]))
    T, k = (t, Rain(t), clay(t.g, t.z["at"])), Rain(t)
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        y = np.array([v[0][0] for v in pool.map(one_draw, [(n, a) for n in q["names"]], chunksize=10)])
    was = np.load(Path(a[10]) / "told.npz")["y"]
    d = np.abs(y - was)
    print("this reader less told.npz on the saved clay, most of 810 draws: " + ", ".join(f"{m} {np.nanmax(d[..., j]):.3f} ({(np.nanmax(d[..., j], 1) > 0.05).sum()} draws over 0.05)" for j, m in enumerate(wl.KEYS)))
    r = [wl.ratios(t, h) for h in range(3)]
    print(f"  largest change that it makes to a joint score under 40 on the saved clay: {max(np.abs(scores(y, r) - scores(was, r))[scores(was, r) < 40]):.2f}")
    one = q["hows"][:, 1] == 0
    for lab, v, c in (("810 draws", q["y"], q["curve"]), ("30 sets, one leak", q["ys"][:, one], q["curves"][:, one]), ("30 sets, a varying leak", q["ys"][:, ~one], q["curves"][:, ~one])):
        v, c = v.reshape(-1, 3, 8)[:, 0], c.reshape(-1, 3, 6)
        w, s = v[:, 1], v[:, 2]
        ok = (s >= 20) & (s <= 35)
        print(f"{lab}: Wales at least, with Scotland 20 to 35 %: {w[ok].min():.1f} %; Scotland at most, with Wales 4.7 or less: {s[w <= 4.7].max() if (w <= 4.7).any() else np.nan:.1f} %; Wales at 1,000 to 1,500 mm, with that Scotland: least {c[ok][:, 1, 3].min():.0f} %, map 6; Wales over Scotland, least {(w / s)[ok].min():.2f}, mapped {k.sum(k.map)[1] / k.sum(k.map)[2]:.2f}")
    j = list(q["names"]).index("c0003")
    print("c0003: whole, filter, test " + ", ".join(f"{v:.1f}" for v in q["s"][j]) + "; " + by_mark(q["y"][j], r) + f"; lean {q['lean'][j].round(0).tolist()}; " + ", ".join(f"{n} {v:.3g}" for n, v in wr.values(q["u"][j]).items()))
    near = np.abs(np.log((q["curve"][:, 2, 1:] + 0.5) / (k.map[2, 1:] + 0.5))).max(1) <= np.log(1.5)
    print(f"the {near.sum()} draws with Scotland's mapped curve: joint whole {np.sort(q['s'][near, 0]).round(0).tolist()[:6]} and up; past the end, of them: " + ", ".join(f"{m} {(tl.asked(q['y'][near], r, 0)[1][m] > (0 if m == 'place' else 1.645**2)).sum()}" for m in wl.KEYS))
    total, rows = k.sum(q["curves"])[..., 2], []
    for i in range(len(total)):
        x, z = total[i, one], q["leans"][i, one, 2]
        e, v = np.argsort(x), total[i, ~one]
        ok = (v >= max(20, x.min())) & (v <= min(35, x.max()))
        rows += [(w, b - np.interp(m, x[e], z[e]), z0) for w, b, m, z0 in zip(np.exp(q["hows"][~one][ok, 1]), q["leans"][i, ~one, 2][ok], v[ok], np.interp(v[ok], x[e], z[e]), strict=True)]
    w = np.array(rows)
    print("Scotland's lean under a varying leak less that under one leak, same set, same bog (20 to 35 %): " + "; ".join(f"{lo} to {hi} times {np.median(w[g, 1]):+.0f} ({np.quantile(w[g, 1], 0.05):+.0f} to {np.quantile(w[g, 1], 0.95):+.0f})" for lo, hi in ((2, 4.5), (4.5, 7.4), (7.4, 10.1)) for g in [(w[:, 0] >= lo) & (w[:, 0] < hi)]) + f"; where one leak has over 14: {np.median(w[w[:, 2] > 14, 1]):+.0f}, and it falls to 14 or less in {100 * ((w[:, 2] + w[:, 1]) <= 14)[w[:, 2] > 14].mean():.0f} %")


if __name__ == "__main__":
    {"grow": grow, "prove": prove, "judge": judge, "full": full, "whole": whole, "rain": rain, "lean": lean, "after": after}[sys.argv[1]](*sys.argv[2:])
