"""The last search: every draw with old mudstone as loam, under marks of one yardstick (whole_loam.yaml). Building squares only. Paths as whole_last.py, then SPREAD and LOAM, a folder for what is made here.

uv run --with scikit-learn python experiments/whole_loam.py WHAT PREPARED RIVALS OUT STORE COUNTRIES FOLDER TENTHS SAMPLE WHOLE POINTS LAST SPREAD LOAM
grow     the clay fifths of 810 draws and of 30 sets at six leaks, as loam
prove    three draws and a set grown whole, beside the patchwork
judge    the marks, filter half then test half; the draws for all the ground
full     those, on all the ground, three seeds
whole    the verdict
rain     deep peat by water to spare, mapped and grown, and what flattens it; no mark"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import error_bars as eb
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
        self.block = np.unique(s.g.at[:, 0] // 50 * 1000 + s.g.at[:, 1] // 50, return_inverse=True)[1]

    def by(self, share):
        q = self.cell >= 0
        return (100 * np.bincount(self.cell[q], share[q], 18) / np.maximum(self.many, 1)).reshape(3, 6)

    def sample(self, bog):
        c = self.cell[self.t.r]
        q = c >= 0
        return (100 * np.bincount(c[q], bog[q], 18) / np.maximum(self.many, 1)).reshape(3, 6)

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
    return out, rain.sample((m.deep[t.nat, 0] >= t.cut) * t.z["share"])


HOWS = [(x, 0.0, 0.0) for x in sl.ONE] + [tuple(x) for x in sl.draws()]


def one_set(job):
    c, a = job
    t, rain = T[:2]
    m, ys, rains = patched_set(a, t, c), [], []
    deep = m.deep[t.nat] >= t.cut[:, None]
    for how in HOWS:
        w = (sl.spread(*how, t.score)[0] if how[1] else np.repeat(sl.hats(np.log(how[0]))[None], len(t.score), 0))[t.kind]
        ys.append([[q[k] for k in wl.KEYS] for q in m(w)])
        rains.append(rain.sample((deep * w[t.nat]).sum(1) * t.z["share"]))
    return ys, rains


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
    y, curve = np.array([v[0] for v in got]), np.array([v[1] for v in got])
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
    ys, curves = np.array([v[0] for v in got]), np.array([v[1] for v in got])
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
    np.savez_compressed(Path(a[12]) / "judged.npz", names=names, u=u, y=y[:, 1], s=s, curve=curve, ys=ys, ss=ss, curves=curves, hows=np.array(HOWS), label=label, picks=np.array(picks[:3], "U8"), sets=np.array(sets[:3]).reshape(-1, 2))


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
    print("every draw, as above; then tilt England, Wales, Scotland; joint whole, filter, test")
    for j, n in enumerate(names):
        print(f"  {n}: {line(c[j], k)}; {', '.join(f'{v:.2f}' for v in tilt[j])}; {', '.join(f'{v:.1f}' for v in q['s'][j])}")
    print("every set, at its best single leak and at its best varying leak by the filter half")
    for i, n in enumerate(q["label"]):
        for w in (one, ~one):
            j = np.flatnonzero(w)[q["ss"][i, w, 1].argmin()]
            print(f"  {n} {q['hows'][j].round(2).tolist()}: {line(cs[i, j], k)}; {', '.join(f'{v:.2f}' for v in ts[i, j])}; {', '.join(f'{v:.1f}' for v in q['ss'][i, j])}")


if __name__ == "__main__":
    {"grow": grow, "prove": prove, "judge": judge, "full": full, "whole": whole, "rain": rain}[sys.argv[1]](*sys.argv[2:])
