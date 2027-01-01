"""How different must the leaks of two groups of rock be? (two_leaks.yaml). Building squares only. Paths as whole_last.py, then TWO, a folder for what is made here.

uv run --with scikit-learn python experiments/two_leaks.py WHAT PREPARED RIVALS OUT STORE COUNTRIES FOLDER TENTHS SAMPLE WHOLE POINTS LAST TWO
prove    the loam against leak/3's saved runs, put-together ground against ground grown at once, and the reader against told.npz
grow     23 draws on the sample: mudstone as loam, rock at five leaks, all other ground as drawn
judge    the region, mark by mark, and two leaks dealt to rock names by lot
full     the draws that come through, on all the ground
whole    their region there
rivers   what each leak lets down in winter on wet hills
marks    each mark at the best pair of each split; Scotland and Wales alone
wells    hills a rock, and the gap they can see (takes no path)"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import error_bars as eb
import numpy as np
import spread_leak as sl
import whole_dates as wd
import whole_last as wl
import whole_range as wr
from scipy.stats import nct
from scipy.stats import t as student

from wold.sources.ground import ROCK_UNITS

CORES, LINE = 7, wd.LINE
GRIT = ("millstone_grit", "coal_bearing")
OLD = ("older_hard_rock", "old_red_wales", "old_red_scotland", "torridonian", "moine", "dalradian", "felsic_igneous", "mafic_igneous", "volcaniclastic", "gneiss_migmatite", "metamorphic_psammite_quartzite", "metamorphic_pelite_schist")
MIXED = ("sandstone", "mudstone_shale", "siltstone_heterolithic", "conglomerate_breccia")  # of several ages under one name
NAMES = (*GRIT, *OLD)
SHALE = ("older_hard_rock", "old_red_wales")
AFTER = os.environ.get("SPLIT") == "shale"  # the split found by lot, a lead: the second leak is old shale's and the Welsh red beds', the first all other names'
if AFTER:
    GRIT, OLD = tuple(k for k in NAMES if k not in SHALE), SHALE
ONE, TWO_, TAG = ("other", "shale", "-shale") if AFTER else ("grit", "old", "")
NODES = np.geomspace(0.44, 5.13, 5)  # mm a day
FINE = np.geomspace(0.44, 5.13, 17)
NAMED = ("d0031", "d0083", "d0064")
ONE_MORE = 3.84  # what one added number takes off by luck one time in twenty
CAP = {"old": (1.47, 1.97), "shale": (1.47, 1.97), "other": (1.47, 1.97), "grit": (1.20, 1.67)}  # mm a day, winter, day 10: the rivers, and the most (leak/4, seventh round: old hard rock; sandstone, limestone and grit)
X = X_READ = None


def draws(last):
    names = np.load(Path(last) / "told.npz")["names"].astype(str)
    return [*NAMED, *[str(k) for k in names[20 :: len(names) // 20][:20] if k not in NAMED]]


def found(whole, last, name):
    return np.load(next(p for p in (Path(last) / f"{name}.npz", Path(whole) / f"{name}.npz") if p.exists()))


def group(g, i):
    """0 none, 1 grit, 2 old, 3 mixed; and the rock's name."""
    rock, kind = g["rock_unit"][i], g["kind"][i]
    out = np.zeros(len(i), int)
    for n, of in enumerate((GRIT, OLD, MIXED), 1):
        out[np.isin(rock, [ROCK_UNITS.index(k) for k in of]) & np.isin(kind, (5, 6))] = n
    return out, rock


def mudstone(g):
    """Clay by wold's table over old mudstones. The soft clays keep their clay."""
    return (g["texture"] == "clay") & np.isin(g["kind"], (5, 6))


def loam(ground):
    g = eb.load(ground)
    g["texture"] = np.where(mudstone(g), "loam", g["texture"].astype("U12"))


def bit(job):
    u, i, k, seed, leak = job
    return wr.one(("s", u, "", (i, k), seed) if leak is None else ("s", u, "", (i, k), seed, np.full(len(i), leak)))


def grown(pool, z, u, g, at, seed):
    """(rows, 6): as drawn, then at the five leaks where the rock is the floor. Fifths with no clay and no rock of ours are as saved."""
    i, k = at
    of, _ = group(g, i)
    clay, got = mudstone(g)[i], {}
    jobs = []
    for n, leak in enumerate((None, *NODES)):
        rows = np.flatnonzero(clay if leak is None else of > 0)
        for b in np.array_split(rows, max(len(rows) // 400, 1)):
            jobs.append((n, b, pool.submit(bit, (u, i[b], k[b], seed, leak))))
    for v in ("start", "deep", "down"):
        got[v] = np.repeat(np.asarray(z[v], "f4")[:, None], 6, 1)
    for n, b, f in jobs:
        q = f.result()
        for v in got:
            got[v][b, n] = q[v]
            if n == 0:
                got[v][b] = np.where(of[b, None] > 0, got[v][b], q[v][:, None])
    return got


def grow(*a):
    g, at, to = np.load(a[0]), np.load(a[7])["at"].T, Path(a[11])
    to.mkdir(exist_ok=True)
    with ProcessPoolExecutor(CORES, initializer=loam, initargs=(a[0],)) as pool:
        for name in draws(a[10]):
            path, t = to / f"{name}.npz", time.time()
            if path.exists():
                continue
            z = dict(np.load(Path(a[8]) / f"{name}.npz" if (Path(a[8]) / f"{name}.npz").exists() else Path(a[10]) / f"{name}.npz"))
            if "down" not in z:
                z["down"] = np.nan_to_num(np.load(Path(a[10]) / f"down-{name}.npz")["down"])
            np.savez_compressed(path, **grown(pool, z, z["u"], g, at, 0))
            print(f"{name} {time.time() - t:.0f} s", flush=True)


class Mixed(sl.Mix):
    def __init__(self, t, z):
        self.t, self.deep, self.start, self.down = t, z["deep"], z["start"], z["down"]


def hats(leak):
    return np.r_[0.0, [np.interp(np.log(leak), np.log(NODES), e) for e in np.eye(5)]]


def weights(first, second, grit, old):
    w = np.zeros((len(first), 6))
    w[:, 0] = 1
    w[first], w[second] = hats(grit), hats(old)
    return w


def ready(a):
    global X
    t = wl.told(a)
    t.z["stands"] = np.ones(len(t.z["dated"]))
    of, rock = group(t.g, t.z["at"][:, 0])
    X = t, of, rock, [wl.ratios(t, h) for h in range(3)], a
    return X


def score(v, h, r):
    return float(wd.joint(v[h], r[h], h))


def one_draw(name):
    """Marks at every pair of leaks: FINE x FINE, grit then old; the same with the mixed names on the grit side at NODES; and as drawn, with and without loam."""
    t, of, _, r, a = X
    m = Mixed(t, np.load(Path(a[11]) / f"{name}.npz"))
    told = lambda w: [[q[k] for k in wl.KEYS] for q in m(w)]  # noqa: E731
    fine = np.array([[told(weights(of == 1, of == 2, x, y)) for y in FINE] for x in FINE])
    beside = np.array([[told(weights((of == 1) | (of == 3), of == 2, x, y)) for y in NODES] for x in NODES])
    plain = np.array(told(weights(of < 0, of < 0, 1, 1)))
    return name, fine, beside, plain


def dealt(job):
    """Best score of all pairs of leaks, whole, filter and test at the filter's best, for one split of the names."""
    name, splits = job
    t, of, rock, r, a = X
    m, out = Mixed(t, np.load(Path(a[11]) / f"{name}.npz")), []
    for of_first in splits:
        first = ((of == 1) | (of == 2)) & np.isin(rock, [ROCK_UNITS.index(k) for k in of_first])
        second = ((of == 1) | (of == 2)) & ~first
        s = np.array([[score(v, h, r) for h in range(3)] for x in NODES for y in NODES for v in [m(weights(first, second, x, y))]])
        j = np.argmin(s[:, 1])
        out.append([s[:, 0].min(), s[j, 1], s[j, 2], np.min(np.maximum(s[:, 1], s[:, 2]))])
    return name, out


def asked(y, r, h):
    """Joint score and each mark's squared misfit over an array of marks (..., 3, 8)."""
    v = {k: y[..., h, j] for j, k in enumerate(wl.KEYS)}
    q = wd.squares(v, r[h], h)
    return np.sum(list(q.values()), 0), q


def region(y, r, leaks, text):
    s = [asked(y, r, h)[0] for h in range(3)]
    ok = (s[1] <= LINE) & (s[2] <= LINE)
    n, same = len(leaks), np.eye(len(leaks), dtype=bool)
    grit, old = np.meshgrid(leaks, leaks, indexing="ij")
    said = f"{text}: filter half passes {(s[1] <= LINE).sum()} of {n * n} pairs, then the test half {ok.sum()}; equal leaks {(ok & same).sum()} of {n}. Best whole {s[0].min():.1f} at {grit.flat[s[0].argmin()]:.2f}, {old.flat[s[0].argmin()]:.2f}; equal {s[0][same].min():.1f} at {leaks[s[0][same].argmin()]:.2f}"
    j, e = s[1].argmin(), s[1][same].argmin()
    said += f". Filter's best {s[1].flat[j]:.1f} at {grit.flat[j]:.2f}, {old.flat[j]:.2f}, test there {s[2].flat[j]:.1f}; equal {s[1][same][e]:.1f} at {leaks[e]:.2f}, test {s[2][same][e]:.1f}; least of the worse half {np.maximum(s[1], s[2]).min():.1f}, equal {np.maximum(s[1], s[2])[same].min():.1f}"
    if ok.any():
        ratio, gap = old[ok] / grit[ok], old[ok] - grit[ok]
        said += f". REGION {ONE} {grit[ok].min():.2f} to {grit[ok].max():.2f}, {TWO_} {old[ok].min():.2f} to {old[ok].max():.2f}; {TWO_} over {ONE} {ratio.min():.2f} to {ratio.max():.2f}, middle {np.median(ratio):.2f}; {TWO_} less {ONE} {gap.min():+.2f} to {gap.max():+.2f}"
    print(said)
    return s, ok


def picture(ok, leaks, mark="#"):
    print(f"     {TWO_:>5} " + " ".join(f"{v:.1f}" for v in leaks))
    for x, row in zip(leaks, ok, strict=True):
        print(f"  {ONE:5} {x:4.2f} " + " ".join(f" {mark if q else '.'} " for q in row))


def judge(*a):
    t, of, rock, r, _ = ready(a)
    w = np.bincount(of[t.nat], t.z["share"], 4)
    print("share of the sample's ground, %: none of these " + ", ".join(f"{k} {100 * v / w.sum():.0f}" for k, v in zip(("", "grit", "old", "mixed"), w, strict=True)))
    names, kept = draws(a[10]), {}
    u, y = (np.load(Path(a[10]) / "told.npz")[k] for k in ("names", "y"))
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        for name, fine, beside, plain in pool.map(one_draw, names):
            kept[name] = fine, beside, plain
            was = y[list(u).index(name)]
            leak = float(wr.values(found(a[8], a[10], name)["u"])["leak"])
            print(f"\n{name}, leak as drawn {leak:.2f}: clay {', '.join(f'{asked(was, r, h)[0]:.1f}' for h in range(3))}; loam {', '.join(f'{asked(plain, r, h)[0]:.1f}' for h in range(3))} (whole, filter, test); with loam " + ", ".join(f"{k} {v:.2f}" for k, v in zip(wl.KEYS, plain[0], strict=True)))
            _, ok = region(fine, r, FINE, "  two leaks")
            region(beside, r, NODES, "  the mixed names with the grit, five leaks")
            if ok.any():
                picture(ok, FINE)
        np.savez_compressed(Path(a[11]) / f"fine{TAG}.npz", names=names, fine=[kept[k][0] for k in names], beside=[kept[k][1] for k in names], plain=[kept[k][2] for k in names])
        print("\nbetween the nodes: marks read from leaks 1, 3 and 5 alone, less those grown at 2 and 4, root mean square (slope, thinning, water down and amounts by log)")
        pulls(kept, r)
        if AFTER:
            return nations(a, [k for k in names if k in NAMED])
        rng = np.random.default_rng(940)
        pairs = [c for c in combinations(NAMES, 2) if set(c) != set(GRIT)]
        halves = [tuple(k for k, q in zip(NAMES, rng.random(len(NAMES)) < 0.5, strict=True) if q) for _ in range(200)]
        splits = [GRIT, *pairs, *[h for h in halves if 0 < len(h) < len(NAMES)]]
        live = [k for k in names if k in NAMED or asked(kept[k][0], r, 0)[0].min() <= 25]
        print(f"\nleaks dealt to the 14 names by lot: {len(pairs)} other pairs of names against the rest, and {len(splits) - len(pairs) - 1} splits at even odds; five leaks each; draws {', '.join(live)}")
        for name, v in pool.map(dealt, [(k, splits) for k in live]):
            v, n = np.array(v), len(pairs)
            for lab, j in (("whole", 0), ("filter", 1), ("worse half", 3)):
                print(f"  {name}, {lab}: grit and coal {v[0, j]:.1f}; other pairs as good or better {100 * (v[1 : n + 1, j] <= v[0, j]).mean():.0f} %, middle {np.median(v[1 : n + 1, j]):.1f}, best {v[1 : n + 1, j].min():.1f} ({' and '.join(splits[1 + v[1 : n + 1, j].argmin()])}); even splits {100 * (v[n + 1 :, j] <= v[0, j]).mean():.0f} %, middle {np.median(v[n + 1 :, j]):.1f}, best {v[n + 1 :, j].min():.1f}")


def pulls(kept, r):
    """Which mark pulls which way: change of each for a doubling of each leak, over the draws; and the pairs each mark alone lets in on both halves."""
    L, miss = np.log(FINE / FINE[0]) / np.log(2), []
    for fine, _, _ in kept.values():
        v = fine[::4, ::4]
        logs = np.array([k not in wl.FLOOR for k in wl.KEYS])
        y = np.where(logs, np.log(np.maximum(v, 0.02)), v)
        miss.append(np.mean([(((q[:-1:2] + q[2::2]) / 2 - q[1::2]) ** 2).reshape(-1, 3, 8).mean((0, 1)) for q in (y, y.swapaxes(0, 1))], 0))
    print("  " + ", ".join(f"{k} {m:.2f}" for k, m in zip(wl.KEYS, np.sqrt(np.median(miss, 0)), strict=True)))
    a, b = np.meshgrid(L, L, indexing="ij")
    x = np.c_[np.ones(a.size), a.ravel(), b.ravel()]
    for lab, names in (("the three", NAMED), ("all 23, middle", tuple(kept))):
        print(f"mark by mark, {lab}: change for a doubling of the first leak | of the second (percent, or points for place and dates); pairs it lets in alone on both halves, %, and equal leaks, %; of those, second over first, least and most")
        for j, k in enumerate(wl.KEYS):
            c, let, same, ratio = [], [], [], []
            for name in names:
                f = kept[name][0]
                y = f[:, :, 0, j] if k in wl.FLOOR else np.log(np.maximum(f[:, :, 0, j], 0.02))
                if np.isfinite(y).all():
                    c.append(np.linalg.lstsq(x, y.ravel(), rcond=None)[0][1:])
                line = 1e-9 if k == "place" else 1.645**2 + 1e-9
                ok = (asked(f, r, 1)[1][k] <= line) & (asked(f, r, 2)[1][k] <= line)
                let.append(ok.mean()), same.append(ok[np.eye(len(FINE), dtype=bool)].mean())
                ratio += list((FINE[None] / FINE[:, None])[ok])
            p = np.median(c, 0) if k in wl.FLOOR else 100 * (np.exp(np.median(c, 0)) - 1)
            print(f"  {k}: {p[0]:+.1f} | {p[1]:+.1f}; {100 * np.mean(let):.0f}, equal {100 * np.mean(same):.0f}" + (f"; {min(ratio):.2f} to {max(ratio):.1f}" if ratio else "; none"))


def nations(a, names):
    """One leak for Wales's rock and one for the rest's, to see if the rock does more than the border; and bog by rock and nation beside part 1 of the peat map."""
    import peat_deep

    t, of, _, r, _ = X
    i, hard = t.z["at"][:, 0], of > 0
    england, wales = peat_deep.england(t.g["at"][i], a[4])
    for name in names:
        m = Mixed(t, np.load(Path(a[11]) / f"{name}.npz"))
        s = np.array([[[score(v, h, r) for h in range(3)] for v in [m(weights(hard & ~wales, hard & wales, x, y))]][0] for x in NODES for y in NODES])
        mine = np.array([[score(v, h, r) for h in range(3)] for x in NODES for y in NODES for v in [m(weights(of == 1, of == 2, x, y))]])
        for lab, q in (("by rock", mine), ("by border, Wales and the rest", s)):
            j = np.maximum(q[:, 1], q[:, 2]).argmin()
            print(f"  {name}, {lab}, five leaks: least of the worse half {max(q[j, 1:]):.1f} at {NODES[j // 5]:.2f} and {NODES[j % 5]:.2f}, whole {q[j, 0]:.1f}; pairs that pass both halves {((q[:, 1] <= LINE) & (q[:, 2] <= LINE)).sum()}")
        j = np.maximum(mine[:, 1], mine[:, 2]).argmin()
        w = weights(of == 1, of == 2, NODES[j // 5], NODES[j % 5])
        bog = ((m.deep[t.nat] >= t.cut[:, None]) * w[t.nat]).sum(1)
        e = ((m.deep[t.nat] >= t.cut[:, None]) * weights(of == 1, of == 2, 1.5, 1.5)[t.nat]).sum(1)
        for lab, k in ((TWO_, 2), (ONE, 1)):
            for nation, on in (("England", england), ("Wales", wales), ("Scotland", ~england & ~wales)):
                q = ((of == k) & on)[t.nat] & t.s.known[t.r]
                v = t.z["share"][q]
                if q.sum() >= 15:
                    print(f"    {lab}, {nation}, {q.sum()} fifths: deep bog mapped {100 * np.average(t.truth[q], weights=v):.1f} %, at the best pair {100 * np.average(bog[q], weights=v):.1f}, at 1.5 for both {100 * np.average(e[q], weights=v):.1f}")


def marks(*a):
    """Each mark's squared misfit at the best pair of every split, and what Scotland and Wales alone say of one leak for old hard rock. Reads what is grown."""
    import peat_deep

    t, _, _, r, _ = ready(a)
    i = t.z["at"][:, 0]
    rock = t.g["rock_unit"][i]
    hard = group(t.g, i)[0]
    hard = (hard == 1) | (hard == 2)
    _, wales = peat_deep.england(t.g["at"][i], a[4])
    named = lambda of: hard & np.isin(rock, [ROCK_UNITS.index(k) for k in of])  # noqa: E731
    splits = {"grit and coal | the rest": ~named(("millstone_grit", "coal_bearing")), "the rest | old shale and red beds": named(SHALE), "the rest | Wales": wales}
    for name in NAMED:
        m = Mixed(t, np.load(Path(a[11]) / f"{name}.npz"))
        for lab, second in {"one leak": None, **splits}.items():
            pairs = [(x, x) for x in NODES] if second is None else [(x, y) for x in NODES for y in NODES]
            q = []
            for x, y in pairs:
                v = m(weights(hard & ~second, hard & second, x, y) if second is not None else weights(hard, hard & False, x, x))
                q.append((v, [wd.squares(v[h], r[h], h) for h in range(3)]))
            b = min(range(len(q)), key=lambda j: max(sum(q[j][1][h].values()) for h in (1, 2)))
            v, e = q[b]
            print(f"{name}, {lab}: {pairs[b][0]:.2f} and {pairs[b][1]:.2f}; whole, filter, test {', '.join(f'{sum(k.values()):.1f}' for k in e)}; by mark, whole (filter, test): " + "; ".join(f"{k} {v[0][k]:.2f}, {e[0][k]:.1f} ({e[1][k]:.1f}, {e[2][k]:.1f})" for k in wl.KEYS))
    if AFTER:
        return
    z, line, none, apart = np.load(Path(a[11]) / "fine.npz"), 1.645**2 + 1e-9, 0, []
    for name, f in zip(z["names"], z["fine"], strict=True):
        q = asked(f, r, 0)[1]
        w, s = (np.diagonal(q[k]) for k in ("Wales", "Scotland"))
        none += not ((w <= line) & (s <= line)).any()
        apart.append((w + s).min())
        said = [f"{FINE[v <= line].min():.2f} to {FINE[v <= line].max():.2f}" if (v <= line).any() else "none" for v in (w, s)]
        j = (w + s).argmin()
        print(f"{name}, one leak for old hard rock, whole sample: Wales's mark is met at {said[0]}, Scotland's at {said[1]}; least sum of the two {apart[-1]:.1f} at {FINE[j]:.2f}, Wales {f[j, j, 0, 1]:.1f} %, Scotland {f[j, j, 0, 2]:.1f} %")
    print(f"no single leak meets both in {none} of {len(apart)} draws; least sum {min(apart):.1f}, 5.99 by luck one time in twenty")


def through(a):
    """Draws with a pair that passes both halves on the sample."""
    z, t = np.load(Path(a[11]) / f"fine{TAG}.npz"), X[0]
    r = [wl.ratios(t, h) for h in range(3)]
    return [str(k) for k, f in zip(z["names"], z["fine"], strict=True) if ((asked(f, r, 1)[0] <= LINE) & (asked(f, r, 2)[0] <= LINE)).any()]


def full(*a):
    """Seed 0 for each draw that comes through, NAMED first, four at most, then seeds 1 and 2."""
    ready(a)
    g, last = np.load(a[0]), Path(a[10])
    at = np.nonzero(g["there"] & ((g["pr"] - g["sun"]).sum(1) > 100)[:, None])
    come = through(a)[:4]
    print("come through on the sample: " + (", ".join(through(a)) or "none"))
    with ProcessPoolExecutor(CORES, initializer=loam, initargs=(a[0],)) as pool:
        for seed in range(3):
            for name in come:
                path, t, old = Path(a[11]) / f"full-{name}-{seed}.npz", time.time(), last / f"full-{name}-{seed}.npz"
                if path.exists():
                    continue
                u = found(a[8], last, name)["u"]
                if old.exists():
                    z = {v: np.load(old)[v][at] for v in ("start", "deep", "down")}
                else:
                    bits = np.array_split(np.arange(len(at[0])), 90)
                    got = list(pool.map(bit, [(u, at[0][b], at[1][b], seed, None) for b in bits]))
                    z = {v: np.concatenate([q[v] for q in got]) for v in ("start", "deep", "down")}
                np.savez_compressed(path, **grown(pool, z, u, g, at, seed))
                print(f"{path.name} {time.time() - t:.0f} s", flush=True)


def there(job):
    name, seed = job
    t, _, _, r, a = X
    g = t.g
    at = np.nonzero(g["there"] & ((g["pr"] - g["sun"]).sum(1) > 100)[:, None])
    of, _ = group(g, at[0])
    read, halves, z = X_READ[0], X_READ[1], np.load(Path(a[11]) / f"full-{name}-{seed}.npz")
    z = {v: z[v] for v in ("start", "deep", "down")}
    out = np.zeros((5, 5, 3, 8))
    for x in range(5):
        for y in range(5):
            col = np.select([of == 1, of == 2], [x + 1, y + 1], 0)
            b = {v: np.zeros(g["there"].shape, "f4") for v in z}
            for v in z:
                b[v][at] = z[v][np.arange(len(col)), col]
            n, s = t.n, t.s
            cut, w = np.where(s.scots, 0.5, 0.4)[:, None], (s.free * s.known)[:, None] * np.ones(5)
            v = read(b) | {"down": wl.middle(b["down"][n].ravel(), ((b["deep"][n] >= cut) * w).ravel())}
            out[x, y] = [[q[k] for k in wl.KEYS] for q in (v, *halves(b))]
    return name, seed, out



def whole(*a):
    global X_READ
    t, _, _, r, _ = ready(a)
    X_READ = wr.whole(t, a[5], a[8]), wl.parted(t, a)
    jobs = sorted((p.stem[5:-2], int(p.stem[-1])) for p in Path(a[11]).glob("full-*.npz"))
    with ProcessPoolExecutor(CORES, mp_context=get_context("fork")) as pool:
        got = {(n, s): y for n, s, y in pool.map(there, jobs)}
    np.savez_compressed(Path(a[11]) / f"whole{TAG}.npz", jobs=[f"{n}-{s}" for n, s in got], y=list(got.values()))
    for name in dict.fromkeys(n for n, _ in jobs):
        every = []
        for seed in [s for n, s in jobs if n == name]:
            y = got[name, seed]
            s, ok = region(y, r, NODES, f"{name}, seed {seed}, all the ground")
            every.append(ok & (s[0] <= LINE))
            j = np.unravel_index(np.argmin(s[0]), s[0].shape)
            print(f"    at its best {NODES[j[0]]:.2f}, {NODES[j[1]]:.2f}: " + ", ".join(f"{k} {v:.2f}" for k, v in zip(wl.KEYS, y[j][0], strict=True)))
        ok = np.all(every, 0)
        print(f"  {name}: both halves and the whole, on every seed: {ok.sum()} of 25 pairs, equal {np.diag(ok).sum()} of 5")
        picture(ok, NODES)


def winter(job):
    """Mean water let down from November to March, mm a day, on fifths over 700 mm to spare, by group; as leak_low_flows.py's `drained` (exp/leak-outsider c5b5048), with a leak for each fifth and peat as grown at it."""
    name, n, a = job
    from wold.engine import Engine, Places
    from wold.engine.params import CANOPY
    from wold.history import nation, peat

    g = eb.GROUND
    z = np.load(Path(a[11]) / f"{name}.npz")
    (i, k), w = np.load(a[7])["at"].T, wr.values(found(a[8], a[10], name)["u"])
    of, _ = group(g, i)
    q = np.flatnonzero(((of == 1) | (of == 2)) & ((g["pr"] - g["sun"])[i].sum(1) > 700))
    i, k, of, was, leak = i[q], k[q], of[q], z["deep"][q, n + 1].astype(float), NODES[n]
    one, texture = np.ones((len(i), 1)), g["texture"][i][:, None]
    way, tan = g["way"][i, k], g["tan"][i, k]
    shed = 1000 * w["side_under"] * w["depth"] * (tan / (2 * way) + np.pi**2 * w["depth"] / (16 * way**2))
    takes = np.where(was >= peat.BOG_M, np.minimum(leak + shed, peat.passes(was, w["thin_days"], w["deep_days"])), leak)
    p = Places([""] * len(i), ["lower_slope"], one, peat.SOIL_M * one, 100 * one, 0.5 * one, texture, bog=np.zeros(len(i), bool), plain_m=np.zeros(len(i)), to_channel=way, slope=tan[:, None],
               perch=w["depth"] * one, perch_leak=1000.0 * one, peat_m=0 * one, peat_pass=takes[:, None], slab_k=w["side"] * one)  # fmt: skip
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **nation.month(10))
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    e.reshape(bog=(was[None] >= peat.BOG_M)[..., None], **peat.ground(was[None], peat.SOIL_M, texture))
    high = 1 + (w["rain"] - 1) * np.clip(g["elevation"][i] / eb.HILL_M, 0, 1)
    air = {"tas": g["tas"][i].astype(float), "pr": g["pr"][i] * high[:, None], "pet": g["sun"][i] * np.where(was >= peat.BOG_M, w["thirst_bog"], w["thirst_ground"])[:, None]}
    rng = np.random.default_rng(0)
    for _ in range(5):
        e.year(peat.weather(air, 1, rng))
    e._recession = e._recession * 1e9
    empty, got = e.state["table"].copy(), 0.0
    for _ in range(20):
        e.state["table"][:] = empty
        before = empty[0].copy()
        m = e.year(peat.weather(air, 1, rng), keep=True)["months"]["table"][0]
        got = got + np.diff(np.concatenate([before[:, None], m], -1), axis=-1) / 20
    cold = (got / np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))[:, [10, 11, 0, 1, 2]].mean(1)
    return name, n, [cold[of == j].mean() for j in (1, 2)], [cold[(of == j) & (was < peat.BOG_M)].mean() if ((of == j) & (was < peat.BOG_M)).any() else np.nan for j in (1, 2)], [(was[of == j] >= peat.BOG_M).mean() for j in (1, 2)]


def rivers(*a):
    t, _, _, r, _ = ready(a)
    come = list(dict.fromkeys([*NAMED, *through(a)]))
    with ProcessPoolExecutor(CORES, initializer=loam, initargs=(a[0],)) as pool:
        got = {(n, j): v for n, j, *v in pool.map(winter, [(k, j, a) for k in come for j in range(5)])}
    z = np.load(Path(a[11]) / f"fine{TAG}.npz")
    for name in come:
        down = np.array([got[name, j][0] for j in range(5)])
        for h, lab in enumerate((ONE, TWO_)):
            reach = [float(np.exp(np.interp(c, down[:, h], np.log(NODES)))) if c < down[-1, h] else np.inf for c in CAP[lab]]
            print(f"{name}, {lab}: winter water down at {', '.join(f'{v:.2f}' for v in NODES)}: {', '.join(f'{v:.2f}' for v in down[:, h])} mm a day; bare ground {', '.join(f'{got[name, j][1][h]:.2f}' for j in range(5))}; peat on {', '.join(f'{100 * got[name, j][2][h]:.0f}' for j in range(5))} %. The rivers' {CAP[lab][0]} is met at a leak of {reach[0]:.2f}, the most, {CAP[lab][1]}, at {reach[1]:.2f}")
        f = z["fine"][list(z["names"]).index(name)]
        ok = (asked(f, r, 1)[0] <= LINE) & (asked(f, r, 2)[0] <= LINE)
        fits = lambda level: np.outer(*[np.interp(np.log(FINE), np.log(NODES), down[:, h]) <= CAP[lab][level] for h, lab in enumerate((ONE, TWO_))])  # noqa: B023, E731
        ratio = FINE[None] / FINE[:, None]
        for level, text in ((1, "the most"), (0, "the rivers' own middle")):
            left = ok & fits(level)
            said = f"  region of {ok.sum()} pairs; under {text}: {left.sum()}"
            if left.any():
                said += f", {TWO_} over {ONE} {ratio[left].min():.2f} to {ratio[left].max():.2f}, {TWO_} at most {FINE[left.any(0)].max():.2f}, {ONE} at most {FINE[left.any(1)].max():.2f}; equal leaks {np.diag(left).sum()}"
            print(said)


def wells(*_):
    """Hills a rock, ten wells each, for four chances in five to tell a gap from none at 5 %, one-sided, by how far apart the hills' own middles lie. The spread is not sourced: each line is an IF."""
    gaps = (1.25, 1.5, 2, 2.5, 3, 4, 6)
    print("spread of a hill's middle, as a ratio (one standard deviation) | hills a rock for gaps of " + ", ".join(f"{x}" for x in gaps) + " times | what 9 hills a rock must show")
    for ratio in (1.5, 2, 2.5, 3.25, 4, 5):
        sd, need = np.log(ratio), []
        for gap in gaps:
            need.append(next(n for n in range(2, 5000) if nct.sf(student.ppf(0.95, 2 * n - 2), 2 * n - 2, np.log(gap) / (sd * np.sqrt(2 / n))) >= 0.8))
        print(f"  {ratio} | {need} | {np.exp(student.ppf(0.95, 16) * sd * np.sqrt(2 / 9)):.1f} times")


def prove(*a):
    g, (i, k) = np.load(a[0]), np.load(a[7])["at"].T
    of, _ = group(g, i)
    with ProcessPoolExecutor(CORES, initializer=loam, initargs=(a[0],)) as pool:
        for name in NAMED[:2]:
            u, z = found(a[8], a[10], name)["u"], np.load(Path(a[11]) / f"{name}.npz")
            theirs = np.load(Path(a[1]) / f"out/leak-rivals/clay/full-{name}.loam-0.npz")["deep"][i, k]
            q = (g["kind"][i] == 5) & ((g["pr"] - g["sun"]).sum(1)[i] > 100) & (theirs > 0)
            print(f"{name}: loam beside leak/3's, {q.sum()} fifths of hard rock: within 2 cm on {100 * np.mean(np.abs(z['deep'][q, 0] - theirs[q]) < 0.02):.1f} %; deep bog {100 * np.mean(z['deep'][q, 0] >= 0.4):.2f} and {100 * np.mean(theirs[q] >= 0.4):.2f} %")
            col = np.select([of == 1, of == 2], [2, 4], 0)
            leak = np.select([of == 1, of == 2], [NODES[1], NODES[3]], float(wr.values(u)["leak"]))
            bits = np.array_split(np.arange(len(i)), 7)
            once = np.concatenate([f.result()["deep"] for f in [pool.submit(bit, (u, i[b], k[b], 0, leak[b])) for b in bits]])
            put = z["deep"][np.arange(len(i)), col]
            print(f"  grown at once at {NODES[1]:.2f} and {NODES[3]:.2f} beside put together: within 2 cm on {100 * np.mean(np.abs(put - once) < 0.02):.1f} % of {len(i)} fifths, most {np.abs(put - once).max():.2f} m")
    t, of, _, r, _ = ready(a)
    with np.load(Path(a[10]) / "told.npz") as q:
        names, y = list(q["names"]), q["y"]
    for name in NAMED:
        z = dict(found(a[8], a[10], name))
        if "down" not in z:
            z["down"] = np.load(Path(a[10]) / f"down-{name}.npz")["down"]
        v = Mixed(t, {x: np.repeat(np.nan_to_num(z[x])[:, None], 6, 1) for x in ("deep", "start", "down")})(weights(of < 0, of < 0, 1, 1))
        print(f"{name}: this reader beside told.npz, whole sample: " + ", ".join(f"{x} {v[0][x]:.2f} {b:.2f}" for x, b in zip(wl.KEYS, y[names.index(name)][0], strict=True)))


if __name__ == "__main__":
    {"grow": grow, "judge": judge, "full": full, "whole": whole, "rivers": rivers, "wells": wells, "prove": prove, "marks": marks}[sys.argv[1]](*sys.argv[2:])
