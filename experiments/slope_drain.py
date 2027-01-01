"""What drains a slope, bare and under peat, and bogs grown with faster soil on it (slope_drain.yaml). Building squares only; the arms are grown by reading.py.

uv run --with scikit-learn python experiments/slope_drain.py drain PREPARED.npz                                                                  by the engine's own law, mm a day
uv run --with scikit-learn python experiments/slope_drain.py score PREPARED.npz RIVALS OUT STORE COUNTRIES FOLDER TENTHS KEPT CORES     TENTHS and KEPT as leak_cold.py of exp/leak-outsider
uv run --with scikit-learn python experiments/slope_drain.py starts PREPARED.npz FOLDER                                                          where a bog gets going, and when"""

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import leak_mix as lm
import numpy as np
import two_floors
from scipy.optimize import lsq_linear

from wold.engine import Engine, Places, core
from wold.history import nation, peat

SLOPES, WARMTH = (0, 3, 7, 11, 15, 25, 90), (6, 7, 8, 9)
SPEEDS = {0.81: "R2-0.7", 2.0: "R2-0.7-side-2", 6.0: "R2-0.7-side-6"}
ARMS = ("R0-0.7", *SPEEDS.values(), "R2-0.4", "R2-0.4-side-6", "R2-0.7-cores", "R2-0.7-side-6-cores", "R2-0.7-side-6-seed-1", "R2-0.7-side-6-seed-2")
JUDGED = SPEEDS[6.0]


def drain(ground):
    g, way, one = np.load(ground), 170.0, np.ones((1, 1))
    d = np.degrees(np.arctan(g["slope"]))
    for a, b in zip(SLOPES[:-1], SLOPES[1:], strict=True):
        q = g["there"] & g["sampled"][:, None] & (d >= a) & (d < b)
        tan, far = np.median(g["tan"][q]), np.median(g["way"][q])
        print(f"fifths of {a} to {b} degrees: {q.sum():,}, way {far:.0f} m; full bare layer sheds at 0.81, 2, 6 m a day: " + ", ".join(f"{1000 * k * 0.35 * (tan / (2 * far) + np.pi**2 * 0.35 / (4 * (2 * far) ** 2)):.2f}" for k in SPEEDS) + " mm a day")
    for deg in (2, 7, 20):
        for k in SPEEDS:
            p = Places([""], ["lower_slope"], one, 0.5 * one, 100 * one, 0.5 * one, np.full((1, 1), "loam"), bog=np.zeros(1, bool), plain_m=np.zeros(1), to_channel=np.array([way]), slope=np.tan(np.radians(deg)) * one, perch=0.35 * one, perch_leak=1000 * one, peat_m=0 * one, peat_pass=0.7 * one, slab_k=k * one)
            e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", **nation.month(10))
            bare = 1000 * e._held_yield.item() * 0.35 / e._seep.item()
            h = np.array([[0.3]])
            e.reshape(bog=(h >= peat.BOG_M)[..., None], **peat.ground(h, 0.5, np.full((1, 1), "loam")))
            base, loose, fall = e._base.item(), e._loose.item(), e._fall.item()
            at = {z: (fall + (base - z) * np.pi**2 / (4 * (2 * loose) ** 2)) * 1000 * 10 ** (core._LOOSE_FLOW - core._LOOSE_FADE * z) for z in (0, 0.1, 0.2, 0.25)}
            print(f"{deg} degrees, {way:.0f} m, soil at {k} m a day: bare and full {bare:.2f}; 0.3 m of peat, floor at {base:.1f} m, water down " + ", ".join(f"{z} m {v:.2f}" for z, v in at.items()))


def classes(t):
    return np.stack([((t >= a) & (t < b)).mean(1) for a, b in zip(SLOPES[:-1], SLOPES[1:], strict=True)], 1)


def unmixed(job):
    """Deep bog of each slope class, %, by least squares across squares, on some redraws."""
    f, y, on, draws = job
    return np.array([100 * lsq_linear(f[q], y[q], (0, 1)).x if len(q := i[on[i]]) > 12 else np.full(len(SLOPES) - 1, np.nan) for i in draws])


def score(ground, rivals, out, store, countries, folder, tenths, kept, cores):
    ld, s = two_floors.deep(rivals, out, store, countries)
    g, n = two_floors.own(ground, s)
    cut, on, spare = np.where(s.scots, 0.5, 0.4)[:, None], s.known, (g["pr"] - g["sun"])[n].sum(1)
    from leak_map import KINDS

    loose = np.isin(g["kind"][n], [list(KINDS).index(k) for k in two_floors.LOOSE])
    arm = {k: np.load(p) for k in (*ARMS, "R0-0.4", "R0-1.2") if (p := Path(folder) / f"reading-{k}.npz").exists()}
    names = [k for k in ARMS if k in arm]
    deep = {k: z["deep"][n] >= cut for k, z in arm.items()}
    share = {k: v.mean(1) * s.free for k, v in deep.items()}
    where = {"all": on, **{k: q & on for k, q in s.nations.items()}, "400-700": on & (spare >= 400) & (spare < 700), "flat": on & (g["slope"][n].mean(1) < 0.05), "loose": on & loose}
    lm.S.update(on=on, deep=s.deep, half=(s.deep >= 0.5).astype(float), ties=1e-6 * np.argsort(np.argsort(s.spare)) / len(s.m), right=ld.right, r0=[share[f"R0-{x}"] for x in (0.4, 0.7, 1.2)], where=where)
    f, warm = classes(np.load(tenths)["slope"][s.g.at[:, 0], s.g.at[:, 1]].astype(float)), g["tas"][n].mean(1)
    soils = {tuple(v) for v in np.load(Path(kept) / "cold-soils.npz")["at"]}
    with np.load(Path(kept) / "july.npz") as z:
        wild = {tuple(v) for v in z["at"][z["nation"] < 2]}
    at = [tuple(v) for v in s.g.at]
    told = np.isfinite(f).all(1) & (f.sum(1) > 0.99)
    grounds = {"Scotland, under 6 degC": on & told & s.scots & (warm < 6) & np.array([v in soils for v in at]), "England and Wales, under 7.5, never ploughed": on & told & ~s.scots & (warm < 7.5) & np.array([v in wild for v in at]), "Scotland, all": on & told & s.scots, "England and Wales, all": on & told & ~s.scots}
    every, ends = np.arange(len(s.m)), lambda x, d=1: f"({np.nanquantile(x, 0.05):.{d}f} to {np.nanquantile(x, 0.95):.{d}f})"
    layers = {"mapped": s.deep, **{k: share[k] for k in names}}
    with ProcessPoolExecutor(int(cores), mp_context=get_context("fork")) as pool:
        bits = np.array_split(np.arange(len(s.draws)), 4 * int(cores))
        placed = [pool.submit(lm.places, ([s.draws[j] for j in q], [share[k] for k in names])) for q in bits]
        slopes = {(a, k): pool.submit(unmixed, (f, y, q, [every, *s.draws])) for a, q in grounds.items() for k, y in layers.items()}
        whole, placed = lm.places(([every], [share[k] for k in names]))[0], np.concatenate([j.result() for j in placed])
        slopes = {k: j.result() for k, j in slopes.items()}

    near, has = g["near"], (g["near"] >= 0).any(1)
    print("mapped: " + ", ".join(f"{k} {100 * s.deep[q].mean():.1f}" for k, q in where.items()))
    print("arm: deep bog % | squares right; less R0's at like amounts (R0 grows 8.1 to 13.9); right and found in one | dated peats in time")
    for j, k in enumerate(names):
        x, d = whole[j], placed[:, j]
        hit = 100 * (np.where(near[..., None] >= 0, arm[k]["start"][np.maximum(near, 0)], 0) > g["near_age"][:, None, None]).any((1, 2))[has].mean()
        print(f"  {k}: " + ", ".join(f"{w} {100 * share[k][q].mean():.1f} {ends([100 * share[k][i[q[i]]].mean() for i in s.draws])}" for w, q in where.items()) + f" | {x[1]:.1f} {ends(d[:, 1])}; {x[3]:+.1f} {ends(d[:, 3])}; {x[2]:.1f} {ends(d[:, 2])} | {hit:.0f}")
    print("deep bog by slope, %, classes of", SLOPES, "degrees; 15 to 25 over 3 to 7")
    ratio = {}
    for a, q in grounds.items():
        print(f"  {a}, {q.sum()} squares, {(100 * f[q].mean(0)).round().astype(int).tolist()} % of ground in each")
        for k in layers:
            v = slopes[a, k]
            r = np.where(v[:, 1] >= 1, v[:, 4] / np.maximum(v[:, 1], 1e-9), np.nan)
            ratio[a, k] = v[0, 1], r[0]
            print(f"    {k}: " + ", ".join(f"{b:.0f} {ends(c, 0)}" for b, c in zip(v[0], v[1:].T, strict=True)) + f"; {r[0]:.2f} {ends(r[1:], 2)}")
    steep = np.digitize(np.degrees(np.arctan(g["slope"][n])), SLOPES[1:-1])
    room = np.repeat(s.free[:, None], 5, 1) * g["there"][n]
    own = {}
    print("by the slope of wold's own fifths")
    for a, q in {"Scotland": on & s.scots, "England and Wales": on & ~s.scots, "Scotland, 700 mm or more to spare": on & s.scots & (spare >= 700), "England and Wales, 700 mm or more": on & ~s.scots & (spare >= 700)}.items():
        for k in names:
            top, under = (np.stack([(x * (steep == c)).sum(1) * q for c in range(6)]) for x in (room * deep[k], room))
            v = lambda i: 100 * top[:, i].sum(1) / np.maximum(under[:, i].sum(1), 1e-9)  # noqa: E731, B023
            x = v(every)
            own[a, k] = x[4] / max(x[1], 1e-9)
            many = np.array([v(i) for i in s.draws])
            print(f"  {a}, {k}: " + ", ".join(f"{c:.0f}" for c in x) + f"; {own[a, k]:.2f} {ends(many[:, 4] / np.maximum(many[:, 1], 1e-9), 2)}")
    band = np.digitize(warm, WARMTH)
    print("by yearly warmth, under 6, 6 to 7, 7 to 8, 8 to 9, over 9, %: mapped " + ", ".join(f"{100 * s.deep[on & (band == c)].mean():.0f}" for c in range(5)))
    for k in names:
        print(f"  {k}: " + ", ".join(f"{100 * share[k][on & (band == c)].mean():.0f}" for c in range(5)))

    print("MARKS")
    for k in [v for v in names if v.startswith("R2")]:
        x, text = {w: 100 * share[k][q].mean() for w, q in where.items()}, []
        for w, way, v in lm.MARKS:
            text.append((f"{w} {'at least' if way > 0 else 'at most'} {v}: {x[w]:.1f}", way * (x[w] - v) >= 0))
        text.append((f"place {whole[names.index(k)][3]:+.1f}", whole[names.index(k)][3] >= 0))
        for cold, all_ in (("Scotland, under 6 degC", "Scotland, all"), ("England and Wales, under 7.5, never ploughed", "England and Wales, all")):
            use = cold if ratio[cold, k][0] >= 5 else all_
            text.append((f"slope, {use} {ratio[use, k][1]:.2f}", ratio[use, k][1] <= 0.5))
        print(f"  {k}: " + "; ".join(f"{a} {'passes' if ok else 'FAILS'}" for a, ok in text))
    print("ANY SPEED at a leak of 0.7, by a line in the log between 0.81, 2 and 6")
    have = [v for v in SPEEDS if SPEEDS[v] in arm]
    grid = np.geomspace(0.81, 6, 60)
    line = lambda y: np.interp(np.log(grid), np.log(have), y)  # noqa: E731
    met = {f"{w} {'at least' if way > 0 else 'at most'} {v}": way * (line([100 * share[SPEEDS[a]][where[w]].mean() for a in have]) - v) >= 0 for w, way, v in lm.MARKS} | {"place": line([whole[names.index(SPEEDS[a])][3] for a in have]) >= 0}
    for k, v in met.items():
        print(f"  {k}: " + (f"met from {grid[v].min():.2f} to {grid[v].max():.2f} m a day" if v.any() else "never met"))
    print("  all at once:", "yes" if np.all(list(met.values()), 0).any() else "no")


def starts(ground, folder):
    """Where a bog gets going at all, and how long ago, on wet sloping ground."""
    g, arms = np.load(ground), ("R2-0.7", "R2-0.7-side-6", "R2-0.7-cores", "R2-0.7-side-6-cores")
    d, warm = np.degrees(np.arctan(g["slope"])), g["tas"].mean(1)[:, None]
    here, arm = g["there"] & g["sampled"][:, None] & ((g["pr"] - g["sun"]).sum(1)[:, None] > 700), {k: np.load(Path(folder) / f"reading-{k}.npz") for k in arms}
    print("fifths with over 700 mm to spare: % with peat of 0.1 m or more / of 0.4 m or more / when such peat began, years ago, the middle one")
    for name, c in (("under 7 degC", warm < 7), ("7 to 9 degC", (warm >= 7) & (warm < 9))):
        for a, b in zip(SLOPES[:-1], SLOPES[1:], strict=True):
            q = here & c & (d >= a) & (d < b)
            print(f"  {name}, {a} to {b} degrees, {q.sum()}: " + "; ".join(f"{k} {100 * (v['deep'][q] >= 0.1).mean():.0f} / {100 * (v['deep'][q] >= 0.4).mean():.0f} / {np.median(v['start'][q][v['deep'][q] >= 0.1]):,.0f}" for k, v in arm.items()))


if __name__ == "__main__":
    {"drain": drain, "score": score, "starts": starts}[sys.argv[1]](*sys.argv[2:])
