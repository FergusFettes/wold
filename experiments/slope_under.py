"""Bogs grown where the mineral soil goes on draining downhill under peat (slope_under.yaml). Building squares only; the arms are grown by reading.py.

uv run --with scikit-learn python experiments/slope_under.py drain PREPARED.npz                                                     mm a day let down under peat, by hand
uv run --with scikit-learn python experiments/slope_under.py score PREPARED.npz RIVALS OUT STORE COUNTRIES FOLDER TENTHS POINTS CORES    TENTHS as leak_cold.py of exp/leak-outsider; POINTS the 128 open depths"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import leak_mix as lm
import numpy as np
import slope_drain
import two_floors

from wold.history import peat

ARMS = {"R0-0.7": "R0-0.7", "U0": "R2-0.7-side-6", "U1": "U1", "U3": "U3", "U4": "U4", "U0 cores": "R2-0.7-side-6-cores", "U2 cores": "U2-cores", "U3 cores": "U3-cores", "U1 seed 1": "U1-seed-1", "U1 seed 2": "U1-seed-2", "U2 seed 1": "U2-seed-1-cores", "U2 seed 2": "U2-seed-2-cores"}
MEAN, WET = (4, 8, 12), 700  # degrees, mean slope of a square; mm to spare
MAPPED, WITHIN = 0.58, 1.5
THIN = ((0, 3), (3, 5), (5, 7), (7, 10))
NEAR, STEEP = 0.82, (0.10, 0.29)


def drain(ground):
    g = np.load(ground)
    d = np.degrees(np.arctan(g["slope"]))
    depths = (0.1, 0.4, 0.8, 1.2, 1.6, 3.0)
    print("peat passes, mm a day, at", depths, "m:", peat.passes(np.array(depths)).round(2).tolist())
    for a, b in zip(slope_drain.SLOPES[:-1], slope_drain.SLOPES[1:], strict=True):
        q = g["there"] & g["sampled"][:, None] & (d >= a) & (d < b)
        tan, far = np.median(g["tan"][q]), np.median(g["way"][q])
        shed = {k: 1000 * k * 0.35 * (tan / (2 * far) + np.pi**2 * 0.35 / (4 * (2 * far) ** 2)) for k in (0.07, 1.0, 6.0)}
        print(f"  {a} to {b} degrees: " + "; ".join(f"soil at {k} sheds {v:.2f}, let down with the leak under each depth {np.minimum(0.7 + v, peat.passes(np.array(depths))).round(2).tolist()}" for k, v in shed.items()))


def shape(depth, slope, at=None):
    """Logs of the middle depths at 3 to 5, 5 to 7 and 7 to 10 degrees over that at 0 to 3."""
    at = np.arange(len(depth)) if at is None else at
    v = [np.median(depth[i]) if len(i := at[(slope[at] >= a) & (slope[at] < b)]) else np.nan for a, b in THIN]
    return np.log(np.array(v[1:]) / v[0])


def points(path):
    """The measured shape, and that of redraws of whole 1 km squares."""
    r = list(csv.DictReader(open(path)))
    d, s, e, n = (np.array([float(x[c]) for x in r]) for c in ("depth", "Slope_5m", "easting", "northing"))
    square = np.unique((e // 1000) * 10000 + n // 1000, return_inverse=True)[1]
    rng, m = np.random.default_rng(0), square.max() + 1
    return shape(d, s), np.array([shape(d, s, np.concatenate([np.flatnonzero(square == k) for k in rng.integers(m, size=m)])) for _ in range(4000)])


def off(a, b):
    return np.sqrt(np.nanmean((a - b) ** 2, -1))


def score(ground, rivals, out, store, countries, folder, tenths, measured, cores):
    from leak_map import KINDS

    ld, s = two_floors.deep(rivals, out, store, countries)
    g, n = two_floors.own(ground, s)
    cut, on, spare, warm = np.where(s.scots, 0.5, 0.4)[:, None], s.known, (g["pr"] - g["sun"])[n].sum(1), g["tas"][n].mean(1)
    loose = np.isin(g["kind"][n], [list(KINDS).index(k) for k in two_floors.LOOSE])
    arm = {k: dict(np.load(p)) for k, v in {**ARMS, "R0-0.4": "R0-0.4", "R0-1.2": "R0-1.2"}.items() if (p := Path(folder) / f"reading-{v}.npz").exists()}
    names = [k for k in ARMS if k in arm]
    share = {k: (z["deep"][n] >= cut).mean(1) * s.free for k, z in arm.items()}
    where = {"all": on, **{k: q & on for k, q in s.nations.items()}, "400-700": on & (spare >= 400) & (spare < 700), "flat": on & (g["slope"][n].mean(1) < 0.05), "loose": on & loose}
    lm.S.update(on=on, deep=s.deep, half=(s.deep >= 0.5).astype(float), ties=1e-6 * np.argsort(np.argsort(s.spare)) / len(s.m), right=ld.right, r0=[share[f"R0-{x}"] for x in (0.4, 0.7, 1.2)], where=where)
    every, ends = np.arange(len(s.m)), lambda x, d=1: f"({np.nanquantile(x, 0.05):.{d}f} to {np.nanquantile(x, 0.95):.{d}f})"
    with ProcessPoolExecutor(int(cores), mp_context=get_context("fork")) as pool:
        placed = np.concatenate(list(pool.map(lm.places, [([s.draws[j] for j in q], [share[k] for k in names]) for q in np.array_split(np.arange(len(s.draws)), 4 * int(cores))])))
    whole = lm.places(([every], [share[k] for k in names]))[0]
    near, has = g["near"], (g["near"] >= 0).any(1)
    print("deep bog, %: mapped " + ", ".join(f"{k} {100 * s.deep[q].mean():.1f}" for k, q in where.items()))
    for j, k in enumerate(names):
        hit = 100 * (np.where(near[..., None] >= 0, arm[k]["start"][np.maximum(near, 0)], 0) > g["near_age"][:, None, None]).any((1, 2))[has].mean()
        print(f"  {k}: " + ", ".join(f"{w} {100 * share[k][q].mean():.1f} {ends([100 * share[k][i[q[i]]].mean() for i in s.draws])}" for w, q in where.items()) + f" | right {whole[j][1]:.1f}, less R0's {whole[j][3]:+.1f} {ends(placed[:, j, 3])} | dates {hit:.0f}")
    band = np.digitize(warm, slope_drain.WARMTH)
    print("by yearly warmth, under 6, 6 to 7, 7 to 8, 8 to 9, over 9: mapped " + ", ".join(f"{100 * s.deep[on & (band == c)].mean():.0f}" for c in range(5)))
    for k in names:
        print(f"  {k}: " + ", ".join(f"{100 * share[k][on & (band == c)].mean():.0f}" for c in range(5)))

    t = np.load(tenths)["slope"][s.g.at[:, 0], s.g.at[:, 1]].astype(float).mean(1)
    steep, ratio = np.digitize(t, MEAN), {}
    for a, q in {"Scotland": on & np.isfinite(t) & s.scots & (spare >= WET), "England and Wales": on & np.isfinite(t) & ~s.scots & (spare >= WET)}.items():
        print(f"{a}, {WET} mm or more to spare, by mean slope of the square, under 4, 4 to 8, 8 to 12, over 12 degrees; the last over the second. {[int((q & (steep == c)).sum()) for c in range(4)]} squares")
        for k, y in {"mapped": s.deep, **{k: share[k] for k in names}}.items():
            v = lambda i: np.array([100 * y[i[q[i] & (steep[i] == c)]].mean() for c in range(4)])  # noqa: E731, B023
            x, many = v(every), np.array([v(i) for i in s.draws])
            ratio[a, k] = x[3] / x[1]
            print(f"  {k}: " + ", ".join(f"{b:.0f}" for b in x) + f"; {ratio[a, k]:.2f} {ends(many[:, 3] / many[:, 1], 2)}")

    real, draws = points(measured)
    P, Y = (g["pr"] - g["sun"]).sum(1), g["tas"].mean(1)
    ok, deg, thin = (g["sampled"] & (P > 900) & (P < 1700) & (Y > 7) & (Y < 9))[:, None] & g["there"], np.degrees(np.arctan(g["slope"])), {}
    print(f"thinning in Dartmoor's climate, {THIN[1:]} over {THIN[0]} degrees: measured {np.exp(real).round(2).tolist()}; one depth for all is {off(0, real):.2f} off, root mean square of logs; 90 % of redraws are within {np.quantile(off(draws, real), 0.9):.2f}")
    for k in names:
        h = arm[k]["deep"]
        q = ok & (h >= peat.BOG_M)
        x = shape(h[q], deg[q])
        thin[k] = off(x, real), (off(draws, x) < off(draws, 0)).mean(), np.exp(x[-1])
        parts = [ok & (deg >= a) & (deg < b) for a, b in THIN]
        print(f"  {k}: {np.exp(x).round(2).tolist()}, {thin[k][0]:.2f} off; nearer than one depth in {100 * thin[k][1]:.0f} % of redraws; middle depth, cm {[round(100 * float(np.median(h[i & q]))) for i in parts]}, peat on {[round(100 * float((h[i] >= peat.BOG_M).mean())) for i in parts]} % of {[int(i.sum()) for i in parts]} fifths")

    print("ground over 700 mm to spare with 0.1 m of peat or more, by slope of the fifth: water below the top in the growing season, cm; leaving over, sideways and down, mm a year; % with such peat; middle depth, cm")
    wet = (g["sampled"] & (P >= WET))[:, None] & g["there"]
    for a, b in zip(slope_drain.SLOPES[:-1], slope_drain.SLOPES[1:], strict=True):
        q = wet & (deg >= a) & (deg < b)
        print(f"  {a} to {b} degrees: " + "; ".join(f"{k} {100 * np.median(z['season'][i]):.0f}, {np.median(z['left'][i]):.0f}, {100 * i[q].mean():.0f}, {100 * np.median(z['deep'][i]):.0f}" for k in names if "seed" not in k and k != "R0-0.7" for z in [arm[k]] for i in [q & (z["deep"] >= peat.BOG_M)]))

    print("MARKS")
    for k in names:
        x = {w: 100 * share[k][q].mean() for w, q in where.items()}
        text = [(f"{w} {'at least' if way > 0 else 'at most'} {v}: {x[w]:.1f}", way * (x[w] - v) >= 0) for w, way, v in lm.MARKS]
        text += [(f"place {whole[names.index(k)][3]:+.1f}", whole[names.index(k)][3] >= 0), (f"slope {ratio['Scotland', k]:.2f}", MAPPED / WITHIN <= ratio["Scotland", k] <= MAPPED * WITHIN), (f"thinning {thin[k][0]:.2f} off, nearer in {100 * thin[k][1]:.0f} %, {thin[k][2]:.2f} at 7 to 10", thin[k][0] <= NEAR and thin[k][1] >= 0.95 and STEEP[0] <= thin[k][2] <= STEEP[1])]
        print(f"  {k}: " + "; ".join(f"{a} {'passes' if ok_ else 'FAILS'}" for a, ok_ in text) + f"; England at 1.3 to 1.9: {'inside' if 1.3 <= x['England'] <= 1.9 else 'outside'}")


if __name__ == "__main__":
    {"drain": drain, "score": score}[sys.argv[1]](*sys.argv[2:])
