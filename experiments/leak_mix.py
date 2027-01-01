"""Whether leaks that vary from spot to spot could give each nation its deep bog: weighted sums of the arms of reading.py (leak_mix.yaml). Nothing is grown. Building squares only.

uv run --with scikit-learn python experiments/leak_mix.py PREPARED.npz RIVALS OUT STORE COUNTRIES FOLDER CORES"""

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).parent))

import two_floors  # noqa: E402

LADDER = np.array([0.1, 0.2, 0.4, 0.7, 1.2, 2.4, 4.8, 9.6])
MARKS = (("England", 1, 2.3), ("England", -1, 4.5), ("Wales", -1, 9.0), ("Scotland", -1, 30.0), ("400-700", 1, 5.2))  # at least, or at most
TIGHT, GLEY, FREE = (0.08, 0.6, 1.2), (0.1, 0.3, 1.0), (1.75, 3.9, 9.45)
SHARE, SHARES = 976 / 2531, (0.24, 0.61)
S = {}


def onto(leaks):
    """Weights on the ladder of an even draw of leaks."""
    x = np.clip(np.interp(np.log(leaks), np.log(LADDER), np.arange(len(LADDER))), 0, len(LADDER) - 1)
    j = np.minimum(x.astype(int), len(LADDER) - 2)
    return (np.bincount(j, 1 - (x - j), len(LADDER)) + np.bincount(j + 1, x - j, len(LADDER))) / len(leaks)


def spread(points):
    """Leaks at even steps of a law with these 5, 50 and 95 % points, straight in the log and carried on beyond."""
    u, (a, b, c) = (np.arange(20_000) + 0.5) / 20_000, np.log(points)
    return np.exp(np.where(u < 0.5, b + (u - 0.5) * (b - a) / 0.45, b + (u - 0.5) * (c - b) / 0.45))


def sourced():
    from scipy.special import ndtri

    mix = lambda share, tight=TIGHT: share * onto(spread(tight)) + (1 - share) * onto(spread(FREE))  # noqa: E731
    return {"sourced, 0.39 tight": mix(SHARE), **{f"sourced, {v} tight": mix(v) for v in SHARES}, "gley's leaks, 0.39 tight": mix(SHARE, GLEY), "Scotland's hill soils": onto(1.1 * np.exp(np.log(2.2) / ndtri(0.75) * ndtri((np.arange(20_000) + 0.5) / 20_000)))}


def nearest(amount, leave=()):
    """Weights and the least t: every mark widened by the share t of itself. `amount`: what each arm grows, by place."""
    n = len(LADDER)
    rows = [(-np.r_[amount[k], v], -v) if way > 0 else (np.r_[amount[k], -v], v) for m, (k, way, v) in enumerate(MARKS) if k not in leave]
    r = linprog(np.r_[np.zeros(n), 1], A_ub=np.array([a for a, _ in rows]), b_ub=[b for _, b in rows], A_eq=[np.r_[np.ones(n), 0]], b_eq=[1], bounds=[(0, None)] * n + [(None, None)])
    return r.x[:n], r.x[n]


def most(amount, of, way, where, value):
    """The most (way 1) or least (-1) that `of` can grow in a mix where `where` grows `value`; nan where no mix does."""
    r = linprog(-way * amount[of], A_eq=np.array([np.ones(len(LADDER)), amount[where]]), b_eq=[1, value], bounds=(0, None))
    return -way * r.fun if r.success else np.nan


def third(amount, mapped, two, last):
    """Nearest mixes to two nations' mapped amounts: the largest error as a share of the mapped, and the least and most the third grows."""
    n = len(LADDER)
    a, b = [], []
    for k in two:
        a += [np.r_[amount[k], -mapped[k]], np.r_[-amount[k], -mapped[k]]]
        b += [mapped[k], -mapped[k]]
    r = linprog(np.r_[np.zeros(n), 1], A_ub=a, b_ub=b, A_eq=[np.r_[np.ones(n), 0]], b_eq=[1], bounds=[(0, None)] * (n + 1))
    err = r.x[n]
    out = []
    for way in (1, -1):
        q = linprog(way * np.r_[amount[last], 0], A_ub=a, b_ub=b, A_eq=[np.r_[np.ones(n), 0]], b_eq=[1], bounds=[(0, None)] * n + [(0, err + 1e-6)])
        out.append(way * q.fun)
    return err, *out


def amounts(b, i):
    return {k: 100 * b[:, i[q[i]]].mean(1) for k, q in S["where"].items()}


def bound(draws):
    """One redraw: t, amounts at the whole country's nearest mix, and each third nation."""
    out = []
    for i in draws:
        a = amounts(S["b"], i)
        w, t = nearest(a)
        mapped = {k: 100 * S["deep"][i[q[i]]].mean() for k, q in S["where"].items()}
        out.append([t, nearest(a, ("Wales",))[1], most(a, "Wales", -1, "England", 2.3), *(x for two, last in PAIRS for x in third(a, mapped, two, last)[1:])])
    return np.array(out)


PAIRS = ((("England", "Scotland"), "Wales"), (("England", "Wales"), "Scotland"), (("Wales", "Scotland"), "England"))


def places(job):
    """Squares right, and right and found in one, of each mix, and the lead over R0 at like amounts, on some redraws."""
    draws, maps = job
    on, deep, half, ties, r0 = (S[k] for k in ("on", "deep", "half", "ties", "r0"))

    def both(b, i):
        i = i[on[i]]
        return 100 * b[i].mean(), S["right"](b + ties, half, i), 200 * (b[i] * deep[i]).sum() / (b[i].sum() + deep[i].sum())

    out = []
    for i in draws:
        line = np.array(sorted(both(b, i) for b in r0)).T
        out.append([[*x, x[1] - np.interp(x[0], line[0], line[1]), x[2] - np.interp(x[0], line[0], line[2])] for x in (both(b, i) for b in maps)])
    return np.array(out)


def main(ground, rivals, out, store, countries, folder, cores):
    ld, s = two_floors.deep(rivals, out, store, countries)
    g, n = two_floors.own(ground, s)
    cut, slope, spare, on = np.where(s.scots, 0.5, 0.4)[:, None], g["slope"][n].mean(1), (g["pr"] - g["sun"])[n].sum(1), s.known
    arm = {k: np.load(Path(folder) / f"reading-{k}.npz") for k in (*(f"R2-{x}" for x in LADDER), "R0-0.4", "R0-0.7", "R0-1.2", "R2-0.7-cores")}
    share = {k: (z["deep"][n] >= cut).mean(1) * s.free for k, z in arm.items()}
    b = np.stack([share[f"R2-{x}"] for x in LADDER])
    S.update(b=b, on=on, deep=s.deep, half=(s.deep >= 0.5).astype(float), ties=1e-6 * np.argsort(np.argsort(s.spare)) / len(s.m), right=ld.right, r0=[share[f"R0-{x}"] for x in (0.4, 0.7, 1.2)],
             where={"all": on, **{k: q & on for k, q in s.nations.items()}, "flat": on & (slope < 0.05), "400-700": on & (spare >= 400) & (spare < 700)})
    every = np.arange(len(s.m))
    a, ends = amounts(b, every), lambda x: f"({np.nanquantile(x, 0.05):.1f} to {np.nanquantile(x, 0.95):.1f})"
    near, has, age = g["near"], (g["near"] >= 0).any(1), g["near_age"]
    hits = {k: ((np.where(near[..., None] >= 0, z["start"][np.maximum(near, 0)], 0) > age[:, None, None])[has]).reshape(has.sum(), -1) for k, z in arm.items()}
    ladder_hits = np.stack([hits[f"R2-{x}"] for x in LADDER]).astype(float)

    with ProcessPoolExecutor(int(cores), mp_context=get_context("fork")) as pool:
        best, t = nearest(a)
        mixes = {**sourced(), "the nearest mix": best, **{f"R2 at {x}": np.eye(len(LADDER))[j] for j, x in enumerate(LADDER)}}
        maps = [w @ b for w in mixes.values()] + [share["R2-0.7-cores"]]
        bits = np.array_split(np.arange(len(s.draws)), 4 * int(cores))
        jobs = [pool.submit(bound, [s.draws[j] for j in q]) for q in bits], [pool.submit(places, ([s.draws[j] for j in q], maps)) for q in bits]
        whole = places(([every], maps))[0]
        drawn, placed = (np.concatenate([j.result() for j in q]) for q in jobs)

    print(f"{len(s.draws)} redraws of 50 km blocks. Ladder", LADDER)
    print("mapped: " + ", ".join(f"{k} {100 * s.deep[q].mean():.1f}" for k, q in S["where"].items()))
    print("mix: deep bog %, by place | squares right; right and found in one; each less R0's at like amounts (R0 grows 8.1 to 13.9) | dates in time, leak shared by the neighbourhood; by lot")
    for j, name in enumerate([*mixes, "R2-0.7-cores"]):
        if name in mixes:
            w = mixes[name]
            amount, shared, lot = {k: w @ v for k, v in a.items()}, 100 * (w @ ladder_hits.max(2).mean(1)), 100 * (1 - np.prod(1 - np.einsum("l,lpf->pf", w, ladder_hits), 1)).mean()
        else:
            amount, shared, lot = {k: 100 * share[name][q].mean() for k, q in S["where"].items()}, 100 * hits[name].max(1).mean(), np.nan
        rows = [100 * np.array([maps[j][i[q[i]]].mean() for i in s.draws]) for q in S["where"].values()]
        x, d = whole[j], placed[:, j]
        print(f"  {name}: " + ", ".join(f"{k} {v:.1f} {ends(r)}" for (k, v), r in zip(amount.items(), rows, strict=True)) + f" | {x[1]:.1f} {ends(d[:, 1])}; {x[2]:.1f} {ends(d[:, 2])}; {x[3]:+.1f} {ends(d[:, 3])}; {x[4]:+.1f} {ends(d[:, 4])} | {shared:.0f}; {lot:.0f}" + (f" | weights {w.round(2).tolist()}" if name in mixes and not name.startswith("R2") else ""))
        if name in mixes and not name.startswith("R2"):
            print("     marks: " + ", ".join(f"{k} {'at least' if way > 0 else 'at most'} {v}: {'passes' if way * (amount[k] - v) >= -1e-6 else 'FAILS'}" for k, way, v in MARKS))

    print(f"THE BOUND: least t {t:+.3f}, so {'there is a mix' if t <= 0 else 'NO mix'}; {drawn[:, 0].min():+.3f} to {drawn[:, 0].max():+.3f} over redraws, {ends(100 * drawn[:, 0])} %; a mix in {100 * (drawn[:, 0] <= 0).mean():.0f} % of them")
    for k in ("England", "Wales", "Scotland", "400-700"):
        w, v = nearest(a, (k,))
        print(f"  without {k}'s mark: t {v:+.3f}, weights {w.round(2).tolist()}, " + ", ".join(f"{q} {w @ a[q]:.1f}" for q in a))
    print(f"  without Wales's mark there is a mix in {100 * (drawn[:, 1] <= 0).mean():.0f} % of redraws")
    for v in (2.3, 3.4):
        print(f"  England at {v}: Wales from {most(a, 'Wales', -1, 'England', v):.1f} to {most(a, 'Wales', 1, 'England', v):.1f}, Scotland from {most(a, 'Scotland', -1, 'England', v):.1f} to {most(a, 'Scotland', 1, 'England', v):.1f}" + (f"; Wales's least by redraws {ends(drawn[:, 2])}" if v == 2.3 else ""))
    print(f"  Wales at 9: England at most {most(a, 'England', 1, 'Wales', 9.0):.2f}, Scotland with it {most(a, 'Scotland', -1, 'Wales', 9.0):.1f} to {most(a, 'Scotland', 1, 'Wales', 9.0):.1f}; Wales at 4.5: England at most {most(a, 'England', 1, 'Wales', 4.5):.2f}")
    mapped = {k: 100 * s.deep[q].mean() for k, q in S["where"].items()}
    print("TWO FOR THE THIRD")
    for j, (two, last) in enumerate(PAIRS):
        e, lo, hi = third(a, mapped, two, last)
        print(f"  {' and '.join(two)}, met to {100 * e:.0f} % of the mapped: {last} {lo:.1f} to {hi:.1f} for {mapped[last]:.1f}; least and most by redraws {ends(drawn[:, 3 + 2 * j])}, {ends(drawn[:, 4 + 2 * j])}")
    z, old = ({k: v[n] for k, v in arm[name].items()} for name in ("R2-0.7-cores", "R2-0.7"))
    cold = np.digitize(g["tas"][n].mean(1), (6, 7, 8, 9))
    print("THE OTHER GROWTH LAW beside R2 at 0.7, deep bog % by yearly warmth, under 6, 6 to 7, 7 to 8, 8 to 9, over 9: mapped, it, R2: " + "; ".join(f"{(q := on & (cold == c)).sum()} squares {100 * s.deep[q].mean():.0f}, {100 * share['R2-0.7-cores'][q].mean():.0f}, {100 * share['R2-0.7'][q].mean():.0f}" for c in range(5)))
    for name, v in (("it", z), ("R2", old)):
        d = (v["deep"] >= cut) & on[:, None]
        print(f"  {name}: under deep bogs, mean of ground, year {100 * v['year'][d].mean():.0f} cm, growing season {100 * v['season'][d].mean():.0f}; depth of deep bog, middle {np.median(v['deep'][d]):.2f} m")


if __name__ == "__main__":
    main(*sys.argv[1:])
