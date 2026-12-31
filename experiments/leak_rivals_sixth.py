"""Scotland's thin peat: growth in the cold, or the map's class (leak_rivals.yaml, sixth round). Building squares alone.

Arguments as leak_rivals_fourth.py. FLOORS is its growth, with a shut arm; HILLS that of leak_rivals_fifth.py.
uv run --with scikit-learn python experiments/leak_rivals_sixth.py grow OUT STORE COUNTRIES ARMS HILLS.npz TO.npz PROCESSES     tight fifths by plant, and with growth held under 7 degrees
uv run --with scikit-learn python experiments/leak_rivals_sixth.py score OUT STORE COUNTRIES ARMS HILLS.npz FLOORS.npz GROWN.npz
uv run --with scikit-learn python experiments/leak_rivals_sixth.py thin OUT STORE COUNTRIES ARMS FLOORS.npz GROWN.npz"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import leak_rivals as lr
import leak_rivals_deep as ld
import numpy as np
from bog_set import CLOGS, SIDE
from leak_rivals_fifth import LINE, MADE, Ground
from peat_early import Sloping

from wold.engine.core import _look
from wold.history import nation, peat

ARMS, HELD = ("now", "by plant", "growth held under 7 degrees"), 7.0


def one(args):
    path, s, way, tan, clayey, arm = args
    with np.load(path) as z:
        p, at = nation.take(z, s)
    p = replace(p, to_channel=way, slope=tan[:, None], tight=np.ones((len(s), 1), bool))
    Working = type("Working", (Sloping,), {"clayey": clayey[:, None], "clogs": CLOGS, "side": float(SIDE) * 1000 / _look(p.texture, (2,))[..., 0]})
    made = (lambda t: MADE(np.maximum(t, HELD))) if arm == ARMS[2] else MADE
    with patch.object(peat, "Engine", Working), patch.object(peat, "made", made):
        bog, lost = peat.bogs(p, lambda age: {k: v[1:2] if k == "pet" else v for k, v in at(age).items()}, 1, seed=0, washes=peat.WASHED, by_plant=arm == ARMS[1], **nation.month(20))
    assert lost < 1e-6 and np.isfinite(bog).all()
    return bog[:, 0]


def grow(*paths):
    *paths, hills, to, processes = paths
    g, h, t = Ground(*paths), np.load(hills), time.time()
    way, tan, _, _ = g.f["parts"]
    r, k = np.nonzero(g.held)
    r, k = (v[np.random.default_rng(0).permutation(len(r))] for v in (r, k))
    hill = np.zeros(g.held.shape, bool)
    hill[h["row"], h["part"]] = True
    which = [np.flatnonzero(hill[r, k]), np.arange(len(r)), np.arange(len(r))]
    jobs = [(n, b) for n, w in enumerate(which) for b in np.array_split(w, max(1, len(w) // 250))]
    last, start = (np.full((len(ARMS), *way.shape), np.nan, "f4") for _ in range(2))
    early = np.full((len(ARMS), 2, *way.shape), np.nan, "f4")
    with ProcessPoolExecutor(int(processes)) as pool:
        for (n, b), got in zip(jobs, pool.map(one, [(g.path, g.s[r[b]], way[r[b], k[b]], tan[r[b], k[b]], g.clayey[r[b]], ARMS[n]) for n, b in jobs]), strict=True):
            i, j = r[b], k[b]
            last[n][i, j] = got[-1]
            early[n][:, i, j] = got[[-91, -61]]
            thin = got < peat.BOG_M  # the start is the last rise through BOG_M
            after = np.where(thin.any(0), len(got) - np.argmax(thin[::-1], 0), 0)
            start[n][i, j] = np.where(got[-1] >= peat.BOG_M, (len(got) - 1 - after) * 100, np.nan)
    np.savez_compressed(to, at=g.d.g.at, arms=np.array(ARMS), bog=last, early=early, start=start)
    print(f"{len(r)} tight fifths, {len(which[0])} of them grown as now, {time.time() - t:.0f} s")


def score(*paths):
    *paths, hills, floors, grown = paths
    g, z, fl, h = Ground(*paths), np.load(grown), np.load(floors), np.load(hills)
    d, t = g.d, (g.d.deep >= 0.5).astype(float)
    now = fl["bog"][fl["floors"].tolist().index("shut")]
    peats = dict(zip(ARMS, (now, *z["bog"][1:]), strict=True))
    lay = lambda v: g.share(np.where(g.held, np.nan_to_num(v), g.bog[1]) >= g.least)  # noqa: E731
    got = {n: lay(v) for n, v in peats.items()}
    rank = lambda v: v + 1e-6 * np.argsort(np.argsort(d.spare)) / len(v)  # noqa: E731
    right = lambda v, i: ld.right(rank(v), t, i)  # noqa: E731
    print("nation: mapped | grown, right in equal amount (moved from now)")
    for name, i in g.places.items():
        for kind, on in (("all", d.known), ("never ploughed", g.wild), ("the rest", d.known & ~g.wild)):
            k = i & on
            j = np.flatnonzero(k)
            text = []
            for n, v in got.items():
                moved = [right(v, q) - right(got["now"], q) for dr in d.draws for q in [dr[k[dr]]] if t[q].any()]
                text.append(f"{n} {100 * v[k].mean():.1f}, right {right(v, j):.1f} ({right(v, j) - right(got['now'], j):+.1f}; {np.nanquantile(moved, 0.05):+.1f} to {np.nanquantile(moved, 0.95):+.1f})")
            print(f"  {name}, {kind}: {100 * d.deep[k].mean():.1f} | " + "; ".join(text))
    print("tight fifths alone, deep % of them")
    for name, i in g.places.items():
        for kind, on in (("never ploughed", g.wild), ("the rest", d.known & ~g.wild)):
            q = (i & on)[:, None] & g.held
            r = np.nonzero(q)[0]
            block, deep = d.g.block[r], {n: (v[q] >= np.broadcast_to(g.least, q.shape)[q]) * d.free[r] for n, v in peats.items()}
            of, rng = [np.flatnonzero(block == b) for b in np.unique(block)], np.random.default_rng(1)
            draws = [np.concatenate([of[a] for a in rng.integers(len(of), size=len(of))]) for _ in range(300)]
            text = []
            for n, v in deep.items():
                low, top = np.quantile([100 * (v - deep["now"])[a].mean() for a in draws], (0.05, 0.95))
                text.append(f"{n} {100 * v.mean():.1f} ({100 * (v - deep['now']).mean():+.1f}; {low:+.1f} to {top:+.1f})")
            print(f"  {name}, {kind}: {q.sum()} fifths, mapped on their squares {100 * d.deep[r].mean():.1f} | " + "; ".join(text))
    hill = np.zeros(g.held.shape, bool)
    hill[h["row"], h["part"]] = True
    print("dates, hill fifths grown in every arm: % with 0.1 m by 9,000 and by 6,000 years ago; middle start of those with bog today, and of those with bog in every arm")
    for name, i in g.places.items():
        q = i[:, None] & hill & g.held
        both = q & np.isfinite(z["start"]).all(0)
        print(f"  {name}, {q.sum()}:", {n: ([round(100 * float((v[q] >= peat.BOG_M).mean()), 1) for v in z["early"][a]], int(np.nanmedian(z["start"][a][q])), int(np.median(z["start"][a][both]))) for a, n in enumerate(ARMS)})


def thin(*paths):
    *paths, floors, grown = paths
    g, z, fl = Ground(*paths), np.load(grown), np.load(floors)
    d = g.d
    now = np.where(g.held, np.nan_to_num(fl["bog"][fl["floors"].tolist().index("shut")]), g.bog[1])
    peats = {"now": now, **{n: np.where(g.held, np.nan_to_num(z["bog"][a]), g.bog[1]) for a, n in enumerate(ARMS) if a}}
    tight = g.share(g.held)
    peaty = np.nan_to_num(d.peaty)
    slack = d.known & (tight >= 0.5) & d.scots
    for kind, on in (("tight on half or more", slack), ("of them never ploughed", slack & g.wild)):
        print(f"Scotland, {kind}: {on.sum()} squares, peats {100 * d.deep[on].mean():.1f}, peaty tops {100 * peaty[on].mean():.1f}")
        for n, v in peats.items():
            some, deep = g.share((v >= 0.1) & (v < 0.5)), g.share(v >= 0.5)
            with_ = lambda a, b, i, on=on: np.corrcoef(a[i[on[i]]], b[i[on[i]]])[0, 1]  # noqa: E731
            print(f"  {n}: 0.1 to 0.5 m {100 * some[on].mean():.1f}, deeper {100 * deep[on].mean():.1f}; thin goes with peaty tops {lr.ranged(d, lambda i, s=some: with_(s, peaty, i), 2)}, with peats {lr.ranged(d, lambda i, s=some: with_(s, d.deep, i), 2)}; deeper with peats {lr.ranged(d, lambda i, s=deep: with_(s, d.deep, i), 2)}")
    hills = d.known & d.scots & g.wild
    for n, v in peats.items():
        print(f"Scotland's never-ploughed squares, {n}, % of ground over each depth, mapped peats {100 * d.deep[hills].mean():.1f}:", {x: round(100 * float(g.share(v >= x)[hills].mean()), 1) for x in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)})
    for text, on in (("July 14.5 or under", d.g.warm <= LINE), ("over", d.g.warm > LINE)):
        k = d.known & d.england & on & (d.row >= 0)
        tied = k & (tight >= 0.5)
        for name, q in (("every square", k), ("tight on half or more", tied)):
            print(f"England, {text}, {name}, {q.sum()} read squares: of ground over 0.1 m, share over 0.3, 0.4, 0.5 m, mapped", [round(float(d.cut[x][q].sum() / d.cut[0.1][q].sum()), 2) for x in (0.3, 0.4, 0.5)], f"({100 * d.cut[0.1][q].mean():.0f} % over 0.1 m)")
            for n, v in peats.items():
                any_ = g.share(v >= 0.1)
                print(f"    {n}: {[round(float(g.share(v >= x)[q].sum() / any_[q].sum()), 2) for x in (0.3, 0.4, 0.5)]} ({100 * any_[q].mean():.0f} %); over 0.5 m, " + lr.ranged(d, lambda i, v=v, q=q, any_=any_: g.share(v >= 0.5)[i[q[i]]].sum() / any_[i[q[i]]].sum(), 2))
        if tied.any():
            print("    mapped over 0.5 m, by redrawn blocks, tight on half or more:", lr.ranged(d, lambda i, q=tied: d.cut[0.5][i[q[i]]].sum() / d.cut[0.1][i[q[i]]].sum(), 2))


if __name__ == "__main__":
    {"grow": grow, "score": score, "thin": thin}[sys.argv[1]](*sys.argv[2:])
