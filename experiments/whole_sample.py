"""The ground that whole Britains are grown on (whole_range.yaml): fifths dealt by how unsure the saved arms leave them, weighted so that the sample gives those arms' own answers, and tried on arms kept out of that.

WOLD_RAW_PATH set. uv run --with scikit-learn python experiments/whole_sample.py PREPARED.npz RIVALS OUT STORE COUNTRIES FOLDER TENTHS SAMPLE.npz"""

import sys
from pathlib import Path

import numpy as np
import two_floors

MANY = {"England": 700, "Wales": 650, "Scotland": 550}  # fifths
DATED, THIN = 2, 120  # fifths for each dated peat; the least in each class of slope of Dartmoor's climate
TAUGHT = ("R0-0.7", "R2-0.7-side-6", "U2-cores", "U3-cores", "U3", "R2-0.2", "R2-2.4")
TRIED = ("R0-0.4", "R0-1.2", "R2-0.1", "R2-0.4", "R2-1.2", "R2-4.8", "R2-0.7-cores", "R2-0.4-side-6", "R1-0.7", "U1", "R2-0.7-seed-1")
CLASSES = ((0, 3), (3, 5), (5, 7), (7, 10))
MEAN, WET = (4, 8, 12), 700


def calibrated(d, x, total):
    """Weights nearest to `d` under which the sample's sums of `x` are `total`, and none under a fifth of its own."""
    w = d.copy()
    for _ in range(60):
        scale = np.maximum(np.abs(total), 1e-9)
        lam = np.linalg.lstsq((x * w[:, None]).T @ x / scale[:, None] / scale, (total - w @ x) / scale, rcond=1e-8)[0]
        w = np.maximum(w * (1 + x / scale @ lam), 0.2 * d)
    return w


def setting(ground, rivals, out, store, countries, tenths):
    """Judge, prepared ground, and for each judged square its row there, half of the lot, and mean slope."""
    ld, s = two_floors.deep(rivals, out, store, countries)
    g, n = two_floors.own(ground, s)
    block = np.unique(s.g.at[:, 0] // 50 * 1000 + s.g.at[:, 1] // 50, return_inverse=True)[1]
    rng, half = np.random.default_rng(901), np.zeros(block.max() + 1, int)
    main = np.array([np.bincount(np.select([s.england, s.wales], [0, 1], 2)[block == b], minlength=3).argmax() for b in range(block.max() + 1)])
    wealth = np.bincount(block, s.deep * s.known)
    for c in range(3):  # within a nation, neighbours in mapped deep peat are parted by a coin, so that each half has peat to be judged by
        q = np.flatnonzero(main == c)
        q = q[np.argsort(-wealth[q])]
        for a in range(0, len(q), 2):
            half[q[a : a + 2]] = rng.permutation(2)[: len(q[a : a + 2])]
    t = np.load(tenths)["slope"][s.g.at[:, 0], s.g.at[:, 1]].astype(float).mean(1)
    return ld, s, g, n, block, half, t


def main(ground, rivals, out, store, countries, folder, tenths, save):
    ld, s, g, n, block, half, t = setting(ground, rivals, out, store, countries, tenths)
    rng = np.random.default_rng(902)
    arm = {k: dict(np.load(Path(folder) / f"reading-{k}.npz")) for k in (*TAUGHT, *TRIED)}
    cut = np.where(s.scots, 0.5, 0.4)[:, None]
    deep = {k: (z["deep"][n] >= cut) for k, z in arm.items()}
    spare, there, on = (g["pr"] - g["sun"])[n].sum(1), g["there"][n], s.known
    nation = np.select([s.england, s.wales], [0, 1], 2)
    steep = np.where(np.isfinite(t), np.digitize(t, MEAN), -1)
    every = np.stack([deep[k] for k in TAUGHT])
    unsure = np.sqrt((every.mean(0) * (1 - every.mean(0)) + 0.03) * np.where(spare > 100, 1, 0.25)[:, None])
    rows, first = [], []
    for c, many in enumerate(MANY.values()):
        q = np.argwhere(there & (on & (nation == c))[:, None])
        size = unsure[q[:, 0], q[:, 1]] * s.free[q[:, 0]]
        p = np.minimum(many * size / size.sum(), 1)
        for _ in range(30):
            p = np.minimum(p * np.where(p < 1, (many - (p >= 1).sum()) / p[p < 1].sum(), 1), 1)
        o = np.lexsort((rng.random(len(q)), spare[q[:, 0]] // 100, half[block[q[:, 0]]]))
        q, p = q[o], p[o]
        hit = np.diff(np.floor(np.r_[0, np.cumsum(p)] + rng.random())) > 0
        rows.append(q[hit])
        first.append(1 / p[hit])
    rows, first = np.concatenate(rows), np.concatenate(first)
    r, k = rows.T
    weight = np.zeros(len(r))
    # what the weights must give back: ground, and deep bog of the taught arms, by nation and half, and by slope in wet Scotland
    for c in range(3):
        groups = [half[block] == h for h in (0, 1)]
        for h in groups:
            q = np.flatnonzero((nation[r] == c) & h[r])
            x = [np.ones((len(s.m), 5)) * there] + [deep[v] * there for v in TAUGHT] + [deep[v] * there * s.deep[:, None] for v in TAUGHT[:4]]
            if c == 2:
                x += [v * (steep == j)[:, None] * (spare >= WET)[:, None] for j in (1, 3) for v in (there * 1.0, deep["U3-cores"] * there, deep["R2-0.7-side-6"] * there)]
            x = np.stack([v * s.free[:, None] / 5 for v in x], -1)
            weight[q] = calibrated(first[q], x[r[q], k[q]], x[on & (nation == c) & h].sum((0, 1)))
    share = weight * s.free[r] / 5

    def amount(z, c, sample=True, h=None):
        q = on & (nation == c) & (True if h is None else half[block] == h)
        return 100 * ((share * z[r, k])[q[r]].sum() if sample else (z.mean(1) * s.free)[q].sum()) / q.sum()

    print(f"{len(r):,} fifths on {len(np.unique(r)):,} squares, of {there[on].sum():,}; blocks in each half {np.bincount(half).tolist()}")
    for c, name in enumerate(MANY):
        print(f"{name}: effective fifths {share[nation[r] == c].sum() ** 2 / (share[nation[r] == c] ** 2).sum():.0f}; mapped deep in the halves {[round(100 * s.deep[on & (nation == c) & (half[block] == h)].mean(), 1) for h in (0, 1)]}; sample less the whole, by arm kept out (its own amount): " + ", ".join(f"{v} {amount(deep[v], c) - amount(deep[v], c, False):+.2f} ({amount(deep[v], c, False):.1f})" for v in TRIED))
        miss = np.array([amount(deep[v], c) - amount(deep[v], c, False) for v in TRIED])
        both = np.array([[amount(deep[v], c, True, h) - amount(deep[v], c, False, h) for v in TRIED] for h in (0, 1)])
        print(f"  root mean square {np.sqrt((miss**2).mean()):.2f}, in the halves {np.sqrt((both**2).mean(1)).round(2).tolist()}")

    near = g["near"]  # dated peats: the fifths that are first to bog in the taught arms
    rank = np.stack([arm[v]["start"] for v in TAUGHT]).mean(0) * g["there"]
    dated = []
    for j in range(len(near)):
        q = near[j][near[j] >= 0]
        f = np.argwhere(g["there"][q])
        o = np.argsort(-rank[q[f[:, 0]], f[:, 1]])[:DATED]
        dated += [(j, q[a], b) for a, b in f[o]]
    dated = np.array(dated)
    has, age = (near >= 0).any(1), g["near_age"]
    for v in (*TAUGHT, *TRIED):
        z = arm[v]["start"]
        whole = (np.where(near[..., None] >= 0, z[np.maximum(near, 0)], 0) > age[:, None, None]).any((1, 2))[has].mean()
        few = np.zeros(len(near), bool)
        np.logical_or.at(few, dated[:, 0], z[dated[:, 1], dated[:, 2]] > age[dated[:, 0]])
        print(f"dates, {v}: {100 * whole:.0f} % of all fifths, {100 * few[has].mean():.0f} by {DATED}")

    P, Y, deg = (g["pr"] - g["sun"]).sum(1), g["tas"].mean(1), np.degrees(np.arctan(g["slope"]))
    ok = (g["sampled"] & (P > 900) & (P < 1700) & (Y > 7) & (Y < 9))[:, None] & g["there"]
    thin = []
    for a, b in CLASSES:
        q = np.argwhere(ok & (deg >= a) & (deg < b))
        q = q[rng.permutation(len(q))]
        thin += list(map(tuple, q[:THIN]))
    print("thinning: fifths by class", [int(((deg[tuple(np.array(thin).T)] >= a) & (deg[tuple(np.array(thin).T)] < b)).sum()) for a, b in CLASSES])
    at, back = np.unique(np.concatenate([np.stack([n[r], k], 1), dated[:, 1:], np.array(thin)]), axis=0, return_inverse=True)
    one, two = len(r), len(r) + len(dated)
    np.savez_compressed(save, at=at, national=back[:one], square=r, share=share, dated=back[one:two], place=dated[:, 0], thin=back[two:], half=half[block], block=block, steep=steep, block_half=half)
    print(f"{len(at):,} fifths to grow for each Britain")


if __name__ == "__main__":
    main(*sys.argv[1:])
