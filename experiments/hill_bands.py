"""Real squares picked by height to stand for a hill block of 4 km (hill_bands.yaml).

uv run python experiments/hill_bands.py STORE PEAT [OUT.npz]     with OUT, also the squares of three even bands, the middle one of each"""

import itertools
import sys
from pathlib import Path

import numpy as np

from wold.history.peat import BOG_M
from wold.store import fetch, load_manifest

BRITAIN, EVERY, RANGE_M, LOW_M = (0, 0, 660_000, 1_230_000), 4, 300, 200
AGES = (0, 6000)


def groups(z: np.ndarray, k: int, cut: str) -> list[np.ndarray]:
    """Squares in order of height, in `k` groups."""
    o = np.argsort(z, kind="stable")
    k = min(k, len(o))
    if cut == "even":
        return np.array_split(o, k)
    ways = ([0, *w, len(o)] for w in itertools.combinations(range(1, len(o)), k - 1))
    best = min(ways, key=lambda w: sum(((z[o[a:b]] - z[o[a:b]].mean()) ** 2).sum() for a, b in itertools.pairwise(w)))
    return [o[a:b] for a, b in itertools.pairwise(best)]


def pick(g: np.ndarray, how: str, like: np.ndarray, number: int) -> int:
    if how == "middle":
        return g[(len(g) - 1) // 2]
    if how == "lot":
        return np.random.default_rng([7, number, len(g)]).choice(g)
    return g[((like[g] - like[g].mean(0)) ** 2).sum(-1).argmin()]


def apart(z: np.ndarray, at: list[int], share: list[float]) -> float:
    """Mean distance, m, between the heights of all squares and of the stand-ins, each in order."""
    grid = np.sort(z)
    steps = np.sort(np.concatenate([grid, z[at]]))
    all_, few = (np.searchsorted(grid, steps[:-1], "right") / len(z), np.array([sum(s for a, s in zip(at, share, strict=True) if z[a] <= x) for x in steps[:-1]]))
    return float((np.abs(all_ - few) * np.diff(steps)).sum())


def main(store: str, peat: str, out: str | None = None) -> None:
    f = fetch(BRITAIN, "open", store).fields
    names = [c["name"] for c in load_manifest(Path(store), "open")["classes"]]
    land = (np.nan_to_num(f["land_fraction"]) >= 0.5) & np.isfinite(f["pr"]).all(-1)
    z, rain, slope, kinds = f["elevation"], f["pr"].sum(-1), f["slope"], np.nan_to_num(f["site_fraction[class]"])
    with np.load(peat) as q:
        bog = np.zeros((len(AGES), *land.shape))
        for i, t in enumerate(AGES):
            bog[i][tuple(q["at"].T)] = q["bog"][np.flatnonzero(q["age"] == t)[0], 0] / 100 >= BOG_M
    ny, nx = (n // EVERY for n in land.shape)
    blocks = []
    for n in range(ny * nx):
        s = (slice(n // nx * EVERY, n // nx * EVERY + EVERY), slice(n % nx * EVERY, n % nx * EVERY + EVERY))
        on = land[s].ravel()
        if on.any() and np.ptp(z[s].ravel()[on]) > RANGE_M:
            mid = EVERY * (EVERY // 2) + EVERY // 2
            r, c = np.nonzero(land[s])
            own = dict(at=np.c_[r + s[0].start, c + s[1].start], z=z[s].ravel()[on], rain=rain[s].ravel()[on], slope=slope[s].ravel()[on], kinds=kinds[s].reshape(-1, len(names))[on], bog=bog[(slice(None), *s)].reshape(len(AGES), -1)[:, on].T)
            blocks.append((n, own, int(on[:mid].sum()) if on[mid] else None))
    every = sum(land[EVERY // 2 :: EVERY, EVERY // 2 :: EVERY].ravel())
    sea = sum(b[2] is None for b in blocks)
    print(f"{len(blocks)} hill blocks, {sum(len(b[1]['z']) for b in blocks)} land squares; {every} blocks worked now. The middle square is sea in {sea} hill blocks, so they are not worked at all")
    wide = {k: np.concatenate([b[1][k] for b in blocks]).std(0) for k in ("z", "rain", "slope")}

    arms = [("middle square alone", None, None, 1)] + [(f"{k} bands, {c}, {h}", c, h, k) for k in (2, 3) for c in ("even", "natural") for h in ("middle", "typical", "lot")]
    true = {k: np.concatenate([b[1][k] for b in blocks]) for k in ("bog", "kinds")}
    print("true shares: bog today and 6,000 years ago " + " ".join(f"{100 * v:.1f}" for v in true["bog"].mean(0)) + " %; " + ", ".join(f"{n} {100 * v:.1f}" for n, v in zip(names, true["kinds"].mean(0), strict=True)))
    print(f"{'':32} height m  low lost  bog: miss a block, lean now, lean 6,000 | lean of each kind, % of itself")
    for label, c, how, k in arms:
        rows, area, cells = [], [], 0
        for n, b, mid in blocks:
            if c is None:
                if mid is None:
                    continue
                at, share = [mid], [1.0]
            else:
                like = np.c_[b["z"] / wide["z"], b["rain"] / wide["rain"], b["slope"] / wide["slope"], b["kinds"] * 3]
                g = groups(b["z"], k, c)
                at, share = [pick(v, how, like, n) for v in g], [len(v) / len(b["z"]) for v in g]
            cells += len(at)
            few = {q: np.average(b[q][at], axis=0, weights=share) for q in ("bog", "kinds")}
            low = b["z"].min() < LOW_M
            rows.append([apart(b["z"], at, share), low, low and b["z"][at].min() >= LOW_M, *(few["bog"] - b["bog"].mean(0)), *(few["kinds"] - b["kinds"].mean(0))])
            area.append(len(b["z"]))
        r, w = np.array(rows, float), np.array(area) / sum(area)
        lean = (r[:, 3:] * w[:, None]).sum(0) * 100
        kind = lean[2:] / (true["kinds"].mean(0) * 100) * 100
        print(f"{label:32} {(r[:, 0] * w).sum():7.0f}  {r[:, 2].sum() / r[:, 1].sum():7.0%}  {(abs(r[:, 3]) * w).sum() * 100:8.1f} {lean[0]:+8.1f} {lean[1]:+8.1f}       | " + " ".join(f"{n[:6]} {v:+.0f}" for n, v in zip(names, kind, strict=True)) + f" | {cells} cells, {(every - len(blocks) + sea + cells) / every:.2f} times")
    if out:
        rows = [(n // nx, n % nx, i, *b["at"][pick(v, "middle", v, n)], len(v) / len(b["z"]), len(b["z"])) for n, b, _ in blocks for i, v in enumerate(groups(b["z"], 3, "even"))]
        v = np.array(rows)
        np.savez_compressed(out, block=v[:, :2].astype(int), band=v[:, 2].astype(int), square=v[:, 3:5].astype(int), share=v[:, 5], land_squares=v[:, 6].astype(int))
        print(f"{len(v)} squares written")


if __name__ == "__main__":
    main(*sys.argv[1:])
