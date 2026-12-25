"""Burns or ditches on northern low ground (burns_low.yaml). No peat map and no bog run is read.

uv run python experiments/burns_low.py draw PIECES.npz WAYS-SQUARES.npz DIR     40 squares as pictures, three numbered spots in each; WOLD_RAW_PATH set; a minute
uv run python experiments/burns_low.py share PIECES.npz WAYS-SQUARES.npz [EYE.csv]     the share that is cut
uv run python experiments/burns_low.py fields PIECES.npz WAYS-SQUARES.npz LINES DIR     the way without ditches"""

import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from burns import CREDIT, FAR, NORTH_KM, SPOTS
from burns_old import course, steady
from scipy.spatial import cKDTree

from wold.grid import Grid
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

SQUARES, EACH, SEED, DRAWS = 40, 3, 0, 1000
RULE = 10.0, 0.6, 3.0
WIDE = (10.0, 20.0, 30.0), (0.3, 0.4, 0.5, 0.6), (3.0, 6.0, 90.0)


class Map:
    def __init__(self, pieces: str, ways: str):
        self.z, self.w = dict(np.load(pieces)), dict(np.load(ways))
        self.at = self.w["at"]
        self.low = ~self.w["upland"] & (1230 - self.at[:, 0] > NORTH_KM)
        p, self.which = self.z["at"], self.z["which"]
        self.turned = {}
        n = np.bincount(self.which, minlength=len(self.z["long"]))
        self.metres = (self.z["long"] / np.maximum(n, 1))[self.which]
        key = np.floor((BRITAIN[3] - p[:, 1]) / 1000).astype(int) * 660 + np.floor(p[:, 0] / 1000).astype(int)
        mine = self.at[self.low] @ [660, 1]
        order = np.argsort(mine)
        i = np.clip(np.searchsorted(mine[order], key), 0, len(mine) - 1)
        self.square = np.where(mine[order][i] == key, order[i], -1)  # of each point, its place among the low squares
        self.small = (self.square >= 0) & ~self.z["on_lines"][self.which]

    def cut(self, turn: float, share: float, g: float) -> np.ndarray:
        if turn not in self.turned:
            self.turned[turn] = steady(self.z["at"], self.which, len(self.z["long"]), turn)
        s = self.turned[turn]
        return np.where(np.isnan(s), self.z["straight"] > 0.98, s > share) & (self.z["slope"] < g)


def spots(m: Map) -> tuple[np.ndarray, np.ndarray]:
    """The squares drawn, by length of small stream, and the points in each: (squares,), (squares, EACH)."""
    rng, total = np.random.default_rng(SEED), np.bincount(m.square[m.small], m.metres[m.small], m.low.sum())
    enough = total > 300
    chosen = rng.choice(len(total), SQUARES, replace=False, p=total * enough / (total * enough).sum())
    return chosen, np.stack([rng.choice(np.flatnonzero(m.small & (m.square == k)), EACH, replace=False) for k in chosen])


def draw(pieces: str, ways: str, folder: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m, raw = Map(pieces, ways), Raw.default(download=False)
    chosen, points = spots(m)
    p, here = m.z["at"], m.at[m.low]
    for sheet in range(0, SQUARES, 4):
        fig, axes = plt.subplots(2, 2, figsize=(14, 14))
        for ax, k in zip(axes.ravel(), range(sheet, min(sheet + 4, SQUARES)), strict=False):
            r, c = here[chosen[k]]
            west, top = c * 1000 - 500, BRITAIN[3] - r * 1000 + 500
            z = os_terrain50(raw, Grid("EPSG:27700", 50.0, west, top - 2000, west + 2000, top))
            x = np.arange(40) * 50 + 25
            ax.contour(x, 2000 - x, z, levels=np.arange(0, 400, 5), colors="0.75", linewidths=0.7)
            near = np.flatnonzero((p[:, 0] > west) & (p[:, 0] < west + 2000) & (p[:, 1] > top - 2000) & (p[:, 1] < top))
            q = p[near] - [west, top - 2000]
            joined = np.diff(m.which[near], append=-1) != 0
            q[joined] = np.nan
            ax.plot(*q.T, color="tab:blue", lw=1.4)
            shore = m.z["shore"]
            s = shore[(shore[:, 0] > west) & (shore[:, 0] < west + 2000) & (shore[:, 1] > top - 2000) & (shore[:, 1] < top)] - [west, top - 2000]
            ax.plot(*s.T, ",", color="teal")
            for j, i in enumerate(points[k]):
                piece = p[m.which == m.which[i]] - [west, top - 2000]
                ax.plot(*piece.T, color="tab:red", lw=2.6, alpha=0.6)
                ax.annotate("abc"[j], p[i] - [west, top - 2000], xytext=(7, 7), textcoords="offset points", fontsize=15, color="darkred", weight="bold")
                ax.plot(*(p[i] - [west, top - 2000]), "o", color="darkred", ms=6)
            ax.set(title=f"{k}", xlim=(0, 2000), ylim=(0, 2000), xticks=[], yticks=[], aspect="equal")
        fig.tight_layout()
        fig.savefig(Path(folder) / f"sheet-{sheet // 4:02d}.png", dpi=75)
        plt.close(fig)
    print(f"{m.low.sum()} squares, {m.metres[m.small].sum() / 1000:,.0f} km of small stream; {SQUARES} drawn")


def again(blocks: np.ndarray, sums: np.ndarray, tell) -> np.ndarray:
    """5 and 95 % of `tell` of the sums, whole blocks drawn again."""
    rng, (_, b) = np.random.default_rng(SEED), np.unique(blocks, return_inverse=True)
    by = np.stack([np.bincount(b, s) for s in sums], 1)
    return np.nanpercentile([tell(by[rng.integers(len(by), size=len(by))].sum(0)) for _ in range(DRAWS)], [5, 95])


def share(pieces: str, ways: str, eye: str | None = None) -> None:
    m = Map(pieces, ways)
    cut = m.cut(*RULE)
    L, named, mid = m.z["long"], m.z["named"], m.z["mid"]
    inside = np.bincount(m.which[m.small], m.metres[m.small], len(L))  # metres of each piece in the squares, off the river lines
    block = (mid[:, 0] // 50_000 * 100 + mid[:, 1] // 50_000).astype(int)
    print("by names, km: cut {:.0f}, natural {:.0f}, no name {:.0f}".format(*(inside[named == k].sum() / 1000 for k in (1, 0, -1))))
    ground = (mid[:, 1] > NORTH_KM * 1000) & (m.z["high"] <= 200)
    sums = [L * (ground & (named == 1) & cut), L * (ground & (named == 1)), L * (ground & (named == 0) & cut), L * (ground & (named == 0)), inside * cut, inside]
    mended = lambda s: (s[4] / s[5] - s[2] / s[3]) / (s[0] / s[1] - s[2] / s[3])  # noqa: E731
    t = [s.sum() for s in sums]
    print(f"rule calls {t[4] / t[5]:.3f} of the length cut; on named low ground of the north {t[0] / t[1]:.2f} of {t[1] / 1000:.0f} km of drains, {t[2] / t[3]:.3f} of {t[3] / 1000:,.0f} km of streams")
    print(f"mended {mended(t):.3f}, 5 to 95 %", np.round(again(block, np.array(sums), mended), 3))
    if eye:
        _, points = spots(m)
        said = np.array([[row[1], row[2], row[3]] for row in csv.reader(open(eye)) if row and row[0].isdigit()])
        rule = cut[m.which[points]]
        for name, one in (("unsure as burn", said == "c"), ("unsure as cut", said != "b")):
            rng = np.random.default_rng(SEED)
            r = [one[rng.integers(SQUARES, size=SQUARES)].mean() for _ in range(DRAWS)]
            print(f"eye, {name}: cut {one.mean():.3f}, 5 to 95 %", np.round(np.percentile(r, [5, 95]), 3), f"; the rule calls {rule[one].mean():.2f} of those cut, {rule[~one].mean():.2f} of the rest")
        print("spots: cut, burn, unsure", [(said == k).sum() for k in "cbu"])


def fields(pieces: str, ways: str, lines: str, folder: str) -> None:
    m = Map(pieces, ways)
    z, on, shore = m.z, m.z["on_lines"], np.concatenate([course(lines), m.z["shore"]])
    half = (z["mid"][:, 0] // 50_000 + z["mid"][:, 1] // 50_000).astype(int) % 2 == 0
    of = lambda cut, k: z["long"][cut & half & (z["named"] == k)].sum() / z["long"][half & (z["named"] == k)].sum()  # noqa: E731
    got = sorted((of(c, 0), of(c, 1), way) for way in itertools.product(*WIDE) for c in [m.cut(*way)])
    lost, found, wide = next(g for g in got if g[1] >= 0.9)
    print(f"wide rule {wide}: {found:.2f} of named drains, {lost:.2f} of named streams")
    at = m.at[m.low]
    k = (np.arange(SPOTS) + 0.5) * 1000 / SPOTS
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    ground = np.stack([(at[:, 1, None] * 1000 + dx).ravel(), (BRITAIN[3] - at[:, 0, None] * 1000 - dy).ravel()], 1)
    p, near = z["at"], z["at"][:, 1] > (NORTH_KM - 10) * 1000
    out = {k: m.w[k] for k in ("square", "at", "lines", "mapped", "upland")} | {"low_north": m.low}
    for name, way in (("undug", RULE), ("undug_wide", wide)):
        tree = cKDTree(np.concatenate([shore, p[near & ~(m.cut(*way) & ~on)[m.which]]]), balanced_tree=False, compact_nodes=False)
        full = np.full(len(m.low), np.nan, "f4")
        full[m.low] = np.minimum(tree.query(ground, distance_upper_bound=FAR, workers=2)[0], FAR).reshape(len(at), -1).mean(1)
        out[name] = full
    about = {"what": f"mean way to a channel, m; undug and undug_wide are without cut ditches, by the rules {RULE} and {wide} of burns_old.py, on the squares low_north and nan elsewhere", "credit": CREDIT}
    to = Path(folder) / f"ways-undug-{hashlib.sha256(b''.join(v.tobytes() for v in out.values())).hexdigest()[:8]}.npz"
    np.savez_compressed(to, **out, about=json.dumps(about))
    print(to, m.low.sum(), "squares, middle:", " ".join(f"{k} {np.median(out[k][m.low]):.0f}" for k in ("lines", "mapped", "undug", "undug_wide")))


if __name__ == "__main__":
    {"draw": draw, "share": share, "fields": fields}[sys.argv[1]](*sys.argv[2:])
