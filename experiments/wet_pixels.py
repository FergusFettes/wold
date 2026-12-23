"""Wold's own wet ground with and without seepage, by 50 m pixel, against mapped fen off peat (seepage.yaml). Build squares.

uv run python experiments/wet_pixels.py STORE KINDS.npy LINES     two processes, some minutes; KINDS from scripts/cut_kinds.py"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from seepage import BLOCK, HAND, PEAT, PERMEABLE, RES, fens, ground, spread
from wet_ground import BOUNDS, ROOT, WET_M
from wet_ground_fetch import split
from wet_rules import CASES, look

from wold.sources import Raw
from wold.sources.ground import bgs625k
from wold.store import fetch

SHOWN = {"soil drains to the stream": "off", "held floodplain": "held floodplain", "hill peat": "hill peat", "held, hill peat, fen, sea": "all together"}


def count(corner, store: str, kinds: str, wet: dict):
    e, n = corner
    grid, z, flw, channel, t, slope, recharge, need = ground(corner, store)
    k, part = 10_000, split()
    squares = [f"{x}_{y}" for x in range(e // k, (e + BLOCK) // k) for y in range(n // k, (n + BLOCK) // k) if part.get(f"{x}_{y}") == "build"]
    on = np.zeros(z.shape, bool)
    for q in squares:
        x, y = (int(v) * k for v in q.split("_"))
        r0, c0 = int((grid.ymax - y - k) // RES), int((x - grid.xmin) // RES)
        on[r0 : r0 + k // RES, c0 : c0 + k // RES] = True
    on &= np.isfinite(z) & ~channel & (bgs625k(Raw.default(download=False), grid)["superficial_class"] != PEAT)
    r0, c0 = int((1_230_000 - grid.ymax) // RES), int(grid.xmin // RES)
    kind = np.asarray(np.load(kinds, mmap_mode="r")[r0 : r0 + z.shape[0], c0 : c0 + z.shape[1]])
    r, c = np.divmod(np.arange(z.size).reshape(z.shape), z.shape[1])
    r, c = (r + r0) // (1000 // RES), (c + c0) // (1000 // RES)
    on &= (kind > 0) & (kind < 255)
    kind = np.minimum(kind, 7)
    seep = spread(flw, t * slope * RES, np.where(t >= PERMEABLE, recharge, 0), need, channel)
    rules = {name: v[r, c, kind] for name, v in wet.items()}
    rules |= {"seepage": seep} | {f"{name} + seepage": v | seep for name, v in rules.items()}
    hand = np.clip(flw.hand(channel, np.nan_to_num(z).astype("float32")), 0, 1e6)
    seen = {"land": on} | {q: v & on for q, v in fens(grid, squares).items()}
    return {name: np.r_[v.sum(), [(v & w).sum() for w in rules.values()], np.histogram(hand[v], HAND)[0]].astype(float) for name, v in seen.items()}, list(rules)


def main(store: str, kinds: str, lines: str) -> None:
    f, d = fetch(BOUNDS, "open", store).fields, np.load(ROOT / "checks/data/wet_ground_build.npz")["dealt"]
    at = np.argwhere(d & np.isfinite(f["pr"].sum(-1)) & (f["site_fraction[class]"][..., 1:].sum(-1) > 0))  # all finite, and not all water
    wet = {}
    for case, name in SHOWN.items():
        layer = np.zeros((1230, 660, 8), bool)
        layer[tuple(at.T)] = look(store, lines, at, *CASES[case])[1] < WET_M
        wet[name] = layer
    corners = sorted({(int(q.split("_")[0]) * 10_000 // BLOCK * BLOCK, int(q.split("_")[1]) * 10_000 // BLOCK * BLOCK) for q, v in split().items() if v == "build"})
    total = {}
    with ProcessPoolExecutor(2) as pool:
        for got, names in pool.map(partial(count, store=store, kinds=kinds, wet=wet), corners):
            for name, v in got.items():
                total[name] = total.get(name, 0) + v
    np.savez(ROOT / "out/probe/wet-pixels.npz", names=names, **total)
    total["all fen"] = total["fen"] + total["flush"] + total["reed"]
    land, m = total["land"], 1 + len(names)
    share = lambda v, a: np.interp(a, np.r_[0, np.cumsum(land[m:])] / land[0], np.r_[0, np.cumsum(v[m:])] / v[0]) / a  # noqa: E731
    print(f"{'':32s}{'land wet':>9s}   share of all fen on it   lift, and of the lowest ground of the same area: " + ", ".join(k for k in total if k != "land"))
    for i, name in enumerate(names, 1):
        a = land[i] / land[0]
        print(f"{name:32s}{a:9.1%}{total['all fen'][i] / total['all fen'][0]:13.0%}{'':14s}" + " | ".join(f"{v[i] / v[0] / a:.2f} {share(v, a):.2f}" for k, v in total.items() if k != "land"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
