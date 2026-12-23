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


def land_of(z, kind, channel, peat):
    """Ground that can be judged: not water, not missing, not a stream, not on mapped peat. `kind` is wold's habitat, 0 for water and 255 for none."""
    return np.isfinite(z) & (kind > 0) & (kind < 255) & ~channel & ~peat


def tally(on, rules, truth, hand) -> dict:
    """For the land and for each true kind of wet ground on it: pixels, pixels each rule wets, and a histogram of height over the stream."""
    return {name: np.r_[v.sum(), [(v & w).sum() for w in rules.values()], np.histogram(np.clip(hand[v], HAND[0], HAND[-1]), HAND)[0]].astype(float)
            for name, v in ({"land": on} | {k: v & on for k, v in truth.items()}).items()}


def lift(total: dict, kind: str, i: int, n: int) -> tuple[float, float]:
    """Of `n` rules, how many times better rule `i` finds a kind than wet land dealt at random; and the same for the lowest ground of its area."""
    land, v = total["land"], total[kind]
    a = land[1 + i] / land[0]
    low = np.interp(a, np.r_[0, np.cumsum(land[1 + n :])] / land[0], np.r_[0, np.cumsum(v[1 + n :])] / v[0])
    return v[1 + i] / v[0] / a, low / a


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
    r0, c0 = int((1_230_000 - grid.ymax) // RES), int(grid.xmin // RES)
    kind = np.asarray(np.load(kinds, mmap_mode="r")[r0 : r0 + z.shape[0], c0 : c0 + z.shape[1]])
    r, c = np.divmod(np.arange(z.size).reshape(z.shape), z.shape[1])
    r, c = (r + r0) // (1000 // RES), (c + c0) // (1000 // RES)
    on &= land_of(z, kind, channel, bgs625k(Raw.default(download=False), grid)["superficial_class"] == PEAT)
    kind = np.minimum(kind, 7)
    seep = spread(flw, t * slope * RES, np.where(t >= PERMEABLE, recharge, 0), need, channel)
    rules = {name: v[r, c, kind] for name, v in wet.items()}
    rules |= {"seepage": seep} | {f"{name} + seepage": v | seep for name, v in rules.items()}
    hand = flw.hand(channel, np.nan_to_num(z).astype("float32"))
    return tally(on, rules, fens(grid, squares), hand), list(rules)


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
    kinds, n, land = [k for k in total if k != "land"], len(names), total["land"]
    print(f"{'':32s}{'land wet':>9s}   share of all fen on it   lift, and of the lowest ground of the same area: " + ", ".join(kinds))
    for i, name in enumerate(names):
        pairs = " | ".join("{:.2f} {:.2f}".format(*lift(total, k, i, n)) for k in kinds)
        print(f"{name:32s}{land[1 + i] / land[0]:9.1%}{total['all fen'][1 + i] / total['all fen'][0]:13.0%}{'':14s}{pairs}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
