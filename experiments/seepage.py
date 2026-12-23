"""Ground wetted by water that comes up at the foot of permeable slopes, against mapped fen (seepage.yaml).

uv run python experiments/seepage.py map STORE OUT.npz [T0]     build squares, two processes, some minutes; T0 m2 a day and over is permeable
uv run python experiments/seepage.py score STORE LINES OUT.npz"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numba as nb
import numpy as np
from wet_ground import BOUNDS, ROOT, SAMPLE, WET_M

from wold import habitat
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import bgs625k, transmissivity
from wold.sources.terrain import os_terrain50
from wold.store import fetch

RES, BLOCK, MARGIN, SEASON, DAYS = 50, 50_000, 10_000, slice(3, 9), 183
PERMEABLE = 20.0


@nb.njit(cache=True)
def surface(order, down, capacity, into, need, channel):
    """What comes up at each pixel and what reaches each over the ground, m3 a day; `order` runs downstream."""
    under, over, up = np.zeros(order.max() + 1 if order.size else 1), np.zeros(down.size), np.zeros(down.size)
    under = np.zeros(down.size)
    for i in order:
        under[i] += into[i]
        up[i] = max(under[i] - capacity[i], 0.0)
        over[i] += up[i]
        j = down[i]
        if j != i and not channel[i]:
            under[j] += under[i] - up[i]
            over[j] += max(over[i] - need[i], 0.0)
    return up, over


def block(corner, store: str, permeable: float):
    """Wet share of each 1 km square of a block, and the share where water comes up, for the block at `corner`."""
    e, n = corner
    raw, m = Raw.default(download=False), MARGIN
    grid = Grid("EPSG:27700", RES, max(e - m, 0), max(n - m, 0), min(e + BLOCK + m, 660_000), min(n + BLOCK + m, 1_230_000))
    z = os_terrain50(raw, grid)
    f = fetch(BOUNDS, "open", store).fields
    k = 1000 // RES
    rows = slice(int((1_230_000 - grid.ymax) // 1000), int((1_230_000 - grid.ymin) // 1000))
    cols = slice(int(grid.xmin // 1000), int(grid.xmax // 1000))
    fine = lambda v: np.nan_to_num(v[rows, cols]).repeat(k, 0).repeat(k, 1)  # noqa: E731
    pr, pet = f["pr"].astype(float), f["pet"].astype(float)
    recharge = fine(habitat.runoff(pr, pet)) / 365.25 / 1000 * RES**2
    need = np.maximum(fine((pet - pr)[..., SEASON].sum(-1)) / DAYS / 1000, 1e-6) * RES**2
    t = transmissivity(bgs625k(raw, grid))
    flw = habitat._flow(z, RES)
    slope = np.tan(np.radians(habitat.slope_deg(z, RES)[0]))
    channel = flw.upstream_area("km2") >= habitat.P["channel_min_km2"]
    flat = lambda v: np.nan_to_num(np.asarray(v, float)).ravel()  # noqa: E731
    up, over = surface(flw.idxs_seq[::-1] if flw.idxs_ds[flw.idxs_seq[0]] == flw.idxs_seq[0] else flw.idxs_seq, flw.idxs_ds, flat(t * slope * RES), flat(np.where(t >= permeable, recharge, 0)), flat(need), channel.ravel())
    land = np.isfinite(z) & ~channel
    wet = (over.reshape(z.shape) >= need) & land
    share = lambda v: v.reshape(z.shape[0] // k, k, -1, k).mean((1, 3))  # noqa: E731
    r0, c0 = int((grid.ymax - (e * 0 + min(n + BLOCK, 1_230_000))) // 1000), int((e - grid.xmin) // 1000)
    cut = np.s_[r0 : r0 + BLOCK // 1000, c0 : c0 + BLOCK // 1000]
    return corner, share(wet)[cut], share((up.reshape(z.shape) > 0) & land)[cut], share((t >= permeable) & np.isfinite(z))[cut]


def draw(store: str, out: str, permeable: str = str(PERMEABLE)) -> None:
    dealt = np.load(ROOT / "checks/data/wet_ground_build.npz")["dealt"]
    b = BLOCK // 1000
    corners = [(e, n) for e in range(0, 660_000, BLOCK) for n in range(0, 1_230_000, BLOCK) if dealt[max(1230 - n // 1000 - b, 0) : 1230 - n // 1000, e // 1000 : e // 1000 + b].any()]
    layers = [np.zeros((1230, 660), "float32") for _ in range(3)]
    with ProcessPoolExecutor(2) as pool:
        for (e, n), *got in pool.map(partial(block, store=store, permeable=float(permeable)), corners):
            top = max(1230 - n // 1000 - b, 0)
            for layer, v in zip(layers, got, strict=True):
                layer[top : top + v.shape[0], e // 1000 : e // 1000 + v.shape[1]] = v
    np.savez_compressed(out, **dict(zip(("wet", "up", "permeable"), (np.where(dealt, v, np.nan) for v in layers), strict=True)))


def score(store: str, lines: str, seen: str) -> None:
    from wet_rules import CASES, look

    d, f, s = np.load(ROOT / "checks/data/wet_ground_build.npz"), fetch(BOUNDS, "open", store).fields, np.load(seen)
    land = d["dealt"] & np.isfinite(f["pr"].sum(-1)) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.2)
    kinds = {"all": d["fen"] + d["flush"] + d["reed"], "lowland fen": d["fen"], "upland flush": d["flush"], "reedbed": d["reed"]}
    any_land, fens = np.random.default_rng(1).permutation(np.argwhere(land))[:SAMPLE], np.argwhere(land & (kinds["all"] > 1))
    print("squares with water coming up:", f"{(s['up'][land] > 0).mean():.0%} of all, {(s['up'][tuple(fens.T)] > 0).mean():.0%} of those with fen; permeable ground {s['permeable'][land].mean():.0%} and {s['permeable'][tuple(fens.T)].mean():.0%}")
    print(f"{'':34s}land wet   fen off peat caught, and by the lowest ground of the same area: " + ", ".join(kinds))
    now = {}
    for k, at in (("land", any_land), ("fens", fens)):
        now[k] = look(store, lines, at, *CASES["held, hill peat, fen, sea"])
    for name in ("seepage", "today", "today and seepage"):
        wet = {}
        for k, at in (("land", any_land), ("fens", fens)):
            share, deep, high, off = now[k]
            a = (share * (deep < WET_M)).sum(1) / 100 if "today" in name else 0.0
            b = s["wet"][tuple(at.T)] if "seepage" in name else 0.0
            wet[k] = np.minimum(100 * (a + b - a * b), share.sum(1))
        share, _, high, _ = now["land"]
        cost = wet["land"].sum() / share.sum()
        order = np.argsort(np.where(share > 0, high, np.inf), None)
        limit = high.ravel()[order][np.searchsorted(np.cumsum(share.ravel()[order]), cost * share.sum())]
        share, _, high, off = now["fens"]
        out = []
        for v in kinds.values():
            ha = np.minimum(v[tuple(fens.T)], share.sum(1))
            out.append(" ".join(f"{np.minimum(ha, w)[off].sum() / ha[off].sum():4.0%}" for w in (wet["fens"], (share * (high <= limit)).sum(1))))
        print(f"{name:34s}{cost:7.1%}   " + "  | ".join(out))


if __name__ == "__main__":
    {"map": draw, "score": score}[sys.argv[1]](*sys.argv[2:])
