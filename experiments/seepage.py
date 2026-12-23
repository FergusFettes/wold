"""Ground wetted by water that comes up at the foot of permeable slopes, against mapped fen (seepage.yaml).

uv run python experiments/seepage.py map STORE OUT.npz [T0]     build squares, two processes, some minutes; T0 m2 a day and over is permeable
uv run python experiments/seepage.py score STORE LINES OUT.npz
uv run python experiments/seepage.py pixels STORE     lift by 50 m pixel, two processes, some minutes"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numba as nb
import numpy as np
from rasterio.features import rasterize
from rasterio.transform import from_origin
from wet_ground import BOUNDS, ROOT, SAMPLE, WET_M
from wet_ground_fetch import KINDS, RAW, split

from wold import habitat
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import bgs625k, transmissivity
from wold.sources.terrain import os_terrain50
from wold.store import fetch

RES, BLOCK, MARGIN, SEASON, DAYS = 50, 50_000, 10_000, slice(3, 9), 183
PERMEABLE, PEAT = 20.0, 6
STEPS = np.array([0, 0.5, 2, 5, 10, np.inf])  # m over the stream
HAND = np.r_[np.arange(0, 20, 0.05), np.inf]


@nb.njit(cache=True)
def surface(order, down, capacity, into, need, channel):
    """What comes up at each pixel and what reaches each over the ground, m3 a day; `order` runs downstream."""
    under, over, up = np.zeros(down.size), np.zeros(down.size), np.zeros(down.size)
    for i in order:
        under[i] += into[i]
        up[i] = max(under[i] - capacity[i], 0.0)
        over[i] += up[i]
        j = down[i]
        if j != i and not channel[i]:
            under[j] += under[i] - up[i]
            over[j] += max(over[i] - need[i], 0.0)
    return up, over


def ground(corner, store: str):
    """Of a block and its margin: grid, height, flow paths, streams, transmissivity, slope, and by pixel, m3 a day, recharge and what a wet pixel loses in summer."""
    e, n = corner
    raw, m = Raw.default(download=False), MARGIN
    grid = Grid("EPSG:27700", RES, max(e - m, 0), max(n - m, 0), min(e + BLOCK + m, 660_000), min(n + BLOCK + m, 1_230_000))
    z, k = os_terrain50(raw, grid), 1000 // RES
    f = fetch(BOUNDS, "open", store).fields
    here = np.s_[int((1_230_000 - grid.ymax) // 1000) : int((1_230_000 - grid.ymin) // 1000), int(grid.xmin // 1000) : int(grid.xmax // 1000)]
    fine = lambda v: np.nan_to_num(v[here]).repeat(k, 0).repeat(k, 1)  # noqa: E731
    pr, pet = f["pr"].astype(float), f["pet"].astype(float)
    recharge = fine(habitat.runoff(pr, pet)) / 365.25 / 1000 * RES**2
    need = np.maximum(fine((pet - pr)[..., SEASON].sum(-1)) / DAYS / 1000, 1e-6) * RES**2
    flw = habitat._flow(z, RES)
    return grid, z, flw, flw.upstream_area("km2") >= habitat.P["channel_min_km2"], transmissivity(bgs625k(raw, grid)), np.tan(np.radians(habitat.slope_deg(z, RES)[0])), recharge, need


def spread(flw, capacity, into, need, channel):
    """Which pixels water that comes up keeps wet through summer."""
    order = flw.idxs_seq[::-1]  # downstream
    flat = lambda v: np.nan_to_num(np.asarray(v, float)).ravel()  # noqa: E731
    return (surface(order, flw.idxs_ds, flat(capacity), flat(into), flat(need), channel.ravel())[1].reshape(need.shape) >= need) & ~channel


def block(corner, store: str, permeable: float):
    """Of each 1 km square of a block, the share kept wet and the share that is permeable."""
    (e, n), k = corner, 1000 // RES
    grid, z, flw, channel, t, slope, recharge, need = ground(corner, store)
    wet = spread(flw, t * slope * RES, np.where(t >= permeable, recharge, 0), need, channel) & np.isfinite(z)
    share = lambda v: v.reshape(z.shape[0] // k, k, -1, k).mean((1, 3))  # noqa: E731
    r0, c0 = int((grid.ymax - min(n + BLOCK, 1_230_000)) // 1000), int((e - grid.xmin) // 1000)
    cut = np.s_[r0 : r0 + BLOCK // 1000, c0 : c0 + BLOCK // 1000]
    return corner, share(wet)[cut], share((t >= permeable) & np.isfinite(z))[cut]


def fens(grid: Grid, squares) -> dict[str, np.ndarray]:
    """Pixels whose middle lies in mapped fen, by kind, for the 10 km squares given."""
    out = {k: np.zeros(grid.shape, bool) for k in ("fen", "flush", "reed")}
    for square in squares:
        shapes = {k: [] for k in out}
        for g in json.loads((RAW / f"{square}.geojson").read_text())["features"]:
            for k in out:
                if g["geometry"] is not None and KINDS[k].lower() in g["properties"]["MainHabs"].lower():
                    shapes[k].append(g["geometry"])
        for k, v in shapes.items():
            if v:
                out[k] |= rasterize(v, grid.shape, transform=from_origin(grid.xmin, grid.ymax, RES, RES)).astype(bool)
    return out


def count(corner, store: str):
    """For one block, pixels of build land off peat and of each kind of fen, by rule: all, wet by the rule, and by height over the stream."""
    e, n = corner
    grid, z, flw, channel, t, slope, recharge, need = ground(corner, store)
    part, k = split(), 10_000
    squares = [f"{x}_{y}" for x in range(e // k, (e + BLOCK) // k) for y in range(n // k, (n + BLOCK) // k) if part.get(f"{x}_{y}") == "build"]
    on = np.zeros(z.shape, bool)
    for q in squares:
        x, y = (int(v) * k for v in q.split("_"))
        r0, c0 = int((grid.ymax - y - k) // RES), int((x - grid.xmin) // RES)
        on[r0 : r0 + k // RES, c0 : c0 + k // RES] = True
    on &= np.isfinite(z) & ~channel & (bgs625k(Raw.default(download=False), grid)["superficial_class"] != PEAT)
    kinds = {"land": on} | {k: v & on for k, v in fens(grid, squares).items()}
    hand = np.clip(flw.hand(channel.ravel().reshape(z.shape), np.nan_to_num(z).astype("float32")), 0, 1e6)
    rules = {"seepage": (t, np.where(t >= PERMEABLE, recharge, 0)), "without rock": (np.full(t.shape, PERMEABLE), recharge)}
    wet = {name: spread(flw, a * slope * RES, b, need, channel) for name, (a, b) in rules.items()}
    return {name: [v.sum(), *(int((v & w).sum()) for w in wet.values()), *np.histogram(hand[v], HAND)[0], *(q for w in wet.values() for q in np.histogram(hand[v & w], STEPS)[0])] for name, v in kinds.items()}


def pixels(store: str, most: str = "999") -> None:
    corners = sorted({(int(q.split("_")[0]) * 10_000 // BLOCK * BLOCK, int(q.split("_")[1]) * 10_000 // BLOCK * BLOCK) for q, v in split().items() if v == "build"})[-int(most) :]
    total = {}
    with ProcessPoolExecutor(2) as pool:
        for got in pool.map(partial(count, store=store), corners):
            for name, v in got.items():
                total[name] = total.get(name, 0) + np.array(v, float)
    np.savez(ROOT / "out/probe/seep-counts.npz", **total)
    total["all fen"] = total["fen"] + total["flush"] + total["reed"]
    land = total["land"]
    m = 2 + len(HAND)
    low = np.r_[0, np.cumsum(land[3:m])] / land[0]
    print(f"{'':14s}{'wet land':>9s}  lift, and by the lowest ground of the same area: " + ", ".join(k for k in total if k != "land"))
    for i, rule in enumerate(("seepage", "without rock"), 1):
        cost = land[i] / land[0]
        out = [f"{v[i] / v[0] / cost:.2f} {np.interp(cost, low, np.r_[0, np.cumsum(v[3:m])] / v[0]) / cost:.2f}" for name, v in total.items() if name != "land"]
        print(f"{rule:14s}{cost:9.1%}  " + " | ".join(out), f"  lowest ground: under {np.interp(cost, low, np.r_[HAND[:-1], 20]):.2f} m")
    print("at one height over the stream, m: " + "  ".join(f"{a:g}-{b:g}" for a, b in zip(STEPS, STEPS[1:], strict=False)))
    at = lambda v: np.add.reduceat(v[3:m], np.searchsorted(HAND, STEPS[:-1] - 1e-9))  # noqa: E731
    k = len(STEPS) - 1
    for i, rule in enumerate(("seepage", "without rock")):
        w = np.s_[m + i * k : m + (i + 1) * k]
        for name, v in total.items():
            print(f"  {rule:13s}{name:9s}", " ".join(f"{a:.1%}" for a in v[w] / at(v)) if name == "land" else "lift " + " ".join(f"{a:.2f}" for a in v[w] / at(v) / (land[w] / at(land))) + f"  of {at(v).astype(int)}")
    print("pixels", {k: int(v[0]) for k, v in total.items()})


def draw(store: str, out: str, permeable: str = str(PERMEABLE)) -> None:
    dealt = np.load(ROOT / "checks/data/wet_ground_build.npz")["dealt"]
    b = BLOCK // 1000
    corners = [(e, n) for e in range(0, 660_000, BLOCK) for n in range(0, 1_230_000, BLOCK) if dealt[max(1230 - n // 1000 - b, 0) : 1230 - n // 1000, e // 1000 : e // 1000 + b].any()]
    layers = [np.zeros((1230, 660), "float32") for _ in range(2)]
    with ProcessPoolExecutor(2) as pool:
        for (e, n), *got in pool.map(partial(block, store=store, permeable=float(permeable)), corners):
            top = max(1230 - n // 1000 - b, 0)
            for layer, v in zip(layers, got, strict=True):
                layer[top : top + v.shape[0], e // 1000 : e // 1000 + v.shape[1]] = v
    np.savez_compressed(out, **dict(zip(("wet", "permeable"), (np.where(dealt, v, np.nan) for v in layers), strict=True)))


def score(store: str, lines: str, seen: str) -> None:
    from wet_rules import CASES, look

    d, f, s = np.load(ROOT / "checks/data/wet_ground_build.npz"), fetch(BOUNDS, "open", store).fields, np.load(seen)
    land = d["dealt"] & np.isfinite(f["pr"].sum(-1)) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.2)
    kinds = {"all": d["fen"] + d["flush"] + d["reed"], "lowland fen": d["fen"], "upland flush": d["flush"], "reedbed": d["reed"]}
    any_land, fens = np.random.default_rng(1).permutation(np.argwhere(land))[:SAMPLE], np.argwhere(land & (kinds["all"] > 1))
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
    {"map": draw, "score": score, "pixels": pixels}[sys.argv[1]](*sys.argv[2:])
