"""Tight ground and gentle slope ranked over all Britain (gley_place.yaml). No pit goes in; the build pits judge.

uv run python experiments/gley_nation.py slopes STORE OUT.npz                 (two minutes; WOLD_RAW_PATH set)
uv run python experiments/gley_nation.py judge STORE OUT.npz LANDIS_FOLDER    (half a minute)
uv run python experiments/gley_nation.py peat STORE OUT.npz CUT               (peat that the geology misses, build squares)"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from gley_place import lie
from perched import ground, kept
from pits_gley import NEAR_CM, ahead
from scipy.ndimage import uniform_filter

from wold import held_up
from wold.grid import Grid
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.ground import DRIFT_UNITS
from wold.sources.terrain import os_terrain50
from wold.store import fetch

STEPS, BLOCK_KM, EDGE = 10, 50, 5  # slopes kept a square; pixels round a block


def slopes(store: str, out: str) -> None:
    """The slope of each tenth of every square, degrees, gentlest first: at the middles of even steps of its 50 m pixels, each the mean of 200 m by 200 m."""
    f = fetch(BRITAIN, "open", store).fields
    land = np.nan_to_num(f["land_fraction"]) > 0
    got = np.full((*land.shape, STEPS), np.nan, "f4")
    raw = Raw([Path(p) for p in os.environ["WOLD_RAW_PATH"].split(":")], download=False)

    def block(r, c):
        inside = np.s_[r : r + BLOCK_KM, c : c + BLOCK_KM]
        ny, nx = land[inside].shape
        if not land[inside].any():
            return
        x, y = c * 1000, (land.shape[0] - r - ny) * 1000
        pad = EDGE * 50
        z = os_terrain50(raw, Grid("EPSG:27700", 50, x - pad, y - pad, x + nx * 1000 + pad, y + ny * 1000 + pad))
        gy, gx = np.gradient(z, 50)
        s = np.degrees(np.arctan(np.hypot(gx, gy)))
        known = np.isfinite(s)
        s = uniform_filter(np.where(known, s, 0), 4) / np.maximum(uniform_filter(known.astype(float), 4), 1e-6)
        s[~known] = np.nan
        s = s[EDGE:-EDGE, EDGE:-EDGE].reshape(ny, 20, nx, 20).swapaxes(1, 2).reshape(ny, nx, 400)
        s.sort(-1)  # nan last
        n = np.isfinite(s).sum(-1)
        at = np.minimum(((np.arange(STEPS) + 0.5) / STEPS * n[..., None]).astype(int), 399)
        got[inside] = np.where((n > 0)[..., None] & land[inside][..., None], np.take_along_axis(s, at, -1), np.nan)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda a: block(*a), [(r, c) for r in range(0, land.shape[0], BLOCK_KM) for c in range(0, land.shape[1], BLOCK_KM)]))
    np.savez_compressed(out, slope=got)
    print(f"{np.isfinite(got[..., 0]).sum()} squares; slope at a tenth, half, nine tenths of the land {np.nanquantile(got, [0.1, 0.5, 0.9]).round(2)}")


def among(values: np.ndarray, weights: np.ndarray):
    """A function: where a value stands among `values`, 0 to 1; ties at their middle."""
    v, i = np.unique(values, return_inverse=True)
    w = np.bincount(i, weights)
    top = np.cumsum(w)
    mid = (top - w / 2) / top[-1]
    return lambda x: np.interp(x, v, mid)


def score_of(store: str, slopes_file: str):
    f = fetch(BRITAIN, "open", store).fields
    held = held_up(f["drift_unit"], f["rock_unit"], f["pr"], f["pet"])
    with np.load(slopes_file) as z:
        s = z["slope"]
    ok = np.isfinite(held) & np.isfinite(s[..., 0]) & (np.nan_to_num(f["land_fraction"]) >= 0.5) & (np.nan_to_num(f["drift_unit"]) != DRIFT_UNITS.index("peat"))
    tight, steep = among(held[ok], np.ones(ok.sum())), among(s[ok].ravel(), np.ones(ok.sum() * STEPS))
    return f, held, s, ok, lambda h, d: tight(h) + 1 - steep(d)


def judge(store: str, slopes_file: str, folder: str) -> None:
    f, held, s, ok, score = score_of(store, slopes_file)
    at, rows = ground(kept(Path(folder)), f)
    r, c = at.T
    yes = np.array([x["DGLEY"] for x in rows], float) <= NEAR_CM
    mine = score(np.nan_to_num(held[r, c]), lie(rows)[0])
    where = np.array([int(x["EAST_NSI"] // 20000) * 1000 + int(x["NORTH_NSI"] // 20000) for x in rows])
    of, rng = [np.flatnonzero(where == b) for b in np.unique(where)], np.random.default_rng(0)
    again = [np.concatenate([of[i] for i in rng.integers(len(of), size=len(of))]) for _ in range(200)]
    print(f"{len(rows)} build pits: rank {ahead(mine, yes):.3f} {np.quantile([ahead(mine[i], yes[i]) for i in again], [0.05, 0.95]).round(3)}")
    north = 1229 - np.arange(ok.shape[0])[:, None] + 0 * np.arange(ok.shape[1])
    every = np.where(ok[..., None], score(np.nan_to_num(held)[..., None], s), np.nan)
    for share in (0.35, 0.4, 0.45, 0.5):
        cut = np.quantile(mine, 1 - share)
        wet = np.where(ok, (every >= cut).mean(-1), np.nan)
        print(f"  {share:.0%} of pits called wet: cut {cut:.3f}, found {(mine[yes] >= cut).mean():.2f}, others left {(mine[~yes] < cut).mean():.2f}; of all ground {np.nanmean(wet):.2f}, north of 580 km {np.nanmean(wet[north >= 580]):.2f}, south {np.nanmean(wet[north < 580]):.2f}")


def peat(store: str, slopes_file: str, cut: str) -> None:
    """The share of ground over the cut on squares of mapped peat that the geology misses, and on those with none. The Fylde stays shut."""
    f, held, s, ok, score = score_of(store, slopes_file)
    d = np.load(Path(__file__).parents[1] / "checks/data/peat_map.npz")
    on = (d["part"] == 1) & ok
    on[1230 - 455 : 1230 - 420, 325:355] = False
    wet = np.where(on, (score(np.nan_to_num(held)[..., None], s) >= float(cut)).mean(-1), np.nan)
    spare = (f["pr"] - f["pet"]).sum(-1)
    north = (1229 - np.arange(ok.shape[0])[:, None] + 0 * np.arange(ok.shape[1])) >= 580
    for name, where in (("north of 580 km", north), ("south", ~north)):
        a, b = on & where & (d["percent"] >= 50), on & where & (d["percent"] < 10)
        both, yes = np.r_[wet[a], wet[b]], np.r_[np.ones(a.sum(), bool), np.zeros(b.sum(), bool)]
        print(f"{name}: {a.sum()} missed, {wet[a].mean():.2f} of their ground called wet; {b.sum()} without peat, {wet[b].mean():.2f}. Rank by the rule {ahead(both, yes):.2f}, by spare rain {ahead(np.r_[spare[a], spare[b]], yes):.2f}, by held_up {ahead(np.r_[held[a], held[b]], yes):.2f}, by gentle slope {ahead(-np.r_[s[a][:, 5], s[b][:, 5]], yes):.2f}")


if __name__ == "__main__":
    {"slopes": slopes, "judge": judge, "peat": peat}[sys.argv[1]](*sys.argv[2:])
