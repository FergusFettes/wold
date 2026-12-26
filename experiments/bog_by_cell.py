"""Bog grown on cells of 100 m, each a place of its own, by the two sets of rules in use (bog_by_cell.yaml).

uv run python experiments/bog_by_cell.py ready IN.npz CELLS BOX READY.npz        CELLS: a cut with parts and units, a kilometre wider than BOX, west,south,east,north
uv run python experiments/bog_by_cell.py grow READY.npz SET GROWN.npz PROCESSES [BOX]     SET parts or usual
uv run python experiments/bog_by_cell.py pack GROWN.npz READY.npz SQUARES.npz NATION.npz IN.npz STORE CELLS OUT.npz TODAY.npz
        SQUARES: the set grown by the square, for squares that no cell has free ground in; NATION: the national run, for the fens; TODAY: the last century alone
uv run python experiments/bog_by_cell.py look OUT.npz SQUARES.npz IN.npz STORE CELLS LINES BOX"""

import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bog_file
import bog_set
import numpy as np
import peat_early
from scipy.ndimage import distance_transform_edt, uniform_filter

from wold.engine.params import COVER_TEXTURE, ROCK_TEXTURE
from wold.exchange import MapGround
from wold.finer import LAPSE, FineGround
from wold.grid import YEAR_DAYS
from wold.history import nation, peat
from wold.history.grown import Grown, lasting
from wold.history.guard import LAID, Before
from wold.sources.ground import BEDROCK, DRIFT_UNITS, SUPERFICIAL, flows, transmissivity
from wold.store import fetch, load_manifest

KM, TOP, WIDE = 1000, 1229, 11  # WIDE: cells of 100 m that a way is evened over
MANY = 25  # parts of a square, for its water
LINES = Path("out/rivers/britain-recorded-3f8ee24f.npz")


def box(text):
    return tuple(int(v) for v in text.split(","))


def evened(v, there):
    """The mean of `v` over WIDE cells each way, of those that are `there`."""
    on = uniform_filter(there.astype(float), WIDE, mode="constant")
    return uniform_filter(np.where(there, v, 0.0), WIDE, mode="constant") / np.maximum(on, 1e-9)


def ready(inputs, cells, bounds, out):
    bounds, m = box(bounds), load_manifest(cells, "open")
    wide, res = tuple(m["bounds"]), m["res"]
    raw = fetch(wide, "open", cells).fields
    f = Before(raw)
    share, dry = np.nan_to_num(raw["site_fraction[class]"]), [not c["treeless"] for c in m["classes"]]
    land = (share[..., dry].sum(-1) > 0) & np.isfinite(raw["pr"]).all(-1)
    r, c = np.nonzero(land)
    x, y = wide[0] + (c + 0.5) * res, wide[3] - (r + 0.5) * res
    # as FineGround has it: height over the square's, evened between squares
    whole = np.pad(np.where(land, raw["elevation"], np.nan), ((0, -land.shape[0] % (KM // res)), (0, -land.shape[1] % (KM // res))), constant_values=np.nan)
    stand = type("At", (), {"at": (r, c)})
    above = FineGround._above(stand, whole[: land.shape[0], : land.shape[1]], land, res)
    slope, drain = (np.nanmean(np.where(np.isfinite(raw[k]).any(-1, keepdims=True), raw[k], 0.0), -1) for k in ("part_slope", "part_drain"))
    has = np.isfinite(raw["part_drain"]).all(-1)
    way = evened(slope, has) / np.maximum(evened(drain, has), 1e-9)
    way = way[tuple(distance_transform_edt(~(way > 0), return_distances=False, return_indices=True))][land]  # by a loch with no hollow near: the nearest cell's
    everywhere = np.indices(land.shape).reshape(2, -1)
    river = nearest(wide[0] + (everywhere[1] + 0.5) * res, wide[3] - (everywhere[0] + 0.5) * res).reshape(land.shape)
    river = evened(river, land)[land]
    bed, sup = (np.nan_to_num(f[k][land]).astype(int) for k in ("bedrock_class", "superficial_class"))
    rock, drift = (np.nan_to_num(raw[k][land]).astype(int) for k in ("rock_unit", "drift_unit"))
    drift = np.where(np.isin(drift, [DRIFT_UNITS.index(v) for v in LAID]), 0, drift)
    texture = np.array([COVER_TEXTURE.get(SUPERFICIAL[s]) or ROCK_TEXTURE[BEDROCK[b]] for s, b in zip(sup, bed, strict=True)])[:, None]
    tas, pr, pet = f["tas"][land] + above[:, None] * LAPSE, f["pr"][land], f["pet"][land]
    spare = (pr - pet).sum(-1).astype(float) / YEAR_DAYS / 1000
    plain = np.tan(np.radians(f["slope"][land].astype(float)))
    own, below, down = flows(rock, drift, "middle")
    fall = slope[land] / (2 * river)
    inside = (x > bounds[0]) & (x < bounds[2]) & (y > bounds[1]) & (y < bounds[3])
    n = inside.sum()
    got = {
        "at": np.stack([TOP - (y - 500) / KM, (x - 500) / KM], 1), "floodplain": np.zeros(len(x)), "k_tas": tas.astype("f4"), "k_pr": pr.astype("f4"), "k_pet": pet.astype("f4"), "k_sun": pet.astype("f4"),
        "p_area": np.ones((len(x), 1)), "p_soil_depth": np.full((len(x), 1), peat.SOIL_M), "p_height": np.full((len(x), 1), 5.0), "p_wetness": np.zeros((len(x), 1)), "p_to_channel": river, "p_slope": plain[:, None],
        "p_tight": (transmissivity({"bedrock_class": bed, "superficial_class": sup}) * plain / (2 * river) < spare)[:, None], "p_texture": texture,
        "b_way": np.minimum(way, 5000.0)[:, None], "b_tan": slope[land][:, None], "b_tight": (own * fall + np.minimum(below * fall, down) < spare)[:, None], "b_there": np.ones((len(x), 1), bool),
        "b_clayey": np.isin(sup, [SUPERFICIAL.index(k) for k in peat_early.CLAYEY]), "x": x, "y": y}
    with np.load(inputs) as z:
        np.savez_compressed(out, change=z["change"], res=res, **{k: v[inside] for k, v in got.items()})
    told = {"way to a hollow, m": got["b_way"], "way to a river, m": river, "slope, parts": got["b_tan"], "slope, usual": got["p_slope"], "tight, parts": got["b_tight"], "tight, usual": got["p_tight"], "warmth": tas.mean(-1), "rain": pr.sum(-1), "evaporation": pet.sum(-1)}
    print(f"{n:,} cells")
    for k, v in told.items():
        v = np.ravel(v)[inside].astype(float)
        a, b = steps(v, x[inside], y[inside], res)
        print(f"  {k:20} middle {np.median(v):8.3f}; step from a cell to the next {a.mean():.4f} across kilometre lines, {b.mean():.4f} elsewhere: {a.mean() / max(b.mean(), 1e-12):.2f}")


def nearest(x, y):
    """Metres to the nearest river line; their rows count from the north."""
    from scipy.spatial import cKDTree

    from wold.history.start import LINES_ACROSS, LINES_M

    with np.load(LINES) as z:
        r, c = np.divmod(z["cell"], LINES_ACROSS)
    return cKDTree(np.stack([c * LINES_M + LINES_M / 2, 1_230_000 - r * LINES_M - LINES_M / 2], 1)).query(np.stack([x, y], 1))[0]


def pairs(x, y, res):
    """Neighbours east and north by index, and whether a kilometre line parts them."""
    i, j = (np.floor(v / res).astype(int) for v in (y, x))
    i, j = i - i.min(), j - j.min()
    number = np.full((i.max() + 2, j.max() + 2), -1)
    number[i, j] = np.arange(len(x))
    out = []
    for di, dj, v in ((0, 1, x), (1, 0, y)):
        b = number[i + di, j + dj]
        a = np.flatnonzero(b >= 0)
        out.append((a, b[a], np.floor(v[a] / KM) != np.floor((v[a] + res) / KM)))
    return tuple(np.concatenate(k) for k in zip(*out, strict=True))


def steps(v, x, y, res):
    a, b, line = pairs(x, y, res)
    d = np.abs(v[a] - v[b])
    return d[line], d[~line]


def grow(path, which, out, processes, some=""):
    z, t = np.load(path), time.time()
    s = np.arange(len(z["x"]))
    if some:
        w = box(some)
        s = np.flatnonzero((z["x"] > w[0]) & (z["x"] < w[2]) & (z["y"] > w[1]) & (z["y"] < w[3]))
    if which == "parts":
        bog = bog_set.grow_ready(path, {k[2:]: z[k][s] for k in z.files if k.startswith("b_")}, s, int(processes), plants=True)[..., 0]
    else:
        bog, rules = np.zeros((peat.START // 100, len(s)), "f4"), peat.RULES["standard"] | {"washes": 3.0, "sea": False}
        bits = np.array_split(np.random.default_rng(0).permutation(len(s)), 4 * int(processes) if len(s) < 4000 else len(s) // 500)
        with ProcessPoolExecutor(int(processes)) as pool:
            for i, (_, b, _, lost) in zip(bits, pool.map(nation.one, [(path, s[i], 20, 1, rules) for i in bits]), strict=True):
                assert lost < 1e-6
                bog[:, i] = b[:, 0]
    np.savez_compressed(out, cell=s, bog=bog, set=which)
    print(f"{which}: {len(s):,} cells by {processes} processes in {time.time() - t:.0f} s")


def cells_of(store, cells, bounds, inputs, squares):
    """The ground as a run would have it on the squares' own set."""
    bare = MapGround(Path(store), bounds)
    g = Grown.read(Path(inputs), Path(squares), *bare.squares, peat.START, bare=True)
    label, g = g.label, g.in_parts() if g.way is None else g
    return FineGround(MapGround(Path(store), bounds, grown=g), Path(cells), bounds), label


def pack(grown, path, squares, nation_run, inputs, store, cells, out, today):
    z, g = np.load(path), np.load(grown)
    if len(g["cell"]) != len(z["x"]):
        raise ValueError("only some of the cells were grown")
    x, y, res, bog = z["x"], z["y"], float(z["res"]), g["bog"]
    bounds = tuple(int(v) for v in (np.floor(x.min() / KM) * KM, np.floor(y.min() / KM) * KM, np.ceil(x.max() / KM) * KM, np.ceil(y.max() / KM) * KM))
    run, _ = cells_of(store, cells, bounds, inputs, squares)
    s = run.under_squares
    row, col = run.at
    order = np.lexsort((np.floor((bounds[3] - y) / res) * 1e6 + np.floor((x - bounds[0]) / res),))
    assert np.allclose(x[order], bounds[0] + (col + 0.5) * res) and np.allclose(y[order], bounds[3] - (row + 0.5) * res)
    x, y, bog = x[order], y[order], bog[:, order]
    way, tan = ((z["b_way"], z["b_tan"]) if str(g["set"]) == "parts" else (z["p_to_channel"][:, None], z["p_slope"]))
    way, tan = way[order, 0], tan[order, 0]
    n, was = len(s.at[0]), s.grown
    many = was.bog.shape[2]
    keep = lambda v: np.repeat(v, MANY // many, -1)  # noqa: E731
    b, w, t = keep(was.bog).astype("f4"), keep(was.way), keep(was.tan)  # squares that no cell has free ground in
    long = lasting(bog, peat.BOG_M).sum(0)
    for q in range(n):
        i = np.flatnonzero((run.of == q) & (run.free > 0))
        if len(i):
            i = i[np.lexsort((tan[i] / way[i], -long[i]))]  # soonest a bog first
            end = np.cumsum(run.free[i])
            i = i[np.searchsorted(end, (np.arange(MANY) + 0.5) / MANY * end[-1])]
            b[:, q], w[q], t[q] = bog[:, i], way[i], tan[i]
    commit = os.environ.get("WOLD_COMMIT") or subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True).stdout.strip()
    on, whole = np.load(nation_run), Grown.read(Path(inputs), Path(nation_run), *s.squares, peat.START, bare=True)
    extra = {"silt": np.round(whole.silt * 100).astype("u2")} if whole.silt is not None else {}
    keys = {"at": np.stack(s.squares, 1), "way": w, "tan": t, "cell_m": res, "cell_x": x, "cell_y": y, "evaporation": was.evaporation or "warmth", "wold": commit, "cells": Path(cells).name, "grown_as": str(g["set"]),
            "label": bog_file.LABEL if str(g["set"]) == "parts" else "one of two bounds: too much bog on slopes; never told alone", "rules": bog_file.RULES if str(g["set"]) == "parts" else str(on["rules"]), "read": "bog m, (ages, squares, parts), for the squares' water; cell_bog m, (ages, cells); fen and silt cm, (ages, squares)"}
    fen = "fen_on_silt" if "fen_on_silt" in on.files else "fen"
    np.savez_compressed(out, age=was.age, bog=b, cell_bog=bog, **{fen: np.round(whole.fen * 100).astype("u2")}, **extra, **keys)
    last = lambda v: np.where(lasting(v, peat.BOG_M)[-1:], np.maximum(v[-1:], peat.BOG_M), v[-1:])  # noqa: E731  a bog that has wasted is one still
    np.savez_compressed(today, age=was.age[-1:], bog=last(b), cell_bog=last(bog), **{fen: np.round(whole.fen[-1:] * 100).astype("u2")}, **{k: v[-1:] for k, v in extra.items()}, **keys)
    for p in (out, today):
        os.chmod(p, 0o444)
        print(p, f"{Path(p).stat().st_size / 1e6:.1f} MB")


def look(path, squares, inputs, store, cells, lines, bounds):
    bounds = box(bounds)
    old, _ = cells_of(store, cells, bounds, inputs, squares)
    new, _ = cells_of(store, cells, bounds, inputs, path)
    res = new.grid.cell_m
    x, y = bounds[0] + (new.at[1] + 0.5) * res, bounds[3] - (new.at[0] + 0.5) * res
    land = new.area[:, new.dry].sum(1)
    steep = np.degrees(np.arctan(np.nan_to_num(fetch(bounds, "open", cells).fields["part_slope"][new.at]).mean(-1)))
    a, b, line = pairs(x, y, res)
    n = len(new.under_squares.at[0])
    by = lambda v: np.bincount(new.of, v, n) / np.maximum(np.bincount(new.of, new.free, n), 1e-9)  # noqa: E731
    sure = np.bincount(new.of, new.free, n) > 20
    print(f"of borders between any two cells {line.mean():.1%} lie on kilometre lines")
    for age in (9000, 6000, 3000, 0):
        for name, g in (("squares", old), ("cells", new)):
            k = np.flatnonzero(g.under_squares.grown.age >= age)[-1]
            part = g.under_squares.bog_parts[k]
            bog = g.free * g.cell_bog[k] if g.cell_bog is not None else (g.parts * part[g.of]).sum(1)
            on = bog > 0.5 * np.maximum(g.free, 1e-9)
            edge = on[a] != on[b]
            sq = by(bog)
            off = np.abs(sq - part.mean(1))[sure]
            print(f"{age:6} {name:8} bog {bog.sum() / land.sum():6.1%} of land; borders on kilometre lines {line[edge].mean():6.1%} of {edge.sum():,}; squares all bog {(sq[sure] > 0.99).mean():.0%}, none {(sq[sure] < 0.01).mean():.0%}; over 8 degrees {bog[steep > 8].sum() / max(bog.sum(), 1e-9):.0%} of it; parts off by {off.max():.3f} at most, {(sq - part.mean(1))[sure].mean():+.4f} in the mean")


if __name__ == "__main__":
    {"ready": ready, "grow": grow, "pack": pack, "look": look}[sys.argv[1]](*sys.argv[2:])
