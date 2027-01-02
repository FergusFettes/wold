"""Flood days by river as the trees are handed them (MapGround(river_floods=True)), against gauges and over the country (river_floods_ground.yaml).

uv run python experiments/river_floods_ground.py LINES STORE

LINES: the national river lines (britain-recorded). STORE: a national 1 km store (gb-v1/natural). Build and spent gauges only."""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from wold import MapGround
from wold.habitat import GAUGED_FLOOD_DAYS
from wold.store import fetch

DATA = Path(__file__).parents[1] / "checks/data"
TOP = 1_230_000


def read(name):
    return {r["id"]: r for r in csv.DictReader((DATA / name).open()) if r["part"] in ("build", "test")}


def ground(store, lines, squares):
    return MapGround(store, (0, 0, 660_000, TOP), rivers=lines, squares=squares, square_m=1000.0, river_floods=True, shore=False, bog_water=False, evaporation="warmth")


def gauges(store, lines):
    days, where, basin = read("flood_days.csv"), read("flood_gauges.csv"), read("flood_basins.csv")
    ids = [i for i in days if i in where and i in basin]
    at = np.array([[(TOP - float(where[i]["northing"])) // 1000, float(where[i]["easting"]) // 1000] for i in ids], int)
    squares, back = np.unique(at, axis=0, return_inverse=True)
    g = ground(store, lines, squares[None])
    bank, plain = (g.slow["flood_days"][0, back.ravel(), [c.name for c in g.classes].index(k)] for k in ("riverbank", "floodplain"))
    assert np.array_equal(bank[bank != 2.0], plain[bank != 2.0])
    seen, chalk = (np.array([float(v) for v in x]) for x in ([days[i]["days"] for i in ids], [basin[i]["chalk"] for i in ids]))
    part, area = np.array([days[i]["part"] for i in ids]), np.array([int(i) // 1000 for i in ids])
    off = lambda v: np.abs(np.log(np.maximum(v, 0.03) / np.maximum(seen, 0.03)))  # noqa: E731
    new, old = off(plain), off(np.full(len(ids), GAUGED_FLOOD_DAYS))
    for p in ("build", "test"):
        m = part == p
        ratios = []
        for seed in (1, 2, 3):
            rng, names = np.random.default_rng(seed), np.unique(area[m])
            for _ in range(2000):
                i = np.concatenate([np.flatnonzero(m & (area == a)) for a in rng.choice(names, len(names))])
                ratios.append((np.median(new[i]) / np.median(old[i]), new[i].mean() / old[i].mean()))
        lo, hi = np.quantile(ratios, [0.05, 0.95], 0)
        print(f"{p}: {m.sum()} gauges, {(plain[m] != np.float32(GAUGED_FLOOD_DAYS)).sum()} told")
        for name, e in (("one number", old), ("by river", new)):
            print(f"  {name:10s} median factor {np.exp(np.median(e[m])):.3f}  mean log error {e[m].mean():.3f}  within 2x {(e[m] < np.log(2)).mean():.1%}")
        print(f"  by river over one number: median {np.median(new[m]) / np.median(old[m]):.2f} [{lo[0]:.2f}, {hi[0]:.2f}], mean {new[m].mean() / old[m].mean():.2f} [{lo[1]:.2f}, {hi[1]:.2f}]")
        long = m & (seen > 10)
        print(f"  over 10 days a year: seen at {long.sum()}, of which told over 10 {(plain[long] > 10).sum()}; told over 10 in all {(plain[m] > 10).sum()}; chalk rocks over half {(m & (chalk > 0.5)).sum()}")


def country(store, lines):
    f = fetch((0, 0, 660_000, TOP), "open", store).fields
    share = np.nan_to_num(f["site_fraction[class]"])
    at = np.argwhere((share[..., 1:].sum(-1) > 0) & np.isfinite(f["pr"]).all(-1))
    from wold.rivernet import square_floods
    from wold.sources.ground import bare_chalk

    chalk = np.where(np.isfinite(f["bedrock_class"]), bare_chalk({k: np.nan_to_num(f[k]).astype(int) for k in ("bedrock_class", "superficial_class")}), np.nan)
    with np.load(lines) as z:
        rivers = {k: z[k] for k in ("cell", "down", "area_km2", "flow")}
    t = time.time()
    d = square_floods(rivers, *at.T, chalk, f["site_fraction[class]"][..., 2])
    low = share[at[:, 0], at[:, 1]][:, 1:3].sum(1)  # bank and plain, km2
    told = np.isfinite(d)
    print(f"country: {len(at)} squares in {time.time() - t:.1f} s, {told.sum()} told; of {low.sum():.0f} km2 of bank and plain {low[told].sum() / low.sum():.1%} told")
    for a, b in ((0, 2.2), (2.2, 3.5), (3.5, 10), (10, 30), (30, 400)):
        m = told & (d >= a) & (d < b)
        print(f"  {a:>4} to {b:<4} days: {low[m].sum():6.0f} km2, {low[m].sum() / low.sum():.1%}")
    print("  area-weighted mean of told", round(float((d[told] * low[told]).sum() / low[told].sum()), 2))
    r, c = at.T
    for name, (x0, y0, x1, y1) in {"Hampshire chalk": (435, 125, 465, 155), "Kennet and Lambourn": (420, 160, 450, 180), "Trent at Newark": (470, 345, 490, 365)}.items():
        m = told & (c >= x0) & (c < x1) & (1230 - r - 1 >= y0) & (1230 - r - 1 < y1)
        print(f"  {name}: {m.sum()} squares, by area mean {np.average(d[m], weights=low[m] + 1e-9):.1f}, range {d[m].min():.1f} to {d[m].max():.1f}")


if __name__ == "__main__":
    gauges(sys.argv[2], sys.argv[1])
    country(sys.argv[2], sys.argv[1])
