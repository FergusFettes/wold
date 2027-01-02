"""Flood days by river as the trees are handed them (MapGround(river_floods=True)), against gauges and over the country (river_floods_ground.yaml).

uv run python experiments/river_floods_ground.py LINES STORE

LINES: the national river lines (britain-recorded). STORE: a national 1 km store (gb-v1/natural). Build and spent gauges only."""

import csv
import sys
import time
from pathlib import Path

import numpy as np

from wold import MapGround, rivers
from wold.grid import YEAR_S
from wold.habitat import GAUGED_FLOOD_DAYS
from wold.rivernet import ACROSS, FLOOD_KM2, KNOWN, NORTH, PIXEL_M, _down_all, square_floods
from wold.sources.ground import bare_chalk
from wold.store import fetch

DATA = Path(__file__).parents[1] / "checks/data"
TOP = NORTH


def read(name):
    return {r["id"]: r for r in csv.DictReader((DATA / name).open()) if r["part"] in ("build", "test")}


def ground(store, lines, squares):
    return MapGround(store, (0, 0, 660_000, TOP), rivers=lines, squares=squares, square_m=1000.0, river_floods=True, shore=False, bog_water=False, evaporation="warmth")


def boot(new, old, area, mask):
    ratios = []
    for seed in (1, 2, 3):
        rng, names = np.random.default_rng(seed), np.unique(area[mask])
        for _ in range(2000):
            i = np.concatenate([np.flatnonzero(mask & (area == a)) for a in rng.choice(names, len(names))])
            ratios.append((np.median(new[i]) / np.median(old[i]), new[i].mean() / old[i].mean()))
    lo, hi = np.quantile(ratios, [0.05, 0.95], 0)
    return np.median(new[mask]) / np.median(old[mask]), lo[0], hi[0], new[mask].mean() / old[mask].mean(), lo[1], hi[1]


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
        med, mlo, mhi, mean, alo, ahi = boot(new, old, area, m)
        print(f"{p}: {m.sum()} gauges, {(plain[m] != np.float32(GAUGED_FLOOD_DAYS)).sum()} told")
        for name, e in (("one number", old), ("by river", new)):
            print(f"  {name:10s} median factor {np.exp(np.median(e[m])):.3f}  mean log error {e[m].mean():.3f}  within 2x {(e[m] < np.log(2)).mean():.1%}")
        print(f"  by river over one number: median {med:.2f} [{mlo:.2f}, {mhi:.2f}], mean {mean:.2f} [{alo:.2f}, {ahi:.2f}]")
        long = m & (seen > 10)
        print(f"  over 10 days a year: seen at {long.sum()}, of which told over 10 {(plain[long] > 10).sum()}; told over 10 in all {(plain[m] > 10).sum()}; chalk rocks over half {(m & (chalk > 0.5)).sum()}")
    return ids, days, where, basin, plain


def selections(store, lines, ids, days, where, basin, handed):
    """Compare river selection (matched to gauge area vs largest in square) against runoff source (gauged vs modelled)."""
    f = fetch((0, 0, 660_000, TOP), "open", store, groups=("static", "habitat")).fields
    chalk = np.where(np.isfinite(f["bedrock_class"]), bare_chalk({k: np.nan_to_num(f[k]).astype(int) for k in ("bedrock_class", "superficial_class")}), np.nan)
    plain_map = f["site_fraction[class]"][..., 2]
    with np.load(lines) as z:
        cell, down, km2, flow = z["cell"], z["down"], z["area_km2"].astype(float), z["flow"].mean(1)
    per, wide = 1000 // PIXEL_M, ACROSS // (1000 // PIXEL_M)
    r, c = cell // ACROSS // per, cell % ACROSS // per
    above = np.zeros(len(cell))
    np.add.at(above, down[down >= 0], km2[down >= 0])
    own = np.maximum(km2 - above, 0.0)
    ny, nx = chalk.shape
    on = (r < ny) & (c < nx)
    ch, lo = (np.where(on, v[np.minimum(r, ny - 1), np.minimum(c, nx - 1)], np.nan) for v in (chalk, plain_map))
    known = np.isfinite(ch) & np.isfinite(lo)
    of = np.stack([own, own * known, own * np.where(known, ch, 0.0), own * np.where(known, lo, 0.0)], 1)
    _down_all(down, of)
    sq = r * wide + c
    order = np.argsort(sq)
    starts = np.searchsorted(sq[order], np.arange(TOP // 1000 * wide))
    ends = np.searchsorted(sq[order], np.arange(TOP // 1000 * wide), side="right")
    seen = np.array([float(days[i]["days"]) for i in ids])
    part, area = np.array([days[i]["part"] for i in ids]), np.array([int(i) // 1000 for i in ids])
    off = lambda v: np.abs(np.log(np.maximum(v, 0.03) / np.maximum(seen, 0.03)))  # noqa: E731
    old = off(np.full(len(ids), GAUGED_FLOOD_DAYS))
    print("selection x runoff (same 10 km2 and 90% ground gate; ungated spent median ratio in brackets):")
    for pick in ("matched", "largest"):
        for runoff_from in ("gauged", "modelled"):
            gated, ungated = np.full(len(ids), GAUGED_FLOOD_DAYS), np.full(len(ids), GAUGED_FLOOD_DAYS)
            told = np.zeros(len(ids), bool)
            for k, i in enumerate(ids):
                s = int((TOP - float(where[i]["northing"])) // 1000) * wide + int(float(where[i]["easting"]) // 1000)
                here = order[starts[s] : ends[s]]
                g_km2 = float(basin[i]["km2"])
                p = here[np.abs(np.log(np.maximum(km2[here], 1e-6) / g_km2)).argmin()] if pick == "matched" else here[km2[here].argmax()]
                bc, fp = np.clip(of[p, 2] / of[p, 1], 0, 1), np.clip(of[p, 3] / of[p, 1], 0, 1)
                rn = float(basin[i]["mean_flow"]) * YEAR_S / (g_km2 * 1000) if runoff_from == "gauged" else flow[p] * YEAR_S / (km2[p] * 1000)
                val = float(rivers.flood_days(bc, rn, fp)["days"])
                ungated[k] = val
                if km2[p] >= FLOOD_KM2 and of[p, 1] >= KNOWN * of[p, 0] and flow[p] > 0:
                    gated[k], told[k] = val, True
            if pick == "largest" and runoff_from == "modelled":
                np.testing.assert_allclose(gated.astype("f4"), handed, rtol=1e-6)
            err, err_u = off(gated), off(ungated)
            for p in ("build", "test"):
                m = part == p
                med, mlo, mhi, mean, alo, ahi = boot(err, old, area, m)
                extra = f" (ungated med {np.median(err_u[m]) / np.median(old[m]):.2f}, mean {err_u[m].mean() / old[m].mean():.2f})" if p == "test" else ""
                print(f"  {p:5s} {pick:7s} {runoff_from:8s}: told {told[m].sum():3d}/{m.sum()}  factor {np.exp(np.median(err[m])):.3f}  in2 {(err[m] < np.log(2)).mean():.1%}  "
                      f"median {med:.2f} [{mlo:.2f}, {mhi:.2f}]  mean {mean:.2f} [{alo:.2f}, {ahi:.2f}]{extra}")


def country(store, lines):
    f = fetch((0, 0, 660_000, TOP), "open", store).fields
    share = np.nan_to_num(f["site_fraction[class]"])
    at = np.argwhere((share[..., 1:].sum(-1) > 0) & np.isfinite(f["pr"]).all(-1))
    chalk = np.where(np.isfinite(f["bedrock_class"]), bare_chalk({k: np.nan_to_num(f[k]).astype(int) for k in ("bedrock_class", "superficial_class")}), np.nan)
    with np.load(lines) as z:
        net = {k: z[k] for k in ("cell", "down", "area_km2", "flow")}
    t = time.time()
    d = square_floods(net, *at.T, chalk, f["site_fraction[class]"][..., 2])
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
    info = gauges(sys.argv[2], sys.argv[1])
    selections(sys.argv[2], sys.argv[1], *info)
    country(sys.argv[2], sys.argv[1])
