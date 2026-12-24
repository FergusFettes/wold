"""Peat that starts where the ground stands full and creeps from there over the slopes, on 50 m ground (bog_history.yaml).

uv run python experiments/bog_spread.py STORE BASES.csv [RUN.npz] | probes STORE RUN.npz     about a minute. Build places only; writes out/bog-spread.npz

RUN.npz, of bog_history.py: peat then creeps in a square only while that run has a bog there; without it, while rain exceeds evaporation"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from bog_curve import AGES, curve, gap
from bog_start import BOG_M
from wold.history.climate import Past
from wold.history.guard import before
from peat_depth_build import ground
from peat_probes import OUT, middle, weights
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
from wet_ground import ROOT

from wold import habitat
from wold.engine.params import COVER_TEXTURE, ROCK_TEXTURE
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import BEDROCK, SUPERFICIAL, transmissivity
from wold.sources.terrain import ELEVATION

RES, ROUND, START, STEP = 50, 2000, 11_700, 100  # ROUND: metres of land read about a square, for what drains to it and creeps in
SAND = dict(sand=92, loamy_sand=82, sandy_loam=58, loam=43, silt_loam=17, sandy_clay_loam=58, clay_loam=32, silty_clay_loam=10, sandy_clay=52, silty_clay=6, clay=22)  # %, Cosby et al. 1984, table 2, secondhand


def creep(slope, fines, lat):
    """Metres a year at which peat takes ground of this slope, degrees (Juselius-Rajamäki et al. 2023, table 3)."""
    return np.exp(6.93223 - 0.22702 * slope + 0.02419 * fines - 0.10673 * lat) / 100


def spread(z, wet, spare, slope, fines, lat):
    """Years before 1950 at which each 50 m square turned to bog, NaN if never. `wet` is R a / (T tan s) for 1 mm a year of R,
    `spare` the rain less evaporation, mm a year, at each hundred years from the start."""
    shape, land = z.shape, np.isfinite(z)
    ages = START - STEP * np.arange(len(spare))
    ok = spare > 0
    if not ok.any():
        return np.full(shape, np.nan)
    clock = np.cumsum(ok) * STEP - STEP  # years in which bog may spread, up to each time
    first = np.full(shape, np.inf)
    for i in range(len(ages) - 1, -1, -1):
        if ok[i]:
            first[(wet * spare[i] >= 1) & land] = clock[i]
    n, number, rate = z.size, np.arange(z.size).reshape(shape), creep(slope, fines, lat)
    rows, cols, cost = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (slice(0, shape[0] - dr), slice(max(-dc, 0), shape[1] - max(dc, 0)))
        b = (slice(dr, None), slice(max(dc, 0), shape[1] + min(dc, 0)))
        for p, q in ((a, b), (b, a)):
            on = (land[p] & land[q]).ravel()
            rows.append(number[p].ravel()[on])
            cols.append(number[q].ravel()[on])
            cost.append((RES * np.hypot(dr, dc) / rate[q]).ravel()[on])
    seeds = np.flatnonzero(np.isfinite(first))
    if not len(seeds):
        return np.full(shape, np.nan)
    rows.append(np.full(len(seeds), n))
    cols.append(seeds)
    cost.append(first.ravel()[seeds] + 1e-3)
    g = coo_matrix((np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))), (n + 1, n + 1)).tocsr()
    took = dijkstra(g, indices=n)[:n].reshape(shape)
    at = np.searchsorted(clock + STEP, took, side="right")  # the calendar age when that many wet years had passed
    age = np.where(at < len(ages), ages[np.minimum(at, len(ages) - 1)], np.nan)
    return np.where(took <= clock[-1] + STEP, age, np.nan)


def one(job):
    """Ages of both rates, the share full at the start and the slope, of one square of 1 km."""
    r, c, rock, spare, lat = job
    g = Grid("EPSG:27700", RES, c * 1000 - ROUND, (1229 - r) * 1000 - ROUND, c * 1000 + 1000 + ROUND, (1230 - r) * 1000 + ROUND)
    z = ELEVATION["os_terrain50"](Raw.default(download=False), g)
    rock = {k: v.repeat(20, 0).repeat(20, 1) for k, v in rock.items()}
    fines = 100 - np.vectorize(lambda s, b: SAND[COVER_TEXTURE.get(SUPERFICIAL[s]) or ROCK_TEXTURE[BEDROCK[b]]])(rock["superficial_class"], rock["bedrock_class"])
    slope = np.nan_to_num(habitat.slope_deg(z, RES)[0])
    wet = habitat.drained_km2(z, RES) * 1e6 / RES / 1000 / 365.25 / (transmissivity(rock) * np.maximum(np.tan(np.radians(slope)), habitat.P["wet_slope_floor"]))
    mid = (slice(40, 60), slice(40, 60))
    return [spread(z, wet, spare, slope, fine, lat)[mid] for fine in (fines, 0)], (wet[mid] * spare[0] >= 1).mean(), slope[mid]


def main(store: str, bases: str, run: str = "") -> None:
    f, deal = before(store), {(r["lon"], r["lat"]): r for r in csv.DictReader(open(ROOT / "checks/data/peat_bases_split.csv"))}
    dated = [(float(q["x"]), float(q["y"]), int(q["place"]), float(r["age_cal_bp"])) for r in csv.DictReader(open(bases)) if (q := deal.get((r["lon"], r["lat"]))) and q["part"] == "build"]
    m = np.load(ROOT / "checks/data/peat_map.npz")
    ok = np.argwhere((m["part"] == 1) & np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["slope"]) & (f["land_fraction"] > 0.5))
    some = ok[np.random.default_rng(1).permutation(len(ok))[:400]]
    held = np.load(run) if run else None
    if run:
        some = held["at"][:400]
    dated = [d for d in dated if np.isfinite(f["pr"][1229 - int(d[1] // 1000), int(d[0] // 1000)].sum())]
    at = np.r_[some, np.unique([(1229 - int(d[1] // 1000), int(d[0] // 1000)) for d in dated], axis=0)]
    now = {k: f[k][at[:, 0], at[:, 1]].astype(float) for k in ("tas", "pr", "pet")}
    x, y = at[:, 1] * 1000 + 500.0, (1229 - at[:, 0]) * 1000 + 500.0
    past, lat = Past(now, x, y), Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)[1]
    spare = np.stack([(c["pr"] - c["pet"]).sum(-1) for c in map(past.at, range(START, -1, -STEP))])
    if run:
        bog = {tuple(a): held["peat"][:, 0, i] >= BOG_M for i, a in enumerate(held["at"])}
        when = np.minimum(np.arange(len(spare)), len(held["peat"]) - 1)
        spare = np.where(np.stack([bog[tuple(a)][when] for a in at], 1), spare, 0)
    out = {k: np.full((len(at), 20, 20), np.nan, "f4") for k in ("with fines", "slope alone")}
    full, steep = np.zeros(len(at)), np.zeros((len(at), 20, 20), "f4")
    jobs = []
    for i, (r, c) in enumerate(at):
        near = np.ix_(np.clip(np.arange(r - 2, r + 3), 0, 1229), np.clip(np.arange(c - 2, c + 3), 0, 659))
        jobs.append((r, c, {k: np.nan_to_num(f[k][near]).astype(int) for k in ("bedrock_class", "superficial_class")}, spare[:, i], lat[i]))
    with ProcessPoolExecutor(3) as ex:
        for i, (ages, whole, slope) in enumerate(ex.map(one, jobs, chunksize=8)):
            full[i], steep[i] = whole, slope
            for name, v in zip(out, ages, strict=True):
                out[name][i] = v
    np.savez_compressed(ROOT / "out/bog-spread.npz", at=at, slope=steep, **{k.replace(" ", "_"): v for k, v in out.items()})
    number = {tuple(a): i for i, a in enumerate(at) if i >= len(some)}
    where = [(number[(1229 - int(b // 1000), int(a // 1000))], int((1000 - b % 1000) // RES) % 20, int(a % 1000 // RES)) for a, b, _, _ in dated]
    place, age = (np.array([d[k] for d in dated]) for k in (2, 3))
    names, mapped = np.unique(place), m["percent"][some[:, 0], some[:, 1]] / 100
    old = np.array([age[place == p].max() for p in names])
    print(f"{len(some)} squares, {len(names)} places with {len(age)} dates; full at the start, middle square of the dated {np.median(full[len(some):]):.0%}, of Britain {np.median(full[:len(some)]):.0%}; creep at 3 degrees and 57 N {100 * creep(3, 0, 57):.1f} cm a year, with 57 % fines {100 * creep(3, 57, 57):.1f}")
    for k, v in out.items():
        own = np.array([v[w] for w in where], float)
        first = np.array([np.nanmax(own[place == p]) if np.isfinite(own[place == p]).any() else np.nan for p in names])
        has = np.isfinite(first)
        rng, both = np.random.default_rng(0), np.r_[first[has], old]
        luck = np.quantile([gap(q[: has.sum()], q[has.sum():]) for q in (rng.permutation(both) for _ in range(2000))], 0.95)
        print(f"\n{k}: under the dates, {np.isfinite(own).sum()} of {len(own)} spots are bog, {has.sum()} of {len(names)} places. Largest gap {gap(first[has], old):.2f}, luck {luck:.2f}; every date by itself {gap(own[np.isfinite(own)], age):.2f}")
        a, b, whole = curve(first), curve(old), curve(np.concatenate([v[i][np.isfinite(v[i])] for i in number.values()]))
        print("  years ago ", *(f"{q:6d}" for q in AGES[1::2]), "\n  dates     ", *(f"{q:6.2f}" for q in b[1::2]), "\n  model     ", *(f"{q:6.2f}" for q in a[1::2]), "\n  all ground", *(f"{q:6.2f}" for q in whole[1::2]))
        order = np.argsort(np.argsort(first[has])), np.argsort(np.argsort(old[has]))
        print(f"  order among places {np.corrcoef(*order)[0, 1]:.2f}; middle lead {np.median(first[has] - old[has]):.0f} years; miss {np.mean(np.abs(first[has] - old[has])):.0f}, one age for all {np.mean(np.abs(old - np.median(old))):.0f}")
        ids = [w[0] for w in where]
        for i in {i for i in ids if ids.count(i) >= 5}:
            on = np.array(ids) == i
            print(f"  one square with {on.sum()} dates, spread {np.std(age[on]):.0f} years: model there {np.nanstd(own[on]):.0f}, whole square {np.nanstd(v[i]):.0f}; likeness spot by spot {np.corrcoef(np.nan_to_num(own[on]), age[on])[0, 1]:.2f}")
        share = np.isfinite(v[: len(some)]).mean((1, 2))
        bog, real, rain = share >= 0.5, mapped >= 0.5, spare[-1, : len(some)]
        rainy = rain >= np.sort(rain)[-max(bog.sum(), 1)]
        says = lambda t: f"finds {t[real].mean():.0%}, right {real[t].mean():.0%}"  # noqa: E731
        print(f"  map: {share.mean():.0%} of ground bog, {mapped.mean():.0%} mapped; squares half bog {bog.mean():.0%}: {says(bog)} | rainiest {says(rainy)}; likeness of shares {np.corrcoef(share, mapped)[0, 1]:.2f}, of rain {np.corrcoef(np.clip(rain, 0, None), mapped)[0, 1]:.2f}")



def probes(store: str, run: str) -> None:
    """Peat at the build probes against the age the creep gives their spot, inside each square."""
    f, held, d = before(store), np.load(run), np.load(OUT)
    at = held["at"][held["cut"][0]: held["cut"][1]]
    k = slice(held["cut"][0], held["cut"][1])
    peat = held["peat"][:, 0, k].astype(float)
    now = {v: f[v][at[:, 0], at[:, 1]].astype(float) for v in ("tas", "pr", "pet")}
    x, y = at[:, 1] * 1000 + 500.0, (1229 - at[:, 0]) * 1000 + 500.0
    past, lat = Past(now, x, y), Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)[1]
    spare = np.stack([(c["pr"] - c["pet"]).sum(-1) for c in map(past.at, range(START, -1, -STEP))])
    spare = np.where(peat[np.minimum(np.arange(len(spare)), len(peat) - 1)] >= BOG_M, spare, 0)
    jobs = []
    for i, (r, c) in enumerate(at):
        near = np.ix_(np.clip(np.arange(r - 2, r + 3), 0, 1229), np.clip(np.arange(c - 2, c + 3), 0, 659))
        jobs.append((r, c, {v: np.nan_to_num(f[v][near]).astype(int) for v in ("bedrock_class", "superficial_class")}, spare[:, i], lat[i]))
    with ProcessPoolExecutor(3) as ex:
        got = list(ex.map(one, jobs, chunksize=4))
    on = (d["part"] == 1) & np.isfinite(d["depth"])
    px, py, depth, w = d["x"][on], d["y"][on], d["depth"][on], weights(d, on)
    g = ground(store, x, y)
    for name, which in (("with fines", 0), ("slope alone", 1)):
        rank, flat, one_each, grown, real, mass, bare = [], [], [], [], [], [], []
        for i, (r, c) in enumerate(at):
            mine = (px // 1000 == c) & (py // 1000 == 1229 - r)
            row, col = ((1000 - py[mine] % 1000) // RES).astype(int) % 20, (px[mine] % 1000 // RES).astype(int)
            age, steep, z = got[i][0][which][row, col], got[i][2][row, col], depth[mine]
            begun = np.argmax(peat[:, i] >= BOG_M) if (peat[:, i] >= BOG_M).any() else 0
            made = np.where(np.isfinite(age), peat[np.minimum(begun + np.nan_to_num(age // STEP).astype(int), len(peat) - 1), i], 0)
            if g["elevation"][i] >= 10 and g["mapped"][i]:
                grown.append(made), real.append(z), mass.append(w[mine])
            if mine.sum() >= 8 and np.ptp(z) > 0:
                a = np.nan_to_num(age)
                if np.ptp(a) > 0:
                    rank.append(spearmanr(a, z).statistic)
                    flat.append(spearmanr(-steep, z).statistic)
                    one_each.append(mine.sum())
            bare.append((np.isnan(age).sum(), (np.isnan(age) & (z < 0.1)).sum(), (z < 0.1).sum(), len(z)))
        bare = np.array(bare).sum(0)
        print(f"{name}: {len(rank)} squares with 8 probes or more, {sum(one_each)} probes: rank likeness of depth inside a square, age {np.average(rank, weights=one_each):.2f} (quarters {np.percentile(rank, [25, 75]).round(2)}), flatness {np.average(flat, weights=one_each):.2f}")
        q = np.concatenate(real)
        print(f"  hills with peat mapped, {len(q)} probes: grown {middle(np.concatenate(grown), np.concatenate(mass)):.2f} m, quarters {np.percentile(np.concatenate(grown), [25, 75]).round(2)}; probed {middle(q, np.concatenate(mass)):.2f}, {np.percentile(q, [25, 75]).round(2)}")
        print(f"  spots with no bog in the model: {bare[0]} of {bare[3]}; {bare[1] / max(bare[0], 1):.0%} of them have under 0.1 m, {bare[2] / bare[3]:.0%} of all")


if __name__ == "__main__":
    probes(*sys.argv[2:4]) if sys.argv[1] == "probes" else main(*sys.argv[1:4])
