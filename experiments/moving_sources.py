"""Does the way a stream head moves tell how much water the ground can carry sideways? (moving_sources.yaml)

uv run python experiments/moving_sources.py check HEIGHTS MAPS     do the lines sit in the valleys, and how well does a head fix area over slope? Compares no survey with another
uv run python experiments/moving_sources.py known HEIGHTS MAPS     does the scoring find a T that is known? Made-up wet networks on the real ground
uv run python experiments/moving_sources.py score HEIGHTS MAPS GAUGES     the forecast against the surveys
uv run python experiments/moving_sources.py after HEIGHTS MAPS GAUGES     looked at after: T on ground that was ever wet, and at the tops of the wet pieces; pieces and gaps counted"""

import heapq
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import geopandas as gpd
import numba as nb
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

PLACES = ("cwt12", "cwt33", "fnw37", "hb42", "pvy25", "sfp70")
NEAR = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
SMOOTH_M, REACH_M, SNAP_M = 2.0, 20.0, 10.0  # smoothing of the heights; length over which a slope is taken, down the flow path; how far a mapped point is moved to the wettest cell near it


@nb.njit(cache=True)
def route(z):
    """The cell each cell drains to (-1 off the edge), and the cells in order from the lowest up; hollows are filled from their rims (priority flood)."""
    ny, nx = z.shape
    down, done, order = np.full(ny * nx, -1), np.zeros(ny * nx, nb.boolean), []
    heap = [(0.0, 0)]
    heap.pop()
    for i in range(ny):
        for j in range(nx):
            if np.isnan(z[i, j]):
                done[i * nx + j] = True
    for i in range(ny):
        for j in range(nx):
            k = i * nx + j
            if done[k]:
                continue
            edge = i in (0, ny - 1) or j in (0, nx - 1)
            if not edge:
                for a in range(-1, 2):
                    for b in range(-1, 2):
                        edge |= np.isnan(z[i + a, j + b])
            if edge:
                heapq.heappush(heap, (z[i, j], k))
    for _, k in heap:
        done[k] = True
    level = z.copy().ravel()
    while heap:
        h, k = heapq.heappop(heap)
        order.append(k)
        i, j = k // nx, k % nx
        for a in range(-1, 2):
            for b in range(-1, 2):
                y, x = i + a, j + b
                if (a or b) and 0 <= y < ny and 0 <= x < nx and not done[y * nx + x]:
                    m = y * nx + x
                    done[m], down[m] = True, k
                    level[m] = max(level[m], h + 1e-5)
                    heapq.heappush(heap, (level[m], m))
    # Steepest way down on the filled surface.
    for k in order:
        i, j = k // nx, k % nx
        best = 0.0
        for a in range(-1, 2):
            for b in range(-1, 2):
                y, x = i + a, j + b
                if (a or b) and 0 <= y < ny and 0 <= x < nx and not np.isnan(z[y, x]) and down[k] >= 0:
                    s = (level[k] - level[y * nx + x]) / (a * a + b * b) ** 0.5
                    if s > best:
                        best, down[k] = s, y * nx + x
    return down, np.array(order), level


@nb.njit(cache=True)
def gather(down, order, z, reach, res, nx):
    """Cells drained through each cell, and the slope from it down its flow path over `reach` m."""
    n = np.ones(len(down))
    slope = np.full(len(down), np.nan)
    for k in order[np.argsort(-z[order])]:
        if down[k] >= 0:
            n[down[k]] += n[k]
    for k in order:
        far, m = 0.0, k
        while far < reach and down[m] >= 0:
            d = down[m]
            far += res * (1.4142135623730951 if (d // nx != m // nx and d % nx != m % nx) else 1.0)
            m = d
        if far > 0:
            slope[k] = (z[k] - z[m]) / far
    return n, slope


def ground(heights, place, res=2, noise=0.0, seed=0, smooth=SMOOTH_M):
    """Area drained, ha, slope, flow path and heights of `place` on cells of `res` m; `noise` m of error, alike over some 5 m."""
    parts = [np.load(f) for f in sorted(Path(heights).glob(f"dem_{place}_*.npz"))]
    z, x0, y1 = parts[0]["z"].astype(float), float(parts[0]["x0"]), float(parts[0]["y1"])
    for p in parts[1:]:
        if p["z"].shape == z.shape:
            z = np.where(np.isnan(z), p["z"], z)
    gone = np.isnan(z)
    if noise:
        e = gaussian_filter(np.random.default_rng(seed).normal(size=z.shape), 2.5)
        z = z + noise * e / e.std()
    if smooth:
        w = gaussian_filter(np.where(gone, 0.0, 1.0), smooth)
        z = np.where(gone, np.nan, gaussian_filter(np.where(gone, 0, z), smooth) / np.maximum(w, 1e-9))
    ny, nx = (v // res for v in z.shape)
    z = z[: ny * res, : nx * res].reshape(ny, res, nx, res).mean((1, 3))
    down, order, level = route(z)
    n, slope = gather(down, order, level, REACH_M, res, nx)
    return {"area": (n * res * res / 1e4).reshape(ny, nx), "slope": np.maximum(slope, 1e-3).reshape(ny, nx), "down": down, "z": z, "x0": x0, "y1": y1, "res": res, "gone": np.isnan(z)}


def cell(g, xy):
    return np.floor((g["y1"] - xy[:, 1]) / g["res"]).astype(int), np.floor((xy[:, 0] - g["x0"]) / g["res"]).astype(int)


def snap(g, xy, far=SNAP_M):
    """The cell with the most area within `far` m of each point."""
    i, j = cell(g, xy)
    n = int(np.ceil(far / g["res"]))
    a, b = np.mgrid[-n : n + 1, -n : n + 1]
    ok = np.hypot(a, b) * g["res"] <= far
    a, b = a[ok], b[ok]
    ii, jj = i[:, None] + a, j[:, None] + b
    k = np.argmax(np.nan_to_num(g["area"][ii, jj]), 1)
    at = np.arange(len(i))
    return ii[at, k], jj[at, k]


def along(lines, step=5.0):
    """Points each `step` m along the lines."""
    return np.array([(p.x, p.y) for ln in lines.geometry if ln is not None and ln.length > 0 for p in (ln.interpolate(d) for d in np.arange(step / 2, ln.length, step))])


def upstream(g, i, j, metres):
    """The cell `metres` up the main stem, by the neighbour that drains here with the most area; stays where there is none."""
    nx, a = g["area"].shape[1], g["area"]
    out = []
    for y, x in zip(i, j, strict=True):
        far = 0.0
        while far < metres:
            up = [(a[y + p, x + q], y + p, x + q, (p * p + q * q) ** 0.5) for p, q in NEAR if g["down"][(y + p) * nx + x + q] == y * nx + x]
            if not up:
                break
            _, y, x, d = max(up)
            far += d * g["res"]
        out.append((y, x))
    return tuple(np.array(out).T)


def downstream(g, i, j, metres):
    nx, out = g["area"].shape[1], []
    for y, x in zip(i, j, strict=True):
        far, k = 0.0, y * nx + x
        while far < metres and g["down"][k] >= 0:
            d = g["down"][k]
            far, k = far + g["res"] * np.hypot(d // nx - k // nx, d % nx - k % nx), d
        out.append((k // nx, k % nx))
    return tuple(np.array(out).T)


def checked(job):
    heights, maps, place = job
    say, g = [f"\n{place}"], ground(heights, place)
    master, cut = gpd.read_file(f"{maps}/{place}_master.shp"), gpd.read_file(f"{maps}/{place}_geo.shp")
    xy = along(master)
    i, j = cell(g, xy)
    say.append(f"  heights missing within 100 m of the lines: {100 * np.mean([g['gone'][max(a - 50, 0) : a + 51, max(b - 50, 0) : b + 51].mean() for a, b in zip(i, j, strict=True)]):.0f} %; outlined {master.geometry.length.sum():.0f} m, cut channels {cut.geometry.length.sum():.0f} m; largest area on a line {g['area'][snap(g, xy)].max():.1f} ha")
    for need in (0.2, 0.5, 1.0):
        y, x = np.nonzero(g["area"] >= need)
        d = cKDTree(np.c_[g["x0"] + (x + 0.5) * g["res"], g["y1"] - (y + 0.5) * g["res"]]).query(xy)[0]
        say.append(f"  from the lines to a valley line of {need} ha: middle {np.median(d):.1f} m, nine tenths {np.percentile(d, 90):.0f}; within 5 m {100 * (d <= 5).mean():.0f} %, 10 m {100 * (d <= 10).mean():.0f}")
    best = max((np.median(np.log(g["area"][cell(g, xy + [dx, dy])])), dx, dy) for dx in range(-20, 21, 2) for dy in range(-20, 21, 2))
    say.append(f"  shift of all lines that finds most area: {best[1:]} m; middle area there {np.exp(best[0]):.2f} ha, {np.exp(np.median(np.log(g['area'][i, j]))):.2f} unmoved, {np.exp(np.median(np.log(g['area'][snap(g, xy)]))):.2f} snapped")
    # The tops of the outline: ends of lines that touch no other line.
    ends = np.array([p for ln in master.explode(index_parts=False).geometry for p in (ln.coords[0][:2], ln.coords[-1][:2])])
    alone = cKDTree(ends).query_ball_point(ends, 1.0, return_length=True) == 1
    a = g["area"][snap(g, ends)]
    tops = ends[alone & (a < a.max() * 0.7)]
    ratio = lambda q, at: q["area"][at] / q["slope"][at]  # noqa: E731
    at = snap(g, tops)
    base = ratio(g, at)
    say.append(f"  {len(tops)} tops; area, ha, {np.sort(g['area'][at]).round(2).tolist()}; slope {np.sort(g['slope'][at]).round(2).tolist()}")
    spread = lambda v: f"middle {np.exp(np.median(np.abs(np.log(v / base)))):.2f} times, nine tenths {np.exp(np.percentile(np.abs(np.log(v / base)), 90)):.2f}, all together {np.exp(np.median(np.log(v / base))):.2f}"  # noqa: E731
    for name, kw in {"cells of 4 m": {"res": 4}, "cells of 10 m": {"res": 10}, "error of 0.1 m": {"noise": 0.1}, "0.3 m": {"noise": 0.3}, "0.3 m, other draw": {"noise": 0.3, "seed": 1}, "no smoothing": {"smooth": 0}}.items():
        q = ground(heights, place, **kw)
        say.append(f"    area over slope by {name}: {spread(ratio(q, snap(q, tops)))}")
    for m in (10, 25):
        say.append(f"    {m} m up the valley: {spread(ratio(g, upstream(g, *at, m)))}; {m} m down: {spread(ratio(g, downstream(g, *at, m)))}")
    q = snap(g, tops, 3.0)
    say.append(f"    snapped within 3 m, not 10: {spread(ratio(g, q))}")
    return "\n".join(say)


def check(heights, maps):
    with ProcessPoolExecutor(6) as pool:
        for text in pool.map(checked, [(heights, maps, p) for p in PLACES]):
            print(text, flush=True)


# ---- the test ------------------------------------------------------------------------------------

LEAST_HA, NEAR_M = 0.1, 6.0  # valley cells drain this much or more; a valley cell is wet where a wet line passes within this
GAUGED = ("fnw37", "hb42", "cwt12")  # the first two judge; cwt12 is told beside them


def dates(maps, place):
    """The day of each survey that has a wet network, from the GPS clock of its channel heads."""
    out = {}
    for f in sorted(Path(maps).glob(f"{place}_streams_*.shp")):
        md = f.stem.split("_")[-1]
        days = {str(v)[:10] for v in gpd.read_file(f"{maps}/origin_{place}_{md}.shp")["DateTimeS"].dropna()}
        assert len(days) == 1 and days.copy().pop()[5:].replace("-", "") == md, (place, md, days)
        out[md] = days.pop()
    return out


def valley(heights, maps, place, **kw):
    """Every valley cell above the lowest mapped point: area, ha, slope, and metres of path to the next cell down."""
    g = ground(heights, place, **kw)
    ny, nx = g["area"].shape
    i, j = snap(g, along(gpd.read_file(f"{maps}/{place}_master.shp")))
    k = np.argmax(np.where(np.isfinite(g["slope"][i, j]), g["area"][i, j], 0))
    out = i[k] * nx + j[k]
    inside = np.zeros(ny * nx, bool)
    inside[out] = True
    a, down = g["area"].ravel(), g["down"]
    cells = np.flatnonzero((a >= LEAST_HA) & np.isfinite(g["slope"].ravel()))
    for c in cells[np.argsort(-a[cells], kind="stable")]:
        inside[c] |= down[c] >= 0 and inside[down[c]]
    c = cells[inside[cells]]
    d = np.maximum(down[c], 0)
    long = g["res"] * np.hypot(c // nx - d // nx, c % nx - d % nx)
    return {"area": a[c], "slope": g["slope"].ravel()[c], "m": np.where(c == out, g["res"], long), "xy": np.c_[g["x0"] + (c % nx + 0.5) * g["res"], g["y1"] - (c // nx + 0.5) * g["res"]]}


def wetted(v, maps, place):
    """(dates, cells), true where a mapped wet line passes; and the share of the mapped length that has a valley cell near."""
    wet, found = [], []
    for md in dates(maps, place):
        xy = along(gpd.read_file(f"{maps}/{place}_streams_{md}.shp"), 1.0)
        wet.append(cKDTree(xy).query(v["xy"])[0] <= NEAR_M)
        found.append((cKDTree(v["xy"]).query(xy)[0] <= NEAR_M).mean())
    return np.array(wet), np.array(found)


def cut(index, m, length):
    """The value of `index` over which cells of `m` metres add up to `length`."""
    o = np.argsort(-index, kind="stable")
    return index[o][min(np.searchsorted(np.cumsum(m[o]), length), len(o) - 1)]


def ranked(score, wet, m, on):
    """How often a wet metre has a higher score than a dry one, among cells `on`; ties count half."""
    s, w, y = score[on], m[on], wet[on]
    if not y.any() or y.all():
        return np.nan
    kinds, at = np.unique(s, return_inverse=True)
    up, no = np.bincount(at, w * y, len(kinds)), np.bincount(at, w * ~y, len(kinds))
    return float((up * (np.cumsum(no) - no / 2)).sum() / (up.sum() * no.sum()))


def overlap(a, b, m):
    return float(m[a & b].sum() / m[a | b].sum())


def order(v, wet):
    """By date, among cells wet on some dates and dry on others: how well each score, with nothing fitted, tells wet from dry. `others`: how many of the other dates each was wet."""
    turns = wet.any(0) & ~wet.all(0)
    scores = {"area over slope": lambda t: v["area"] / v["slope"], "area": lambda t: v["area"], "slope, flat first": lambda t: -v["slope"], "others": lambda t: wet.sum(0) - wet[t].astype(int)}
    return turns, {k: np.array([ranked(f(t), wet[t], v["m"], turns) for t in range(len(wet))]) for k, f in scores.items()}


def powers(q, length):
    return float(np.polyfit(np.log(q), np.log(length), 1)[0])


def size(v, wet, q, borrowed, index):
    """One T from the survey of middling flow, then foretold lengths and places for the other dates. T is q times the least `index` of a wet cell: mm a day x ha, over slope."""
    m, length = v["m"], (wet * v["m"]).sum(1)
    by_date = np.array([a * cut(index, m, b) for a, b in zip(q, length, strict=True)])
    mid = int(np.argsort(q)[len(q) // 2])
    rest = np.arange(len(q)) != mid
    low, high = np.argsort(q)[[1, -2]]
    n = np.log(by_date[high] / by_date[low]) / np.log(q[high] / q[low])  # T as a power of flow, from two surveys
    first = {"one T": q * 0 + by_date[mid], "T by two surveys": by_date[low] * (q / q[low]) ** n}
    told = {k: index >= (T / q)[:, None] for k, T in first.items()}
    told["same network"] = np.repeat(wet[[mid]], len(q), 0)
    told["one drained area"] = np.repeat((v["area"] >= cut(v["area"], m, length[mid]))[None], len(q), 0)
    told["power of flow, by area"] = np.array([v["area"] >= cut(v["area"], m, length[mid] * (x / q[mid]) ** borrowed) for x in q])
    out = {}
    for k, w in told.items():
        use = rest if k != "T by two surveys" else ~np.isin(np.arange(len(q)), [low, high])
        out[k] = (float(np.exp(np.abs(np.log((w * m).sum(1) / length))[use].mean())), float(np.mean([overlap(w[t], wet[t], m) for t in np.flatnonzero(use)])))
    return by_date, mid, float(n), out


def report(place, v, wet, q, borrowed):
    for name, index in {"area over slope": v["area"] / v["slope"], "area alone": v["area"]}.items():
        T, mid, n, out = size(v, wet, q, borrowed, index)
        print(f"  {place}, {name}: T by date in order of flow, over the middling date's {(T[np.argsort(q)] / T[mid]).round(2).tolist()}; most over least {T.max() / T.min():.1f}; T goes as flow to {n:.2f}")
        for k, (miss, same) in out.items():
            print(f"    {k:24} length out by {miss:.2f} times, overlap {same:.2f}")


def known(heights, maps):
    """A T that is known, and one that goes as flow to a half, on two catchments' ground; the wet cells moved 6 m or so by a wrong area, a third of it, alike over some 30 cells."""
    q = np.array([0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0])
    for place in GAUGED[:2]:
        v = valley(heights, maps, place)
        index = v["area"] / v["slope"]
        T = np.quantile(index, 0.6)
        for power in (0.0, 0.5):
            for blur in (0.0, 0.33):
                e = np.random.default_rng(0).normal(size=len(index))
                e = e[cKDTree(v["xy"]).query(v["xy"], 30)[1]].mean(1) * 30**0.5
                wet = index * np.exp(blur * e) >= (T * (q / q[3]) ** power / q)[:, None]
                print(f"\nT as flow to {power}, area out by {blur}")
                report(place, v, wet, q, 0.3)
                print("   ", {k: round(float(np.nanmean(x)), 2) for k, x in order(v, wet)[1].items()})


def one_place(job):
    heights, maps, place, kw = job
    v = valley(heights, maps, place, **kw)
    return place, v, *wetted(v, maps, place)


def score(heights, maps, gauges):
    with ProcessPoolExecutor(6) as pool:
        for name, kw in {"cells of 2 m": {}, "cells of 5 m": {"res": 5}, "0.3 m of error": {"noise": 0.3}}.items():
            got = {p: (v, w, s) for p, v, w, s in pool.map(one_place, [(heights, maps, p, kw) for p in PLACES])}
            print(f"\n{name}. Order test: a wet metre above a dry one, among those that turn; mean of the dates")
            for p, (v, wet, found) in got.items():
                turns, by = order(v, wet)
                gain = by["area over slope"] - by["area"]
                print(f"  {p}: valley lines {v['m'].sum():.0f} m, turning {v['m'][turns].sum():.0f}, wet always {v['m'][wet.all(0)].sum():.0f}; mapped length with a valley line near {found.min():.2f} to {found.max():.2f};", {k: round(float(np.nanmean(x)), 2) for k, x in by.items()}, f"slope adds {np.nanmean(gain):+.3f}, by date {gain.round(2).tolist()}")
            q = {}
            for p in GAUGED:
                daily = dict(ln.strip().split(",") for ln in open(f"{gauges}/daily-runoff-{p}.csv").readlines()[1:])
                q[p] = np.array([float(daily[d]) for d in dates(maps, p).values()])
            length = {p: (got[p][1] * got[p][0]["m"]).sum(1) for p in GAUGED}
            own = {p: powers(q[p], length[p]) for p in GAUGED}
            print("  Size test. Flow by date, mm a day", {p: x.round(2).tolist() for p, x in q.items()}, "; length goes as flow to", {p: round(x, 2) for p, x in own.items()})
            for p in GAUGED:
                report(p, *got[p][:2], q[p], np.mean([x for k, x in own.items() if k != p]))


def after(heights, maps, gauges):
    """On two tellings that do not lean on valleys that never run: T by length on ever-wet cells alone, and T at each day's own channel heads, joined from day to day where they stand within 100 m."""
    for place in PLACES:
        g, v = ground(heights, place), valley(heights, maps, place)
        wet, _ = wetted(v, maps, place)
        days, index, ever = dates(maps, place), v["area"] / v["slope"], wet.any(0)
        length = (wet * v["m"]).sum(1)
        pieces = []
        for md in days:
            f = gpd.read_file(f"{maps}/{place}_streams_{md}.shp")
            parts = gpd.GeoSeries([f.geometry.buffer(0.5).union_all()]).explode(index_parts=False)
            pieces.append(len(parts))
        print(f"\n{place}: wet length by day, m {length.round().astype(int).tolist()}, separate wet pieces {pieces}")
        if place not in GAUGED:
            continue
        daily = dict(ln.strip().split(",") for ln in open(f"{gauges}/daily-runoff-{place}.csv").readlines()[1:])
        q = np.array([float(daily[d]) for d in days.values()])
        o = np.argsort(q)
        T = np.array([a * cut(index[ever], v["m"][ever], b) for a, b in zip(q, length, strict=True)])
        print(f"  flow {q[o].round(2).tolist()}; most over least {q.max() / q.min():.0f}; ever-wet cells alone, T in order of flow {(T[o] / T[o][3]).round(2).tolist()}, most over least {T.max() / T.min():.1f}")
        heads = []
        for t, md in enumerate(days):
            p = gpd.read_file(f"{maps}/origin_{place}_{md}.shp").geometry
            xy = np.array([(a.x, a.y) for a in p])
            at = snap(g, xy, 5.0)
            heads.append(np.c_[xy, q[t] * g["area"][at] / g["slope"][at], np.full(len(xy), t)])
        first, ratios, moved = heads[o[3]], [], []
        for x, y, value, _ in first:
            line = [value]
            for h in heads:
                d = np.hypot(h[:, 0] - x, h[:, 1] - y)
                if h is not first and d.min() <= 100:
                    line.append(h[d.argmin(), 2])
                    moved.append(d.min())
            if len(line) >= 5:
                ratios.append(max(line) / min(line))
        print(f"  heads of the middling day found on four other days or more: {len(ratios)} of {len(first)}; T of each, most over least, {np.sort(ratios).round(1).tolist()}; they moved {np.median(moved):.0f} m in the middle, nine tenths {np.percentile(moved, 90):.0f}")


if __name__ == "__main__":
    t = time.time()
    {"check": check, "known": known, "score": score, "after": after}[sys.argv[1]](*sys.argv[2:])
    print(f"{time.time() - t:.0f} s")
