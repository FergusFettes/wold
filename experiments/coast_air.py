"""What the river map's coast would carry with the store's air on it (experiments/coast_air.yaml, issue 230).

uv run python experiments/coast_air.py forecast STORE LINES     from the old lines and the store alone; no new line is cut, no flow of a gauge is read
uv run python experiments/coast_air.py lines FOLDER flat|carried [stem|lowest]     cuts the national lines, never over a file that is there
uv run python experiments/coast_air.py result STORE PUBLISHED AGAIN FLAT CARRIED
uv run python experiments/coast_air.py drains FLAT CARRIED D8
uv run python experiments/coast_air.py sea STORE LINES LINES..."""

import csv
import sys
from pathlib import Path

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from wold import habitat, rivers
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.climate import hadukgrid
from wold.store import fetch

DATA = Path(__file__).parents[1] / "checks/data"
YEAR_MM = rivers.YEAR_S / 1000  # 1 m3/s in a year, as mm over 1 km2
MOST_KM2 = 5.0
NEAR_M, ALIKE = 1500.0, 1.5  # as checks/rivers_data.py puts a gauge on the lines


@nb.njit
def down_the_line(own, down):
    """Each pixel's own water and all that comes from above; a pixel stands before the one it drains to."""
    out = own.copy()
    for i in range(down.size):
        if down[i] >= 0:
            out[down[i]] += out[i]
    return out


def own_land(n):
    """km2 that reach each pixel without passing another. A river that goes on past a stretch at sea (rivers.ashore) starts there with all its basin; over MOST_KM2, none of it is counted."""
    above = np.zeros(n.cell.size)
    on = n.down >= 0
    np.add.at(above, n.down[on], n.area_km2[on].astype(float))
    out = np.maximum(n.area_km2 - above, 0)
    return np.where(out > MOST_KM2, 0.0, out)


def square_of(n):
    """Row and column of each pixel's square of 1 km."""
    return n.cell // 13_200 // 20, n.cell % 13_200 // 20


def build_gauges(n):
    """Build gauges by where they are and what they drain, no flow read: ids and pixels."""
    rows = [r for r in csv.DictReader(open(DATA / "river_gauges.csv")) if r["part"] == "build"]
    big = np.flatnonzero(n.area_km2 > min(float(r["area_km2"]) for r in rows) / ALIKE)
    near = cKDTree(np.c_[n.x[big], n.y[big]]).query_ball_point([(float(r["easting"]), float(r["northing"])) for r in rows], NEAR_M)
    out = []
    for r, at in zip(rows, near, strict=True):
        if at:
            miss = np.abs(np.log(n.area_km2[big[at]] / float(r["area_km2"])))
            if miss.min() <= np.log(ALIKE):
                out.append((r["id"], big[at][miss.argmin()]))
    return [i for i, _ in out], np.array([p for _, p in out])


def told(name, was, now, km2):
    """How far pixels move, by what they drain."""
    for lo, hi in ((1, 10), (10, 100), (100, 1e9)):
        on = (km2 >= lo) & (km2 < hi)
        more = now[on] / np.maximum(was[on], 1e-12) - 1
        w = rivers.bankfull_width(now[on]) - rivers.bankfull_width(was[on])
        up = np.abs(more) > 0.01
        print(f"  {name}, {lo} to {hi:g} km2: {on.sum():9,} pixels, {100 * up.mean():5.1f} % move by over 1 %; those by {np.percentile(more[up], [10, 50, 90]).round(2) if up.any() else '-'}, bank width by {np.percentile(w[up], [10, 50, 90]).round(2) if up.any() else '-'} m")


def forecast(store, lines):
    f, n = fetch(BRITAIN, "open", store).fields, rivers.Network.load(lines)
    had = np.isfinite(hadukgrid(Raw.default(download=False), rivers.Grid("EPSG:27700", 1000.0, *BRITAIN))["tas"]).all(-1)
    land = np.nan_to_num(f["land_fraction"]) > 0
    q = np.where(land, habitat.runoff(f["pr"].astype(float), np.where(np.isfinite(f["pet_sun"]), f["pet_sun"], 0).astype(float)), np.nan)
    r, c = square_of(n)
    lacks, by = ~had[r, c], own_land(n)
    coast = lacks & land[r, c]
    print(f"{n.cell.size:,} pixels; {coast.sum():,} on land squares without air, {(lacks & ~land[r, c]).sum():,} on squares the store has no land in. Own land there {by[coast].sum():,.0f} and {by[lacks & ~land[r, c]].sum():,.0f} km2")
    extra = down_the_line(np.where(coast, by * (np.where(coast, q[r, c], 0) - habitat.P["runoff_unknown_mm"]), 0) / YEAR_MM, n.down)
    was, reached = n.mean.astype(float), down_the_line(np.where(lacks, by, 0.0), n.down) > 0
    now = was + extra
    out = n.down < 0
    print(f"water to the sea, more by {extra[out].sum():+.1f} m3/s: {np.where(coast, by * np.nan_to_num(q[r, c]), 0).sum() / YEAR_MM:.1f} where {by[coast].sum() * habitat.P['runoff_unknown_mm'] / YEAR_MM:.1f} ran. Pixels that no such square drains to: {(~reached).sum():,}, 0 change")
    told("on the coast squares", was[coast], now[coast], n.area_km2[coast])
    told("all pixels", was, now, n.area_km2)
    big = np.flatnonzero(out & (n.area_km2 >= 10) & (np.abs(extra) > 0.01 * was))
    print(f"mouths of 10 km2 or more: {(out & (n.area_km2 >= 10)).sum():,}, {big.size:,} by over 1 %, {(np.abs(extra[big]) > 0.1 * was[big]).sum():,} by over 10 %")
    ids, at = build_gauges(n)
    share = down_the_line(np.where(lacks, by, 0.0), n.down)[at] / n.area_km2[at]
    move = extra[at] / was[at]
    print(f"build gauges on the lines: {len(ids)}; {(share == 0).sum()} drain no such square. The rest, by most: " + ", ".join(f"{ids[i]} {100 * move[i]:+.2f} % ({100 * share[i]:.2f} % of its land)" for i in np.argsort(-np.abs(move)) if share[i] > 0))


def lines(folder, coast, beds="stem"):
    """The national lines one way, on the flow directions kept in the folder. Up to 16 GB of memory."""
    folder, raw = Path(folder), Raw.default(download=False)
    folder.mkdir(parents=True, exist_ok=True)
    n = rivers.cut(raw, kept=folder / "britain.d8.npy", waits="recorded", coast=coast, beds=beds)
    out = folder / f"britain-recorded-{coast}-{beds}-{n.name()}.npz"
    if not out.exists():
        n.save(out)
    print(out.name, flush=True)


def parts(name, old, n):
    print(name)
    for k in ("cell", "down", "area_km2", "z", "floor", "reach", "slope", "flow"):
        a, b = getattr(old, k), getattr(n, k)
        print(f"  {k}: " + ("the same to the bit" if np.array_equal(a, b) else f"{(a != b).reshape(len(a), -1).any(1).sum():,} pixels differ"))


def result(store, published, again, flat, carried):
    """The old way cut again beside the published lines; then the coast's weather alone, beds by today's rule on both sides; and the build gauges."""
    was, old, n = (rivers.Network.load(p) for p in (published, flat, carried))
    print(f"published {was.name()}, cut again by the old ways {rivers.Network.load(again).name()}, flat {old.name()}, carried {n.name()}")
    parts("published against flat, the beds of issue 109", was, old)
    parts("flat against carried, the coast alone", old, n)
    f = fetch(BRITAIN, "open", store).fields
    had = np.isfinite(hadukgrid(Raw.default(download=False), rivers.Grid("EPSG:27700", 1000.0, *BRITAIN))["tas"]).all(-1)
    land = np.nan_to_num(f["land_fraction"]) > 0
    r, c = square_of(n)
    lacks, by = ~had[r, c], own_land(n)
    # a start past a stretch at sea has a basin nobody can follow here, so it counts as reached
    above = np.zeros(n.cell.size)
    np.add.at(above, n.down[n.down >= 0], n.area_km2[n.down >= 0].astype(float))
    reached = down_the_line(np.where(lacks | (n.area_km2 - above > MOST_KM2), 1.0, 0.0), n.down) > 0
    moved = (old.flow != n.flow).any(1)
    print(f"flow moves on {moved.sum():,} pixels, {(moved & ~reached).sum():,} of them where no such square is known to drain; slope moves on {(old.slope != n.slope).sum():,}, {((old.slope != n.slope) & ~reached).sum():,} of them there")
    was, now, coast = old.mean.astype(float), n.mean.astype(float), lacks & land[r, c]
    told("on the coast squares", was[coast], now[coast], n.area_km2[coast])
    told("all pixels", was, now, n.area_km2)
    up = coast & (np.abs(now / was - 1) > 0.01)
    print(f"  of the {up.sum():,} on the coast that move by over 1 %, {100 * (now[up] < was[up]).mean():.0f} % lose water; bankfull width by over 0.5 m on {(np.abs(rivers.bankfull_width(now) - rivers.bankfull_width(was)) > 0.5).sum():,} pixels")
    small = coast & (n.area_km2 < 10) & (by > 0)
    for name, v in (("before", old), ("after", n)):
        m = v.flow[small].mean(0)
        print(f"  months of small coast rivers over their mean, {name}: {(m / m.mean()).round(2)}")
    out = (n.down < 0) & (n.area_km2 >= 10)
    more = np.abs(now[out] / was[out] - 1)
    print(f"mouths of 10 km2 or more: {out.sum():,}, {(more > 0.01).sum():,} by over 1 %, {(more > 0.1).sum():,} by over 10 %")
    ids, at = build_gauges(n)
    gone = (old.flow[at] != n.flow[at]).any(1)
    print(f"build gauges on the lines: {len(ids)}; {(~gone).sum()} the same to the bit in every month. The rest: " + ", ".join(f"{ids[i]} {100 * (now[at[i]] / was[at[i]] - 1):+.3f} %" for i in np.flatnonzero(gone)))


def drains(flat, carried, d8):
    """Which pixels any changed square reaches, by the lines' own flow directions: water let fall on those squares alone. Up to 8 GB."""
    from wold.grid import Grid
    from wold.sources.ground import bare_chalk, bgs625k
    from wold.sources.terrain import os_terrain50

    old, n, raw = rivers.Network.load(flat), rivers.Network.load(carried), Raw.default(download=False)
    cells = Grid("EPSG:27700", 1000.0, *BRITAIN)
    z = os_terrain50(raw, Grid("EPSG:27700", rivers.RES, *BRITAIN)).astype("float32")
    ground = np.stack([(z[i * 20:i * 20 + 20] > 0).reshape(20, 660, 20).any((0, 2)) for i in range(1230)])
    changed = ground & ~np.isfinite(hadukgrid(raw, cells)["tas"]).all(-1)
    wet = rivers.network(z, np.load(d8), np.broadcast_to(changed.astype(float), (12, *changed.shape)), BRITAIN, 20, chalk=bare_chalk(bgs625k(raw, cells)))
    order = np.argsort(wet.cell)
    at = order[np.searchsorted(wet.cell[order], n.cell)]
    assert np.array_equal(wet.cell[at], n.cell)
    reached, moved = wet.flow[at, 0] > 0, (old.flow != n.flow).any(1)
    print(f"by the flow directions: {changed.sum():,} squares have new weather and {reached.sum():,} pixels drain some of them; flow moves on {moved.sum():,}, {(moved & ~reached).sum():,} of them where none drains")
    ids, g = build_gauges(n)
    km2 = wet.flow[at[g], 0] * (rivers.YEAR_S / 12) / 1000  # 1 mm a month over 1 km2
    print("build gauges that drain some: " + ", ".join(f"{ids[i]} {km2[i]:.4f} km2 of {n.area_km2[g[i]]:.0f}, {'moves' if moved[g[i]] else 'does not move'}" for i in np.flatnonzero(reached[g])) + f"; that move and drain none: {(moved[g] & ~reached[g]).sum()}")


def sea(store, *lines):
    """Where the past sea backs up the rivers by each set of lines, against the first."""
    from wold.history.sea import behind

    f, raw = fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    at = np.argwhere((np.nan_to_num(f["land_fraction"]) > 0) & np.isfinite(f["slope"]))
    first, *rest = (behind(p, raw, at) for p in lines)
    for p, b in zip(lines[1:], rest, strict=True):
        print(f"the past sea by {Path(p).stem} against {Path(lines[0]).stem}, {len(at):,} squares: " + ("the same to the bit" if all(np.array_equal(getattr(first, k), getattr(b, k)) for k in ("z", "sill", "far", "levels")) else ""))
        for age in (0, 3000, 6000, 9000):
            x, y = first(age) > 0, b(age) > 0
            print(f"  {age} years ago: reaches {x.sum():,} and {y.sum():,}, not the same squares on {(x != y).sum():,}")


if __name__ == "__main__":
    {"forecast": forecast, "lines": lines, "result": result, "drains": drains, "sea": sea}[sys.argv[1]](*sys.argv[2:])
