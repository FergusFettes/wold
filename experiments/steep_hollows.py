"""Paired national sensitivity on the build sample. No peat observations.
uv run python experiments/steep_hollows.py hills [--rounded]
uv run python experiments/steep_hollows.py DATA PROCESSES [SQUARES] [--valleys]
Without --valleys the paired run reproduces the original convergent comparison.
DATA holds raw/os_terrain50, rivers/britain-recorded-3f8ee24f.npz, natural and out/{in,ways}.npz as in pan_nation.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pan_nation as pan
from wold import habitat
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import os_terrain50


def spurs(slope, angle, shift, *, rounded=False):
    """Mean ways on the central 1200 m square, in metres, coarse to fine."""
    from scipy.ndimage import distance_transform_edt

    t = np.radians(angle)
    rows = []
    for res in (50, 25, 12.5):
        y, x = np.mgrid[-2400:2400:res, -2400:2400:res]
        across = x * np.cos(t) + y * np.sin(t) + shift
        along = y * np.cos(t) - x * np.sin(t)
        z = slope * 600 / (2 * np.pi) * np.cos(across * 2 * np.pi / 600) - 0.08 * along
        if rounded:
            z = z.round(1)  # sensitivity to storing heights in decimetres
        area = habitat.drained_km2(z, res)
        none = np.zeros_like(z, bool)
        old = habitat.hollows(z, none, none, area, res)
        peak = habitat.hollows(z, none, none, area, res, convergent=True)
        valley = habitat.hollows(z, none, none, area, res, valleys=True)
        strong = none.copy()
        low = none.copy()
        for a, b, high, bottom in ((area, z, strong, low), (area.T, z.T, strong.T, low.T)):
            high[1:-1] |= a[1:-1] > 2 * np.maximum(a[:-2], a[2:])
            bottom[1:-1] |= b[1:-1] < np.minimum(b[:-2], b[2:])
        centre = (x >= -600) & (x < 600) & (y >= -600) & (y < 600)

        def way(channel):
            if not channel.any():
                return habitat.P["hollow_far_m"]
            distance = res * np.maximum(0.5, distance_transform_edt(~channel)[centre])
            return np.minimum(distance, habitat.P["hollow_far_m"]).mean()

        exact = np.abs(across[centre] % 600 - 300).mean()
        rows.append([exact, way(old), way(peak), way(old & strong), way(peak & low), way(valley)])
    return np.array(rows).T


def hills(*, rounded=False):
    names = ("exact", "old", "peak", "double", "low", "valley")
    misses = np.zeros((len(names), 2), int)
    print("angle,slope,shift,rule,m50,m25,m12.5,ratio")
    for angle in range(0, 46, 5):
        for slope in (0.2, 0.35, 0.4, 0.5, 0.6, 0.7):
            for shift in (0, 6.25, 12.5, 25):
                means = spurs(slope, angle, shift, rounded=rounded)
                misses[:, 0] += means.max(1) > 1.1 * means.min(1)
                misses[:, 1] += (np.abs(means / means[0] - 1) > 0.1).any(1)
                for name, ways in zip(names, means, strict=True):
                    print(angle, slope, shift, name, *ways, ways.max() / ways.min(), sep=",")

    print("rule,ratio misses,geometry misses", file=sys.stderr)
    for name, counts in zip(names, misses, strict=True):
        print(name, *counts, sep=",", file=sys.stderr)


def pair(z, line, *, valleys):
    """5 km margin. Use all land pixels to represent the square's free ground."""
    area = habitat.drained_km2(z, 50, line)
    result = []
    for changed in (False, True):
        channel = habitat.hollows(z, np.zeros_like(line), line, area, 50, convergent=changed, valleys=changed and valleys)
        parts = habitat.fifths(z, np.ones_like(z), channel, 50, 20)
        result.append([parts[k][5, 5] for k in ("part_to_hollow", "part_drain", "part_slope")])
    return result


def terrain(data, at, workers, valleys):
    z = os_terrain50(Raw([Path("data/raw"), data / "raw"], download=False), Grid("EPSG:27700", 50, *pan.BRITAIN))
    line = np.zeros(z.shape, bool)
    line.ravel()[np.load(data / "rivers/britain-recorded-3f8ee24f.npz")["cell"]] = True
    z, line = np.pad(z, 100, constant_values=np.nan), np.pad(line, 100)

    def boxes(a):
        for r, c in at.astype(int) * 20:
            yield a[r:r + 220, c:c + 220]

    compare = partial(pair, valleys=valleys)
    compare(next(boxes(z)), next(boxes(line)))  # compile once before forking
    with ProcessPoolExecutor(workers) as pool:
        return np.array(list(pool.map(compare, boxes(z), boxes(line), chunksize=16)))


def prepare(data, workers, count, valleys):
    path, store = data / "out/in.npz", data / "natural"
    q, w = np.load(pan.peat_sample.PICKED), np.load(data / "out/ways.npz")
    at, s = q["at"][:count], q["square"][:count]
    assert np.array_equal(w["at"][:count], at)
    with np.load(path) as z:
        assert np.array_equal(z["at"][s], at)
        np.savez("weather.npz", at=at, k_pr=z["k_pr"][s], k_pet=z["k_sun"][s], p_to_channel=w["undug"][:count])
    r, c = at.T
    fields = pan.fetch(pan.BRITAIN, "open", store).fields
    np.savez("units.npz", **{k: np.nan_to_num(fields[k], nan=255).astype("u1") for k in ("rock_unit", "drift_unit")})
    free = np.nan_to_num(fields["site_fraction[class]"][r, c])[:, 3:].sum(1)
    clay = np.isin(np.nan_to_num(pan.before(store)["superficial_class"][r, c]).astype(int), [pan.SUPERFICIAL.index(k) for k in pan.CLAYEY])
    # Each terrain worker counts the shared national grid against the memory limit.
    parts = terrain(data, at, min(workers, 5), valleys)
    print("squares, mean way by arm", len(s), np.nanmean(parts[:, :, 0], axis=(0, 2)), flush=True)
    return path, s, free, clay, parts


def main(data, workers, count, valleys):
    path, s, free, clay, parts = prepare(data, workers, count, valleys)
    # Weather is shared across places. Reuse a growth only when all
    # inputs match within the same seed, including the slope for tight rock.
    changed = (parts[:, 0] != parts[:, 1]).any(axis=1)
    print("changed fifths", (changed & np.isfinite(parts[:, 0, 0])).sum(), flush=True)
    for seed in range(3):
        shares = []
        bog = np.zeros_like(parts[:, 0, 0])
        for way, drain, slope in parts.transpose(1, 2, 0, 3):
            tight = pan.peat_ground.tight("weather.npz", "units.npz", np.arange(len(s)), slope=slope)
            run = np.isfinite(way) & (changed if shares else True)
            jobs, indices = [], []
            for soil in ("tight", "free"):
                row, col = np.nonzero((tight == (soil == "tight")) & run)
                for b in np.array_split(np.arange(len(row)), 1 + len(row) // 500):
                    if len(b):
                        i, j = row[b], col[b]
                        indices.append((i, j))
                        jobs.append((path, s[i], way[i, j], drain[i, j] * way[i, j], clay[i], soil, "sun", "working", seed))
            if not shares and seed == 0:
                with ProcessPoolExecutor(1) as warm:
                    warm.submit(pan.one, jobs[0]).result()
            with ProcessPoolExecutor(workers) as pool:
                for ix, result in zip(indices, pool.map(pan.one, jobs), strict=True):
                    bog[ix] = result[-1]
            shares.append(free * (bog >= pan.peat.BOG_M).mean(1))
        a, b = shares
        print(seed, "percent old new delta", 100*a.mean(), 100*b.mean(), 100*(b-a).mean(), "gain loss", (b>a).sum(), (b<a).sum(), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] in (["hills"], ["hills", "--rounded"]):
        hills(rounded="--rounded" in sys.argv)
        sys.exit()
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("workers", type=int)
    parser.add_argument("count", nargs="?", type=int)
    parser.add_argument("--valleys", action="store_true")
    main(**vars(parser.parse_args()))
