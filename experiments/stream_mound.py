"""Building #18: which ground is tight, judged by height over the undug stream and not by the slope underfoot (stream_mound.yaml).

uv run python experiments/stream_mound.py ground STORE LINES PIECES.npz OUT.npz PROCESSES [squares=N]     PIECES of burns_old.py `pieces`; WOLD_RAW_PATH set; no peat map read
uv run python experiments/stream_mound.py check IN STORE WAYS COUNTRIES GROUND.npz                        is it the same ground? No peat map read
uv run python experiments/stream_mound.py score IN STORE WAYS COUNTRIES GROUND.npz TILL HD WARM SEEDS     as for rock_capacity.py; nothing is grown

The old test lets each fifth shed the year's spare rain R if T x slope / L is over it, with L twice the square's mean way to a stream.
Here the water under a slope between a stream and its divide stands at most R x (2 L - x) / (2 T) over that stream at x m from it (Dupuit's mound). Ground is tight
where that is over the height the ground has. At the stream the two are one rule; on a flat top far above its stream the old one sees the flat and this one the height."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import peat_sample

RES, PAD, SPOT = 50.0, 30, 100.0  # m; pixels round a square; m between the spots of burns_low.py, for the check
CUTS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])  # where in a fifth its fall is read, so that part of it can be tight


def fall(high, x, half):
    """Height over the stream for the mound's shape, 1/m: times T, m2 a day, it is the most rain that can be let through. `half`: way from stream to divide."""
    half = np.maximum(half, x)
    return np.maximum(high, 0) / (x * (half - x / 2))


def _square(args):
    from peat_streams import gathered
    from scipy.ndimage import distance_transform_edt

    from wold.habitat import hollows
    from wold.rivers import directions

    path, i, a, b, free, x, high, way = args
    dem, river = np.load(path + "-dem.npy", mmap_mode="r"), np.load(path + "-river.npy", mmap_mode="r")
    t, s = max(a * 20 - PAD, 0), max(b * 20 - PAD, 0)
    box = (slice(t, a * 20 + 20 + PAD), slice(s, b * 20 + 20 + PAD))
    mine = (slice(a * 20 - t, a * 20 - t + 20), slice(b * 20 - s, b * 20 - s + 20))
    raw, lines = np.array(dem[box]), np.array(river[box])
    z = np.nan_to_num(raw)
    none = np.zeros(z.shape, bool)
    on = hollows(raw, none, lines, gathered(directions(z, none), z) * 0.0025, RES)
    far = RES * np.maximum(distance_transform_edt(~on), 0.5) if on.any() else np.full(z.shape, PAD * RES)
    steep = np.nan_to_num(np.hypot(*np.gradient(z, RES)))[mine].ravel()
    far, land = far[mine].ravel(), (np.isfinite(raw) & ~lines)[mine].ravel()
    # Water, bank and floodplain are no part of the fifths: leave out the ground least above its stream until the store's share is left.
    order = np.argsort(np.where(land, high, -np.inf), kind="stable")
    keep = land.copy()
    keep[order[: round((1 - free) * 400)]] = False
    if keep.sum() < 5:
        return i, None
    k = np.flatnonzero(keep)
    k = k[np.argsort(steep[k] / far[k], kind="stable")]
    f = fall(high, x, 2 * way)
    out = [(steep[g].mean(), far[g].mean(), x[g].mean(), high[g].mean(), *np.quantile(f[g], CUTS)) for g in np.array_split(k, 5)]
    return i, np.array(out)


def ground(store, lines, pieces, out, processes, *more):
    from burns import UPLAND_M
    from burns_low import NORTH_KM, RULE, Map
    from burns_old import course
    from scipy.spatial import cKDTree

    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.sources import Raw
    from wold.sources.terrain import os_terrain50
    from wold.store import fetch

    at = np.load(peat_sample.PICKED)["at"]
    few = [int(v.split("=")[1]) for v in more]
    some = np.sort(np.random.default_rng(1).permutation(len(at))[: (few or [None])[0]])
    f = fetch(BRITAIN, "open", store).fields
    r, c = at.T
    upland, free = f["elevation"][r, c] > UPLAND_M, np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)
    made = out + "-ways.npz"
    np.savez(made, at=at, upland=upland)
    m, line = Map(pieces, made), course(lines)
    p, z = m.z["at"], m.z
    north = 1230 - r > NORTH_KM
    trees = {  # as pan_nation.py `streams` has them: the map's streams but those wholly in peat; those without ditches; the river lines
        "upland": (upland, np.concatenate([line, z["shore"], p[~(z["in_peat"] & ~z["on_lines"])[z["which"]]]])),
        "low north": (~upland & north, np.concatenate([line, z["shore"], p[~(m.cut(*RULE) & ~z["on_lines"])[z["which"]]]])),
        "low south": (~upland & ~north, line),
    }
    dem = os_terrain50(Raw.default(download=False), Grid("EPSG:27700", RES, *BRITAIN)).astype("f4")
    river = np.zeros(dem.shape, bool)
    with np.load(lines) as q:
        river.ravel()[q["cell"]] = True
    np.save(out + "-dem.npy", dem)
    np.save(out + "-river.npy", river)
    k = np.arange(RES / 2, 1000, RES)
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    s = np.arange(SPOT / 2, 1000, SPOT)
    sy, sx = (v.ravel() for v in np.meshgrid(s, s, indexing="ij"))
    t, got = time.time(), np.full((len(at), 5, 4 + len(CUTS)), np.nan, "f4")
    way = np.full(len(at), np.nan)
    with ProcessPoolExecutor(int(processes)) as pool:
        for name, (on, points) in trees.items():
            tree, here = cKDTree(points, balanced_tree=False, compact_nodes=False), np.intersect1d(np.flatnonzero(on), some)
            east = lambda d, here=here: (at[here, 1, None] * 1000 + d).ravel()  # noqa: E731
            top = lambda d, here=here: (BRITAIN[3] - at[here, 0, None] * 1000 - d).ravel()  # noqa: E731
            way[here] = np.minimum(tree.query(np.stack([east(sx), top(sy)], 1), workers=-1)[0], 5000).reshape(len(here), -1).mean(1)
            x, near = tree.query(np.stack([east(dx), top(dy)], 1), workers=-1)
            px, py = points[near].T
            i, j = (np.clip(v.astype(int), 0, n - 1) for v, n in (((BRITAIN[3] - py) // RES, dem.shape[0]), (px // RES, dem.shape[1])))
            own = dem[(at[here, 0, None] * 20 + (dy // RES).astype(int)).ravel(), (at[here, 1, None] * 20 + (dx // RES).astype(int)).ravel()]
            high = np.nan_to_num(own - np.nan_to_num(dem[i, j])).reshape(len(here), -1)
            x = np.clip(x, RES / 2, 5000).reshape(len(here), -1)
            jobs = [(out, n, *at[n], free[n], x[q], high[q], way[n]) for q, n in enumerate(here)]
            for n, v in pool.map(_square, jobs, chunksize=20):
                if v is not None:
                    got[n] = v
            print(f"{name}: {len(here):,} squares, {len(points):,} points, {time.time() - t:.0f} s", flush=True)
    np.savez_compressed(out, at=at, way=way, slope=got[..., 0], far=got[..., 1], x=got[..., 2], high=got[..., 3], fall=got[..., 4:])


if __name__ == "__main__":
    {"ground": ground}[sys.argv[1]](*sys.argv[2:])
