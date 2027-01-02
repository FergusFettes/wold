"""Building #18: routed Dupuit mound geometry for tight ground, and Wales 200-400 m cross-check (routed_mound.yaml).

uv run python experiments/routed_mound.py ground STORE LINES PIECES.npz OUT.npz PROCESSES [squares=N]
uv run python experiments/routed_mound.py field STORE LINES PIECES.npz BESIDE OUT.npz PROCESSES
uv run python experiments/routed_mound.py pits IN STORE FIELD.npz LANDIS_FOLDER [OLD_FIELD.npz]
uv run python experiments/routed_mound.py wales IN STORE WAYS COUNTRIES OLD_GROUND.npz TILL HD WARM SEEDS LANDIS_FOLDER
uv run python experiments/routed_mound.py score IN STORE WAYS COUNTRIES ROUTED.npz OLD_GROUND.npz TILL HD WARM SEEDS [LANDIS_FOLDER]

Fixes stream_mound.py's Euclidean nearest-stream lookup, which looked uphill or across ridges (11.5% of E&W hill
pixels negative, down to -19.1 m) and zeroed out pixels on narrow upland burns (fall == 0 on 22% of Welsh hill cuts),
by routing downhill along D8 flow directions (`wold.habitat.routed_mound`) and using the exact x -> 0 limit
`slope / L` on burn pixels (`wold.habitat.mound_fall`). Only build splits (`part == 1`, `*.build.jsonl`) are read.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
import rock_capacity
import stream_mound as sm
import tight_leak
import till_side
from finer_peat import right

from wold.habitat import mound_fall, routed_mound
from wold.history import peat
from wold.sources.ground import ROCK_UNITS, flows

RES, PAD, FIELD_PAD, SPOT = 50.0, 30, 40, 100.0
CUTS = sm.CUTS
TILE_PX = 2000  # 100 km at 50 m


def _burn_points(shape: tuple[int, int], points: np.ndarray, top_y: float) -> np.ndarray:
    """Rasterize (x, y) British National Grid points onto a 50 m mask of `shape`."""
    mask = np.zeros(shape, bool)
    r = np.clip(((top_y - points[:, 1]) // RES).astype(int), 0, shape[0] - 1)
    c = np.clip((points[:, 0] // RES).astype(int), 0, shape[1] - 1)
    mask[r, c] = True
    return mask


def _square(args):
    import pyflwdir
    from peat_streams import gathered
    from scipy.ndimage import distance_transform_edt

    from wold.habitat import hollows
    from wold.rivers import directions

    path, i, a, b, free, way, bit = args
    dem = np.load(path + "-dem.npy", mmap_mode="r")
    river = np.load(path + "-river.npy", mmap_mode="r")
    drain_bits = np.load(path + "-drain.npy", mmap_mode="r")
    t, s = max(a * 20 - PAD, 0), max(b * 20 - PAD, 0)
    box = (slice(t, a * 20 + 20 + PAD), slice(s, b * 20 + 20 + PAD))
    mine = (slice(a * 20 - t, a * 20 - t + 20), slice(b * 20 - s, b * 20 - s + 20))
    raw, lines = np.array(dem[box]), np.array(river[box])
    drain = (np.array(drain_bits[box]) & bit) > 0
    z = np.nan_to_num(raw)
    none = np.zeros(z.shape, bool)
    d8 = directions(z, none)
    on = hollows(raw, none, lines, gathered(d8, z) * 0.0025, RES)
    far = RES * np.maximum(distance_transform_edt(~on), 0.5) if on.any() else np.full(z.shape, PAD * RES)
    steep = np.nan_to_num(np.hypot(*np.gradient(z, RES)))[mine].ravel()
    far_m = far[mine].ravel()
    land = (np.isfinite(raw) & ~lines)[mine].ravel()

    flw = pyflwdir.from_array(d8, ftype="d8", check_ftype=False)
    hand_b, path_b, chord_b = routed_mound(raw, drain, RES, flw=flw)
    hand = hand_b[mine].ravel()
    d_path = path_b[mine].ravel()
    d_chord = chord_b[mine].ravel()
    on_drain = drain[mine].ravel()

    # Keep the same free-ground share as the store by dropping the pixels lowest over their stream.
    exited = ~np.isfinite(hand)
    rank_h = np.where(land, np.where(exited, np.inf, hand), -np.inf)
    order = np.argsort(rank_h, kind="stable")
    keep = land.copy()
    keep[order[: round((1 - free) * 400)]] = False
    if keep.sum() < 5:
        return i, None

    k = np.flatnonzero(keep)
    k = k[np.argsort(steep[k] / far_m[k], kind="stable")]
    half = np.full(400, 2.0 * way)
    fallback = steep / np.maximum(half, 1e-9)
    fp = np.where(exited, fallback, mound_fall(hand, d_path, half, slope=steep, on_drain=on_drain))
    fc = np.where(exited, fallback, mound_fall(hand, d_chord, half, slope=steep, on_drain=on_drain))
    out = []
    for g in np.array_split(k, 5):
        ok = ~exited[g]
        mh = float(np.mean(hand[g][ok])) if ok.any() else np.nan
        mp = float(np.mean(d_path[g][ok])) if ok.any() else np.nan
        mc = float(np.mean(d_chord[g][ok])) if ok.any() else np.nan
        out.append((
            float(steep[g].mean()),
            float(far_m[g].mean()),
            mh,
            mp,
            mc,
            float(on_drain[g].mean()),
            float(exited[g].mean()),
            *np.quantile(fp[g], CUTS),
            *np.quantile(fc[g], CUTS),
        ))
    return i, np.array(out, "f4")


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
    few = [int(v.split("=")[1]) for v in more if v.startswith("squares=")]
    some = np.sort(np.random.default_rng(1).permutation(len(at))[: (few or [None])[0]])
    f = fetch(BRITAIN, "open", store).fields
    r, c = at.T
    upland = f["elevation"][r, c] > UPLAND_M
    free = np.nan_to_num(f["site_fraction[class]"][r, c])[:, 3:].sum(1)
    made = out + "-ways.npz"
    np.savez(made, at=at, upland=upland)
    m, line = Map(pieces, made), course(lines)
    p, z = m.z["at"], m.z
    north = 1230 - r > NORTH_KM
    regimes = [
        ("upland", 1, upland, np.concatenate([line, z["shore"], p[~(z["in_peat"] & ~z["on_lines"])[z["which"]]]])),
        ("low north", 2, ~upland & north, np.concatenate([line, z["shore"], p[~(m.cut(*RULE) & ~z["on_lines"])[z["which"]]]])),
        ("low south", 4, ~upland & ~north, line),
    ]
    dem_path, river_path = out + "-dem.npy", out + "-river.npy"
    if not (Path(dem_path).exists() and Path(river_path).exists()):
        dem = os_terrain50(Raw.default(download=False), Grid("EPSG:27700", RES, *BRITAIN)).astype("f4")
        river = np.zeros(dem.shape, bool)
        with np.load(lines) as q:
            river.ravel()[q["cell"]] = True
        np.save(dem_path, dem)
        np.save(river_path, river)
        shape = dem.shape
        del dem, river
    else:
        shape = np.load(dem_path, mmap_mode="r").shape

    drain_bits = np.zeros(shape, np.uint8)
    for _, bit, _, pts in regimes:
        drain_bits |= _burn_points(shape, pts, BRITAIN[3]).astype(np.uint8) * bit
    np.save(out + "-drain.npy", drain_bits)
    del drain_bits

    s = np.arange(SPOT / 2, 1000, SPOT)
    sy, sx = (v.ravel() for v in np.meshgrid(s, s, indexing="ij"))
    t = time.time()
    nc = len(CUTS)
    got = np.full((len(at), 5, 7 + 2 * nc), np.nan, "f4")
    way = np.full(len(at), np.nan)
    with ProcessPoolExecutor(int(processes), mp_context=get_context("spawn")) as pool:
        for name, bit, on, pts in regimes:
            here = np.intersect1d(np.flatnonzero(on), some)
            if not len(here):
                continue
            tree = cKDTree(pts, balanced_tree=False, compact_nodes=False)
            east = (at[here, 1, None] * 1000 + sx).ravel()
            top = (BRITAIN[3] - at[here, 0, None] * 1000 - sy).ravel()
            way[here] = np.minimum(tree.query(np.stack([east, top], 1), workers=-1)[0], 5000).reshape(len(here), -1).mean(1)
            jobs = [(out, int(n), int(at[n, 0]), int(at[n, 1]), float(free[n]), float(way[n]), bit) for n in here]
            for n, v in pool.map(_square, jobs, chunksize=20):
                if v is not None:
                    got[n] = v
            print(f"{name}: {len(here):,} squares, {len(pts):,} points, {time.time() - t:.0f} s", flush=True)

    np.savez_compressed(
        out,
        at=at,
        way=way,
        slope=got[..., 0],
        far=got[..., 1],
        hand=got[..., 2],
        path=got[..., 3],
        chord=got[..., 4],
        on_drain=got[..., 5],
        exited=got[..., 6],
        fall_path=got[..., 7 : 7 + nc],
        fall_chord=got[..., 7 + nc :],
    )


def _field_tile(args):
    beside, tr, tc, sq_rc, sq_idx = args
    dem = np.load(beside + "-dem.npy", mmap_mode="r")
    drain_bits = np.load(beside + "-drain.npy", mmap_mode="r")
    ny, nx = dem.shape
    r0, c0 = tr * TILE_PX, tc * TILE_PX
    r1, c1 = min(r0 + TILE_PX, ny), min(c0 + TILE_PX, nx)
    br0, bc0 = max(r0 - FIELD_PAD, 0), max(c0 - FIELD_PAD, 0)
    br1, bc1 = min(r1 + FIELD_PAD, ny), min(c1 + FIELD_PAD, nx)
    raw = np.array(dem[br0:br1, bc0:bc1])
    drain = (np.array(drain_bits[br0:br1, bc0:bc1]) & 1) > 0  # upland undug streams
    hand, d_path, d_chord = routed_mound(raw, drain, RES)
    steep = np.nan_to_num(np.hypot(*np.gradient(np.nan_to_num(raw), RES))).astype("f4")

    n = len(sq_idx)
    out_h = np.empty((n, 400), "f4")
    out_p = np.empty((n, 400), "f4")
    out_c = np.empty((n, 400), "f4")
    out_s = np.empty((n, 400), "f4")
    out_d = np.empty((n, 400), bool)
    for j, (sr, sc) in enumerate(sq_rc):
        pr, pc = sr * 20 - br0, sc * 20 - bc0
        sl = (slice(pr, pr + 20), slice(pc, pc + 20))
        out_h[j] = hand[sl].ravel()
        out_p[j] = d_path[sl].ravel()
        out_c[j] = d_chord[sl].ravel()
        out_s[j] = steep[sl].ravel()
        out_d[j] = drain[sl].ravel()
    return sq_idx, out_h, out_p, out_c, out_s, out_d


def field(store, lines, pieces, beside, out, processes):
    from burns_old import course
    from scipy.spatial import cKDTree

    from wold.history.guard import BRITAIN
    from wold.store import fetch

    t = time.time()
    high = np.nan_to_num(fetch(BRITAIN, "open", store).fields["elevation"])
    at = np.argwhere(high >= peat_sample.HILL_M)
    at = at[1230 - at[:, 0] < 660]
    with np.load(pieces) as z:
        points = np.concatenate([course(lines), z["shore"], z["at"][~(z["in_peat"] & ~z["on_lines"])[z["which"]]]])
    tree = cKDTree(points, balanced_tree=False, compact_nodes=False)
    s = np.arange(SPOT / 2, 1000, SPOT)
    sy, sx = (v.ravel() for v in np.meshgrid(s, s, indexing="ij"))
    east = (at[:, 1, None] * 1000 + sx).ravel()
    top = (BRITAIN[3] - at[:, 0, None] * 1000 - sy).ravel()
    way = np.minimum(tree.query(np.stack([east, top], 1), workers=-1)[0], 5000).reshape(len(at), -1).mean(1).astype("f4")

    # Group squares by 100 km tile (100 squares = 2,000 pixels of 50 m).
    tiles: dict[tuple[int, int], list[int]] = {}
    for idx, (sr, sc) in enumerate(at):
        tiles.setdefault((int(sr) // 100, int(sc) // 100), []).append(idx)
    jobs = [(beside, tr, tc, at[idxs], np.array(idxs, int)) for (tr, tc), idxs in sorted(tiles.items())]

    hand = np.empty((len(at), 400), "f4")
    d_path = np.empty((len(at), 400), "f4")
    d_chord = np.empty((len(at), 400), "f4")
    steep = np.empty((len(at), 400), "f4")
    on_drain = np.empty((len(at), 400), bool)
    with ProcessPoolExecutor(int(processes), mp_context=get_context("spawn")) as pool:
        for idxs, oh, op, oc, os_, od in pool.map(_field_tile, jobs):
            hand[idxs], d_path[idxs], d_chord[idxs], steep[idxs], on_drain[idxs] = oh, op, oc, os_, od
    np.savez_compressed(out, at=at, way=way, hand=hand, path=d_path, chord=d_chord, steep=steep, on_drain=on_drain)
    ex = ~np.isfinite(hand)
    print(f"{len(at):,} squares in {len(jobs)} tiles, {time.time() - t:.0f} s; on_drain={100 * on_drain.mean():.1f}%, off-stream hand==0={100 * ((~on_drain) & (hand == 0)).mean():.1f}%, exited={100 * ex.mean():.2f}%", flush=True)


def pits(path, store, found, folder, old_field=None):
    """Test routed Dupuit mound on 326 build pits and 5,041 build borings on bare E&W hills."""
    from hill_held import kind, steep as pit_steep
    from hill_share import fit
    from pits_gley import table

    from wold.history.guard import BRITAIN, before
    from wold.store import fetch

    f, drift = fetch(BRITAIN, "open", store).fields, before(store)["superficial_class"]
    index, spare = np.full(drift.shape, -1), np.full(drift.shape, np.nan)
    with np.load(found) as z:
        index[tuple(z["at"].T)] = np.arange(len(z["at"]))
        way, hand, d_path, d_chord, p_steep, on_drain = (
            z["way"].astype(float),
            z["hand"].astype(float),
            z["path"].astype(float),
            z["chord"].astype(float),
            z["steep"].astype(float),
            z["on_drain"].astype(bool),
        )
    old_idx = old_x = old_h = None
    if old_field:
        old_idx = np.full(drift.shape, -1)
        with np.load(old_field) as oz:
            old_idx[tuple(oz["at"].T)] = np.arange(len(oz["at"]))
            old_x, old_h = oz["x"].astype(float), oz["high"].astype(float)

    with np.load(path) as z:
        spare[tuple(z["at"].T)] = (z["k_pr"] - z["k_sun"]).sum(1) / 365.25

    sets = []
    for name in ("NSIsite", "AUGERsite"):
        rows = []
        for q in table(Path(folder) / f"{name}.build.jsonl"):
            what, deg = kind(str(q["SUBGROUP"])), pit_steep(q)
            if not q["EASTING"] or deg is None or what in ("", "peat"):
                continue
            e, n = float(q["EASTING"]), float(q["NORTHING"])
            r, c = 1229 - int(n // 1000), int(e // 1000)
            if 0 <= r < drift.shape[0] and 0 <= c < drift.shape[1] and index[r, c] >= 0 and not np.nan_to_num(drift[r, c]) and spare[r, c] > 0:
                rows.append((what != "free", deg, r, c, (19 - int(n % 1000 // RES)) * 20 + int(e % 1000 // RES)))
        held, deg, r, c, k = (np.array(v) for v in zip(*rows, strict=True))
        i, rain = index[r, c], spare[r, c]
        half = 2.0 * way[i]
        tan, one = np.tan(np.radians(deg)), np.ones(len(r))
        h_pt, xp, xc, sd, st_pt = hand[i, k], d_path[i, k], d_chord[i, k], on_drain[i, k], p_steep[i, k]
        ex = ~np.isfinite(h_pt)
        fb = tan / half
        fp = np.where(ex, fb, mound_fall(h_pt, xp, half, slope=tan, on_drain=sd))
        fc = np.where(ex, fb, mound_fall(h_pt, xc, half, slope=tan, on_drain=sd))
        # Also test using DEM slope on drain pixels vs field slope `tan`
        fp_dem = np.where(ex, st_pt / half, mound_fall(h_pt, xp, half, slope=st_pt, on_drain=sd))
        flow = flows(np.nan_to_num(f["rock_unit"][r, c]).astype(int), np.zeros(len(r), int))[1]
        fp_1m = np.where(ex, fb, mound_fall(np.maximum(h_pt, 1.0), np.where(sd, 25.0, xp), half))
        feats = {
            "one share": np.c_[one],
            "slope": np.c_[one, tan],
            "slope, tight by slope": np.c_[one, tan, 1000 * flow * tan / half < rain],
            "slope, tight by routed path": np.c_[one, tan, 1000 * flow * fp < rain],
            "slope, tight by routed chord": np.c_[one, tan, 1000 * flow * fc < rain],
            "slope, tight by routed path (DEM on drain)": np.c_[one, tan, 1000 * flow * fp_dem < rain],
            "slope, on_drain (upland burn pixel)": np.c_[one, tan, sd.astype(float)],
            "slope, log(rain / routed path)": np.c_[one, tan, np.log(rain / np.maximum(fp, 1e-7))],
            "slope, log(rain / routed chord)": np.c_[one, tan, np.log(rain / np.maximum(fc, 1e-7))],
            "slope, log(rain / routed path >=1m)": np.c_[one, tan, np.log(rain / np.maximum(fp_1m, 1e-7))],
        }
        if old_idx is not None:
            oi = old_idx[r, c]
            oh, ox = old_h[oi, k], old_x[oi, k]
            of = np.maximum(sm.fall(oh, ox, 2.0 * old_x[oi].mean(1)), 1e-7)
            feats["slope, tight by straight-line mound"] = np.c_[one, tan, 1000 * flow * of < rain]
        print(f"{name} (n={len(held)}): on_drain={100 * sd.mean():.1f}%, off-stream hand==0={100 * ((~sd) & (~ex) & (h_pt == 0)).mean():.1f}%, exited={100 * ex.mean():.2f}%")
        sets.append((held, deg, r // 100 * 100 + c // 100, feats, h_pt, sd, ex))

    (yes, _, block, xs, *_), (held, deg, region, zs, h_b, sd_b, ex_b) = sets
    print(f"{len(yes)} pits, {len(held)} borings in {len(np.unique(region))} squares of 100 km")
    of = [np.flatnonzero(region == b) for b in np.unique(region)]
    rng = np.random.default_rng(18)
    draws = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(1000)]
    miss = {}
    for name, z_m in zs.items():
        told = np.empty(len(held))
        for b in np.unique(region):
            told[region == b] = 1 / (1 + np.exp(-z_m[region == b] @ fit(xs[name][block != b], yes[block != b])))
        miss[name] = (told - held) ** 2
        gain = miss.get("slope", miss[name]) - miss[name]
        print(f"{name:44s}: Brier {miss[name].mean():.4f}; beats slope {100 * np.mean([gain[d].mean() > 0 for d in draws]):3.0f}/100, gain {np.percentile([gain[d].mean() for d in draws], [5, 95]).round(4).tolist()}; pits {fit(xs[name], yes).round(3).tolist()}")

    bands = [(deg >= lo) & (deg < hi) for lo, hi in sm.CODES]
    assert np.sum(bands, 0).all()
    for name in [k for k in zs if "tight by" in k or "on_drain" in k]:
        t = zs[name][:, 2] > 0
        more = [np.sum([b[d].mean() * (held[d][b[d] & t[d]].mean() - held[d][b[d] & ~t[d]].mean()) for b in bands]) for d in draws]
        vs_slope = np.percentile([(miss["slope, tight by slope"][d] - miss[name][d]).mean() for d in draws], [5, 95]).round(4).tolist()
        print(f"{name[7:]:37s}: tight {100 * t.mean():4.1f}%; held more on like slopes [5,50,95]={np.nanpercentile(more, [5, 50, 95]).round(3).tolist()}; Brier gain vs tight-by-slope {vs_slope}")


def wales(path, store, ways, countries, old_ground, *more):
    """Answer stream_mound.yaml's next step: compare Wales 200-400 m with matched England/Scotland and LandIS."""
    import geopandas as gpd
    from pits_gley import table

    from wold.history.guard import BRITAIN
    from wold.store import fetch

    *archives, folder = more
    g = pit_layer.Ground(path, store, ways, countries, till="first")
    r, c = g.at.T
    with np.load(pan_nation.PEAT) as m:
        assert (m["part"][r, c] == 1).all()
        pct = m["percent"][r, c] / 100.0
    z = np.load(path)
    s = np.load(peat_sample.PICKED)["square"]
    Tmax = z["k_tas"][s].max(1)
    S = (z["k_pr"][s] - z["k_sun"][s]).sum(1)
    cool = Tmax <= peat.BLANKET_WARMEST
    shut, perch, _ = rock_capacity.depths(g, *archives, till_side._till_mask(store, g.at))
    _, _, south = till_side._targets(g, countries)
    eng, wal, scot = south["England"], south["Wales"], g.regions["Scotland"]
    d = np.load(peat_deep.OUT)
    row_d = {tuple(a): i for i, a in enumerate(d["at"])}
    k40 = list(peat_deep.CUTS).index(peat_deep.DEEP)
    dfrac = pct.copy()
    for i in np.flatnonzero(eng):
        dfrac[i] = d["share"][row_d[tuple(g.at[i])], k40] if tuple(g.at[i]) in row_d else 0.0

    R = sm.tights(path, store, ways, old_ground)
    f = tight_leak.ground(store, till="first")
    el = f["elevation"][r, c]
    rock = np.nan_to_num(f["rock_unit"][r, c]).astype(int)
    dr = np.nan_to_num(f["drift_unit"][r, c]).astype(int)
    slope_deg = np.degrees(np.arctan(g.tan))
    held = np.where(cool[:, None], g.held, 0.0)
    t_m = R["mound"]
    gm = (np.where(g.there, t_m * (shut[0] >= peat_deep.DEEP) + (1 - t_m) * held * (perch[0] >= peat_deep.DEEP), 0.0) * g.free[:, None]).mean(-1)

    X = np.column_stack([S / 300.0, slope_deg / 3.0, Tmax / 0.5])
    w_grow = wal & (el >= 200) & (el < 400) & (gm >= 0.05)
    print(f"=== Matched Wales 200-400 m (n={w_grow.sum()} growing >=5% deep peat under straight-line mound) ===")
    for cname, cmask, cmd, cma in [
        ("England (all)", eng, dfrac, pct),
        ("England (bare)", eng & (dr == 0), dfrac, pct),
        ("Scotland (all)", scot, pct, pct),
    ]:
        ci, wi = np.flatnonzero(cmask), np.flatnonzero(w_grow)
        D = np.linalg.norm(X[wi, None, :] - X[None, ci, :], axis=2)
        ok = np.flatnonzero(D.min(1) <= 1.5)
        w_ok = wi[ok]
        m_md, m_ma, m_gm = [], [], []
        for p in ok:
            o5 = np.argsort(D[p])[:5]
            m5 = ci[o5[D[p, o5] <= 1.5]]
            m_md.append(cmd[m5].mean())
            m_ma.append(cma[m5].mean())
            m_gm.append(gm[m5].mean())
        wgt = gm[w_ok] / gm[w_ok].sum()
        print(f"  vs {cname:14s} ({len(ok)}/{len(wi)}): Wales map40={100 * dfrac[w_ok].mean():.1f}% (wtd {100 * (wgt * dfrac[w_ok]).sum():.1f}%), grown={100 * gm[w_ok].mean():.1f}% | 5-NN map40={100 * np.mean(m_md):.1f}% (wtd {100 * (wgt * np.array(m_md)).sum():.1f}%), mapAny={100 * np.mean(m_ma):.1f}%, grown={100 * np.mean(m_gm):.1f}%")

    ohr = rock == ROCK_UNITS.index("older_hard_rock")
    print("\n=== Same rock: older_hard_rock, cool (Tmax<=14.5), 200-400 m ===")
    for nname, nm, md, ma in [("Wales", wal, dfrac, dfrac), ("England", eng, dfrac, pct), ("Scotland", scot, pct, pct)]:
        sub = nm & ohr & cool & (el >= 200) & (el < 400)
        print(f"  {nname:8s}: n={sub.sum():3d}, bare={100 * (dr[sub] == 0).mean():3.0f}%, S={S[sub].mean():4.0f}, slope={slope_deg[sub].mean():4.1f}, grown40={100 * gm[sub].mean():4.1f}%, mapD={100 * md[sub].mean():4.1f}%, mapA={100 * ma[sub].mean():4.1f}%")

    # LandIS uniform soil classification (Group 10 >= 40 cm peat) across England & Wales build pits/borings.
    land = gpd.read_file(countries).set_index("CTRY23NM").to_crs(27700).geometry
    sf = fetch(BRITAIN, "open", store).fields
    el_grid = sf["elevation"]
    m_full = np.load(pan_nation.PEAT)
    pm_part, pm_pct = m_full["part"], m_full["percent"]
    r_all, c_all = z["at"].T
    Tmax_g = np.full(el_grid.shape, np.nan)
    Tmax_g[r_all, c_all] = z["k_tas"].max(1)
    for fname in ("NSIsite.build.jsonl", "AUGERsite.build.jsonl"):
        recs = []
        for q in table(Path(folder) / fname):
            sg = str(q.get("SUBGROUP", "")).strip()
            if not q.get("EASTING") or not sg:
                continue
            e, n = float(q["EASTING"]), float(q["NORTHING"])
            rr, cc = 1229 - int(n // 1000), int(e // 1000)
            if not (0 <= rr < el_grid.shape[0] and 0 <= cc < el_grid.shape[1]) or not np.isfinite(el_grid[rr, cc]):
                continue
            p1 = pm_part[rr, cc] == 1
            mp = float(pm_pct[rr, cc]) / 100.0 if p1 else np.nan
            recs.append((e, n, float(el_grid[rr, cc]), float(Tmax_g[rr, cc]), p1, mp, sg.startswith("10."), sg.startswith("7.2"), sg.startswith("6.5")))
        pts = gpd.GeoSeries(gpd.points_from_xy([x[0] for x in recs], [x[1] for x in recs]), crs=27700)
        is_wal = (pts.distance(land["Wales"]) < pts.distance(land["England"])).to_numpy()
        elv, tm, p1, mp, p10, shg, spz = (np.array([x[k] for x in recs]) for k in range(2, 9))
        print(f"\n=== LandIS BUILD {fname} ===")
        for scope, smsk in [("all build", np.ones(len(recs), bool)), ("peat_map part==1", p1)]:
            print(f"  [{scope}]")
            for nname, nm in [("Wales", is_wal), ("England", ~is_wal)]:
                for lbl, em in [("ALL", np.ones(len(recs), bool)), ("<200m", elv < 200), ("200-400m", (elv >= 200) & (elv < 400)), ("200-400m cool", (elv >= 200) & (elv < 400) & (tm <= 14.5)), (">=400m", elv >= 400)]:
                    sub = smsk & nm & em
                    if sub.sum() >= 5:
                        extra = f", peat_map={100 * mp[sub].mean():5.2f}%" if scope == "peat_map part==1" else ""
                        print(f"    {nname:7s} {lbl:13s}: n={sub.sum():5d}, 10.*={100 * p10[sub].mean():5.2f}%, 7.2={100 * shg[sub].mean():4.1f}%, 6.5={100 * spz[sub].mean():4.1f}%{extra}")


def tights(path, store, ways, routed_file, old_ground, rock=1):
    """Tight share of each fifth under slope underfoot, straight-line mound, and routed mound (path and chord)."""
    f = tight_leak.ground(store, till="first")
    slope, there = f["parts"][2:]
    with np.load(ways) as w:
        way = w[tight_leak.ROAD][:, None]
    old = sm.sheds(path, f, ways, slope / (2 * way), rock).astype(float)
    with np.load(old_ground) as oz:
        ok_o = np.isfinite(oz["fall"][..., 0]) & there
        ofalls = np.moveaxis(oz["fall"], -1, 0)
    old_mound = np.where(ok_o, np.mean([sm.sheds(path, f, ways, np.nan_to_num(v), rock) for v in ofalls], 0), old)
    with np.load(routed_file) as rz:
        ok_r = np.isfinite(rz["fall_path"][..., 0]) & there
        r_path = np.moveaxis(rz["fall_path"], -1, 0)
        r_chord = np.moveaxis(rz["fall_chord"], -1, 0)
    out = {
        "slope underfoot": old,
        "straight-line mound": old_mound,
        "routed mound (path)": np.where(ok_r, np.mean([sm.sheds(path, f, ways, np.nan_to_num(v), rock) for v in r_path], 0), old),
        "routed mound (chord)": np.where(ok_r, np.mean([sm.sheds(path, f, ways, np.nan_to_num(v), rock) for v in r_chord], 0), old),
    }
    return out


def score(path, store, ways, countries, routed_file, old_ground, *rest):
    if len(rest) == 5:
        *archives, landis_folder = rest
    else:
        archives, landis_folder = rest, None

    g = pit_layer.Ground(path, store, ways, countries, till="first")
    r, c = g.at.T
    with np.load(pan_nation.PEAT) as m:
        assert (m["part"][r, c] == 1).all()
        ground_pct = m["percent"][r, c] / 100.0
    with np.load(path) as z, np.load(peat_sample.PICKED) as q:
        cool = (z["k_tas"][q["square"]].max(1) <= peat.BLANKET_WARMEST)[:, None]
    half, deep, south = till_side._targets(g, countries)
    with np.load(peat_deep.OUT) as z:
        rows = dict(zip(map(tuple, z["at"]), z["share"][:, peat_deep.CUTS.index(peat_deep.DEEP)], strict=True))
    thick = np.where(south["England"], [rows.get(tuple(v), 0.0) for v in g.at], ground_pct)
    f = tight_leak.ground(store, till="first")
    _, _, _, there = f["parts"]
    el = f["elevation"][r, c]
    scot, high = g.regions["Scotland"], g.high[:, 0]
    eng, wal = south["England"], south["Wales"]
    middle = wal & (el >= peat_sample.HILL_M) & (el < 400)

    # Diagnostics of routed_file itself (no peat map needed)
    with np.load(routed_file) as rz:
        ok = np.isfinite(rz["fall_path"][..., 0]) & there
        print("=== Routed mound geometry diagnostics ===")
        for nm, on in [("All", np.ones(len(r), bool)), ("E&W hills", ~scot & high), ("Wales hills", wal & high), ("Scot hills", scot & high)]:
            m0 = ok & on[:, None]
            fp0 = (rz["fall_path"][m0] == 0).mean()
            fc0 = (rz["fall_chord"][m0] == 0).mean()
            print(f"  {nm:12s}: measured {m0.any(1).sum():4d} sq, on_drain={100 * rz['on_drain'][m0].mean():4.1f}%, exited={100 * rz['exited'][m0].mean():4.2f}%, fall_path==0={100 * fp0:4.1f}%, fall_chord==0={100 * fc0:4.1f}%")
            by_f = [round(100 * float((rz["fall_path"][on & there[:, k] & np.isfinite(rz["fall_path"][:, k, 0]), k] == 0).mean()), 1) for k in range(5)]
            print(f"  {'':12s}  fall_path==0 by fifth 0..4: {by_f}")

    shut, perched, _ = rock_capacity.depths(g, *archives, till_side._till_mask(store, g.at))
    held = np.where(cool, g.held, 0.0)
    regions = {
        "Britain": (np.ones(len(r), bool), half, ground_pct, peat.BOG_M),
        "Scotland": (scot, half, ground_pct, peat.BOG_M),
        "Scottish hills": (scot & high, half, ground_pct, peat.BOG_M),
        "Scottish lowlands": (scot & ~high, half, ground_pct, peat.BOG_M),
        "England, deep": (eng, deep, thick, peat_deep.DEEP),
        "Wales, deep": (wal, deep, thick, peat_deep.DEEP),
        "Wales 200 to 400 m, deep": (middle, deep, thick, peat_deep.DEEP),
        "south, deep": (south["south"], deep, thick, peat_deep.DEEP),
    }

    def lay(t, cut, rest_soil):
        return (np.where(g.there, t * (shut >= cut) + (1 - t) * held * (rest_soil >= cut), 0.0) * g.free[:, None]).mean(-1)

    lead = lambda b, tgt, by: float(np.subtract(*right(b, tgt, by)))  # noqa: E731
    rules = tights(path, store, ways, routed_file, old_ground, rock=1)
    arms = [(k, v, perched) for k, v in rules.items()] + [("routed mound (path), shut on pits", rules["routed mound (path)"], shut)]

    # Print tight % by region and fifth
    print("\n=== Tight % of fifths ===")
    for name, t, _ in arms[:4]:
        print(f"  {name:24s}: all={100 * t[there].mean():.1f}, E&W hills={100 * t[(~scot & high)[:, None] & there].mean():.1f}, Wales hills={100 * t[(wal & high)[:, None] & there].mean():.1f}, Scot hills={100 * t[(scot & high)[:, None] & there].mean():.1f} | Wales fifths={[round(100 * float(t[wal & high & there[:, k], k].mean()), 1) for k in range(5)]}")

    by_arm = {}
    for name, t, rsoil in arms:
        by = {cut: lay(t, cut, rsoil) for cut in (peat.BOG_M, peat_deep.DEEP)}
        by_arm[name] = by
        print(f"\n== {name} ==")
        for k, (on, label, share, cut) in regions.items():
            b = by[cut][:, on]
            told = [[round(lead(a, v[on], w[on]), 2) for a in b] for v in (label, share) for w in (g.wet, g.drained)]
            near = [round(float(np.corrcoef(a, share[on])[0, 1]), 3) for a in b]
            print(f"  {k:24s}: mapH={100 * label[on].mean():5.2f} mapA={100 * share[on].mean():5.2f} | grown={(100 * b.mean(1)).round(2).tolist()} | half wet={told[0]} dr={told[1]} | area wet={told[2]} dr={told[3]} | r={near}", flush=True)

    # Paired 50 km block intervals vs slope underfoot and vs straight-line mound
    print("\n=== Paired 50 km block intervals (5th, 95th) for routed mound (path) ===")
    for ref_name in ("slope underfoot", "straight-line mound"):
        print(f"\n-- vs {ref_name} --")
        for k in ("Britain", "Scotland", "Scottish hills", "England, deep", "Wales, deep", "south, deep"):
            on, label, _, cut = regions[k]
            for a in range(3):
                nb, pct_b = till_side._boot(g.at[on], by_arm["routed mound (path)"][cut][a, on], by_arm[ref_name][cut][a, on], label[on], g.wet[on], g.drained[on])
                print(f"  {k:16s} seed {a} ({nb:3d} blk): d_wet={pct_b[:, 3].tolist()} d_dr={pct_b[:, 4].tolist()}", flush=True)

    # Rock divisor sensitivity for routed mound (path)
    print("\n=== Rock capacity sensitivity for routed mound (path) ===")
    for rock in pit_layer.ROCK:
        t = tights(path, store, ways, routed_file, old_ground, rock=rock)["routed mound (path)"]
        gb = lay(t, peat.BOG_M, perched)
        en = lay(t, peat_deep.DEEP, perched)[:, eng]
        wa = lay(t, peat_deep.DEEP, perched)[:, wal]
        print(f"  rock/{rock}: GB={(100 * gb.mean(1)).round(2).tolist()} (wet {[round(lead(a, half, g.wet), 2) for a in gb]}, dr {[round(lead(a, half, g.drained), 2) for a in gb]}), Eng40={(100 * en.mean(1)).round(2).tolist()}, Wal40={(100 * wa.mean(1)).round(2).tolist()}")

    # Optional: score directly against LandIS AUGER Group 10 (>=40 cm) on sampled build squares
    if landis_folder:
        from pits_gley import table

        at_idx = {tuple(a): i for i, a in enumerate(g.at)}
        sq_n, sq_p10 = np.zeros(len(g.at), int), np.zeros(len(g.at), int)
        for q in table(Path(landis_folder) / "AUGERsite.build.jsonl"):
            sg = str(q.get("SUBGROUP", "")).strip()
            if not q.get("EASTING") or not sg:
                continue
            rr, cc = 1229 - int(float(q["NORTHING"]) // 1000), int(float(q["EASTING"]) // 1000)
            if (rr, cc) in at_idx:
                idx = at_idx[(rr, cc)]
                sq_n[idx] += 1
                sq_p10[idx] += int(sg.startswith("10."))
        has = sq_n > 0
        f10 = np.where(has, sq_p10 / np.maximum(sq_n, 1), 0.0)
        print("\n=== Against LandIS AUGER Group 10 (>=40 cm) on sampled build squares (seed 0) ===")
        for lbl, on in [("E&W with AUGER", (eng | wal) & has), ("E&W hills with AUGER", (eng | wal) & high & has)]:
            print(f"  {lbl} ({on.sum()} sq, {sq_n[on].sum()} borings, mean 10.*={100 * f10[on].mean():.2f}%):")
            for name in ("slope underfoot", "straight-line mound", "routed mound (path)", "routed mound (chord)"):
                b = by_arm[name][peat_deep.DEEP][0, on]
                print(f"    {name:24s}: grown={100 * b.mean():.2f}%, lead_wet={lead(b, f10[on], g.wet[on]):+.2f}, lead_dr={lead(b, f10[on], g.drained[on]):+.2f}, r={np.corrcoef(b, f10[on])[0, 1]:.3f}")


if __name__ == "__main__":
    {"ground": ground, "field": field, "pits": pits, "wales": wales, "score": score}[sys.argv[1]](*sys.argv[2:])
