"""Building #18: which ground is tight, judged by height over the undug stream and not by the slope underfoot (stream_mound.yaml).

uv run python experiments/stream_mound.py ground STORE LINES PIECES.npz OUT.npz PROCESSES [squares=N]     PIECES of burns_old.py `pieces`; WOLD_RAW_PATH set; no peat map read
uv run python experiments/stream_mound.py check IN STORE WAYS COUNTRIES GROUND.npz                        is it the same ground? No peat map read
uv run python experiments/stream_mound.py field STORE LINES PIECES.npz GROUND.npz OUT.npz                 after `ground`, beside its file: way and height on every 50 m of hill in England and Wales
uv run python experiments/stream_mound.py pits IN STORE OUT.npz LANDIS_FOLDER                             do soils held wet lie where the mound is high? No peat map read
uv run python experiments/stream_mound.py score IN STORE WAYS COUNTRIES GROUND.npz TILL HD WARM SEEDS     as for rock_capacity.py; nothing is grown

The old test lets each fifth shed the year's spare rain R if T x slope / L is over it, with L twice the square's mean way to a stream.
Here the water under a slope between a stream and its divide stands at most R * x * (2 L - x) / (2 T) over that stream at x m from it (Dupuit's mound). Ground is tight
where that is over the height the ground has. At the stream the two are one rule; on a flat top far above its stream the old one sees the flat and this one the height."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
import rock_capacity
import tight_leak
import till_side
from finer_peat import right
from scipy.stats import spearmanr

from wold.history import peat
from wold.history.guard import LAID
from wold.sources.ground import DRIFT_UNITS, flows

RES, PAD, SPOT = 50.0, 30, 100.0  # m; pixels round a square; m between the spots of burns_low.py, for the check
CUTS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])  # where in a fifth its fall is read, so that part of it can be tight

CODES = (3, 6), (6, 11), (11, 90)  # degrees; borings are coded 03, 07, 11, 15, 25 and none lower
PITS, SOME = (0.255, -3.935, 0.227), "mound, held as often as pits say"  # `pits` below: log-odds of held soil on bare hills, with the slope's tangent, and where the mound makes it tight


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
    with ProcessPoolExecutor(int(processes), mp_context=get_context("spawn")) as pool:  # forks would each be counted with the whole map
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


def sheds(path, f, ways, shape, rock=1):
    """True where drift and rock let through less than the year's spare rain. `shape`: 1/m, (squares, fifths), times T the rain let through, mm a day; `rock` divides the pumped rock's T."""
    q, w = np.load(peat_sample.PICKED), np.load(ways)
    r, c = q["at"].T
    assert (w["at"] == q["at"]).all()
    unit, drift = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("rock_unit", "drift_unit"))
    own, below, down = (v[:, None] for v in flows(unit, np.where(np.isin(drift, [DRIFT_UNITS.index(v) for v in LAID]), 0, drift)))
    with np.load(path) as z:
        spare = (z["k_pr"][q["square"]] - z["k_sun"][q["square"]]).sum(1)[:, None].astype(float) / 365.25
    return 1000 * (own * shape + np.minimum(below / rock * shape, down)) < spare


def tights(path, store, ways, found, rock=1):
    """Share of each fifth that is tight, by rule. A square with no ground of its own here keeps the old rule."""
    f = tight_leak.ground(store, till="first")
    slope, there = f["parts"][2:]
    with np.load(ways) as w:
        way = w[tight_leak.ROAD][:, None]
    old = sheds(path, f, ways, slope / (2 * way), rock).astype(float)
    with np.load(found) as z:
        ok = np.isfinite(z["fall"][..., 0]) & there
        again, x, high, falls = z["slope"], z["x"], z["high"], np.moveaxis(z["fall"], -1, 0)
    mine = lambda shape: np.where(ok, np.mean([sheds(path, f, ways, np.nan_to_num(v), rock) for v in shape], 0), old)  # noqa: E731
    return {
        "slope underfoot": old,
        "slope measured again": mine([again / (2 * way)]),
        "slope to the stream": mine([np.maximum(high, 0) / x / (2 * way)]),
        "mound": mine(falls),
    }


def check(path, store, ways, countries, found):
    g, f = pit_layer.Ground(path, store, ways, countries, till="first"), tight_leak.ground(store, till="first")
    hollow, _, slope, there = f["parts"]
    with np.load(found) as z, np.load(ways) as w:
        ok = np.isfinite(z["slope"]) & there
        same = np.abs(z["way"] - w[tight_leak.ROAD])
        print(f"squares measured {ok.any(1).sum():,}; mean way off the archive's by over 1 m on {(same > 1).sum()}, most {np.nanmax(same):.1f} m")
        for name, a, b in (("slope", z["slope"], slope), ("way to a hollow", z["far"], hollow)):
            print(f"{name} of a fifth, rank with the store's {spearmanr(a[ok], b[ok])[0]:.3f}, middle {np.median(a[ok]):.3g} for {np.median(b[ok]):.3g}")
        lift = np.maximum(z["high"], 0) / z["x"]
        print(f"ground not above its stream {100 * (z['high'][ok] <= 0).mean():.1f} % of fifths; slope to the stream over slope underfoot, by fifth, slowest first:", [round(float(np.median((lift / np.maximum(slope, 1e-3))[:, k][ok[:, k]])), 2) for k in range(5)])
    rule = tights(path, store, ways, found)
    np.testing.assert_array_equal(rule["slope underfoot"] > 0, g.tight[1])
    for k, v in rule.items():
        print(f"{k}: % tight", {n: round(100 * float(v[on & there].mean()), 1) for n, on in ((n, h[:, None]) for n, h in g.regions.items())})


def field(store, lines, pieces, beside, out):
    from burns_old import course
    from scipy.spatial import cKDTree

    from wold.history.guard import BRITAIN
    from wold.store import fetch

    high = np.nan_to_num(fetch(BRITAIN, "open", store).fields["elevation"])
    at = np.argwhere(high >= peat_sample.HILL_M)
    at = at[1230 - at[:, 0] < 660]  # the border lies south of this
    with np.load(pieces) as z:
        points = np.concatenate([course(lines), z["shore"], z["at"][~(z["in_peat"] & ~z["on_lines"])[z["which"]]]])
    dem, tree = np.load(beside + "-dem.npy", mmap_mode="r"), cKDTree(points, balanced_tree=False, compact_nodes=False)
    k = np.arange(RES / 2, 1000, RES)
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    x, near = tree.query(np.stack([(at[:, 1, None] * 1000 + dx).ravel(), (BRITAIN[3] - at[:, 0, None] * 1000 - dy).ravel()], 1), workers=-1)
    px, py = points[near].T
    own = dem[(at[:, 0, None] * 20 + (dy // RES).astype(int)).ravel(), (at[:, 1, None] * 20 + (dx // RES).astype(int)).ravel()]
    lift = own - np.nan_to_num(dem[((BRITAIN[3] - py) // RES).astype(int), (px // RES).astype(int)])
    np.savez_compressed(out, at=at, x=np.clip(x, RES / 2, 5000).reshape(len(at), -1).astype("f4"), high=np.nan_to_num(lift).reshape(len(at), -1).astype("f4"))
    print(f"{len(at):,} squares")


def pits(path, store, found, folder):
    """Each boring is foretold by curves set on pits outside its 100 km square, as in hill_share.py."""
    from pathlib import Path

    from hill_held import kind, steep
    from hill_share import fit
    from pits_gley import table

    from wold.history.guard import BRITAIN, before
    from wold.store import fetch

    f, drift = fetch(BRITAIN, "open", store).fields, before(store)["superficial_class"]
    index, spare = np.full(drift.shape, -1), np.full(drift.shape, np.nan)
    with np.load(found) as z:
        index[tuple(z["at"].T)], x, high = np.arange(len(z["at"])), z["x"].astype(float), z["high"].astype(float)
    with np.load(path) as z:
        spare[tuple(z["at"].T)] = (z["k_pr"] - z["k_sun"]).sum(1) / 365.25
    sets = []
    for name in ("NSIsite", "AUGERsite"):
        rows = []
        for q in table(Path(folder) / f"{name}.build.jsonl"):
            what, deg = kind(str(q["SUBGROUP"])), steep(q)
            if not q["EASTING"] or deg is None or what in ("", "peat"):
                continue
            e, n = float(q["EASTING"]), float(q["NORTHING"])
            r, c = 1229 - int(n // 1000), int(e // 1000)
            if 0 <= r < drift.shape[0] and 0 <= c < drift.shape[1] and index[r, c] >= 0 and not np.nan_to_num(drift[r, c]) and spare[r, c] > 0:
                rows.append((what != "free", deg, r, c, (19 - int(n % 1000 // RES)) * 20 + int(e % 1000 // RES)))
        held, deg, r, c, k = (np.array(v) for v in zip(*rows, strict=True))
        i, rain = index[r, c], spare[r, c]
        half = 2 * x[i].mean(1)
        shape = np.maximum(fall(high[i, k], x[i, k], half), 1e-7)
        flow = flows(np.nan_to_num(f["rock_unit"][r, c]).astype(int), np.zeros(len(r), int))[1]
        tan, one = np.tan(np.radians(deg)), np.ones(len(r))
        sets.append((held, deg, r // 100 * 100 + c // 100, {
            "one share": np.c_[one],
            "slope": np.c_[one, tan],
            "slope, and tight by slope": np.c_[one, tan, 1000 * flow * tan / half < rain],
            "slope, and tight by mound": np.c_[one, tan, 1000 * flow * shape < rain],
            "slope, and rain over the mound's shape": np.c_[one, tan, np.log(rain / shape)],
            "rain over the mound's shape": np.c_[one, np.log(rain / shape)],
            "slope, and that shape at 1 m up or more": np.c_[one, tan, np.log(rain / fall(np.maximum(high[i, k], 1), x[i, k], half))],
        }))
    (yes, _, block, xs), (held, deg, region, zs) = sets
    print(f"{len(yes)} pits, {len(held)} borings in {len(np.unique(region))} squares of 100 km")
    for name in ("slope, and tight by slope", "slope, and tight by mound"):
        t = zs[name][:, 2] > 0
        u = xs[name][:, 2] > 0
        print(f"{name[7:]}: pits held {yes[u].mean():.3f} of {u.sum()} tight, {yes[~u].mean():.3f} of {(~u).sum()} not; borings by slope, tight then not:",
              [(lo, *(f"{held[q].mean():.2f} of {q.sum()}" for q in (b & t, b & ~t) if q.any())) for lo, hi in CODES for b in [(deg >= lo) & (deg < hi)]])
    of, rng = [np.flatnonzero(region == b) for b in np.unique(region)], np.random.default_rng(18)
    draws, miss = [np.concatenate([of[j] for j in rng.integers(len(of), size=len(of))]) for _ in range(1000)], {}
    for name, z in zs.items():
        told = np.empty(len(held))
        for b in np.unique(region):
            told[region == b] = 1 / (1 + np.exp(-z[region == b] @ fit(xs[name][block != b], yes[block != b])))
        miss[name] = (told - held) ** 2
        gain = miss.get("slope", miss[name]) - miss[name]
        print(f"{name}: Brier {miss[name].mean():.4f}; better than slope in {100 * np.mean([gain[d].mean() > 0 for d in draws]):.0f} of 100 draws, gain {np.percentile([gain[d].mean() for d in draws], [5, 95]).round(4).tolist()}; curve on all pits {fit(xs[name], yes).round(3).tolist()}")
    less = miss["slope, and tight by slope"] - miss["slope, and tight by mound"]
    print("tight by mound better than tight by slope, 5 to 95 %:", np.percentile([less[d].mean() for d in draws], [5, 95]).round(4).tolist())
    for name in ("slope, and tight by slope", "slope, and tight by mound"):
        t = zs[name][:, 2] > 0
        bands = [(deg >= lo) & (deg < hi) for lo, hi in CODES]
        assert np.sum(bands, 0).all()  # so the weights add up to one
        more = [np.sum([b[d].mean() * (held[d][b[d] & t[d]].mean() - held[d][b[d] & ~t[d]].mean()) for b in bands]) for d in draws]
        print(f"{name[7:]}: held more often than the rest on like slopes by, 5 to 95 %:", np.nanpercentile(more, [5, 50, 95]).round(3).tolist())


def score(path, store, ways, countries, found, *archives):
    g = pit_layer.Ground(path, store, ways, countries, till="first")
    r, c = g.at.T
    with np.load(pan_nation.PEAT) as m:
        assert (m["part"][r, c] == 1).all()
        ground = m["percent"][r, c] / 100.0
    with np.load(path) as z, np.load(peat_sample.PICKED) as q:
        cool = (z["k_tas"][q["square"]].max(1) <= peat.BLANKET_WARMEST)[:, None]
    half, deep, south = till_side._targets(g, countries)
    with np.load(peat_deep.OUT) as z:
        rows = dict(zip(map(tuple, z["at"]), z["share"][:, peat_deep.CUTS.index(peat_deep.DEEP)], strict=True))
    thick = np.where(south["England"], [rows.get(tuple(v), 0.0) for v in g.at], ground)  # Wales's map is deep peat alone
    scot, high = g.regions["Scotland"], g.high[:, 0]
    regions = {"Britain": (scot | ~scot, half, ground, peat.BOG_M), "Scotland": (scot, half, ground, peat.BOG_M), "Scottish hills": (scot & high, half, ground, peat.BOG_M)}
    regions |= {f"{k}, deep": (south[k], deep, thick, peat_deep.DEEP) for k in ("England", "Wales", "south")}
    up = tight_leak.ground(store)["elevation"][r, c]
    middle = south["Wales"] & (up >= peat_sample.HILL_M) & (up < 400)
    regions |= {"Wales 200 to 400 m, deep": (middle, deep, thick, peat_deep.DEEP), "the rest of Wales, deep": (south["Wales"] & ~middle, deep, thick, peat_deep.DEEP)}
    shut, perched, _ = rock_capacity.depths(g, *archives, till_side._till_mask(store, g.at))
    held = np.where(cool, g.held, 0)
    bare, slope = g.high & g.bare & cool, tight_leak.ground(store, till="first")["parts"][2]
    odds = {k: 1 / (1 + np.exp(-(PITS[0] + PITS[1] * slope + PITS[2] * k))) for k in (0, 1)}

    def lay(t, cut, some=False):
        """Squares of bog. `some`: on bare hills tight ground holds its water as often as pits on ground tight by the mound do, and not always."""
        full, rest = (np.where(bare & some, odds[1], 1), np.where(bare & some, odds[0], held))
        return (np.where(g.there, t * full * (shut >= cut) + (1 - t) * rest * (perched >= cut), 0) * g.free[:, None]).mean(-1)

    lead = lambda b, t, by: float(np.subtract(*right(b, t, by)))  # noqa: E731
    first = None
    for rock in pit_layer.ROCK:
        rules = tights(path, store, ways, found, rock)
        for name, t in (rules | {SOME: rules["mound"]}).items():
            by = {cut: lay(t, cut, name == SOME) for cut in (peat.BOG_M, peat_deep.DEEP)}
            first = first or by
            print(f"\n== {name}, rock over {rock}")
            for k, (on, label, share, cut) in regions.items():
                b = by[cut][:, on]
                told = [[round(lead(a, v[on], w[on]), 2) for a in b] for v in (label, share) for w in (g.wet, g.drained)]
                near = [round(float(np.corrcoef(a, share[on])[0, 1]), 3) for a in b]
                print(f"{k}: mapped {100 * label[on].mean():.2f} by half squares, {100 * share[on].mean():.2f} by ground; grown {(100 * b.mean(1)).round(2).tolist()}; lead by half squares, wettest {told[0]} drained {told[1]}; by ground, wettest {told[2]} drained {told[3]}; r {near}", flush=True)
            print("Wales, deep, on ground the old rule calls tight:", (100 * (np.where(g.tight[1] & g.there, t * (shut >= peat_deep.DEEP), 0) * g.free[:, None]).mean(-1)[:, south["Wales"]].mean(1)).round(2).tolist())
            if rock == 1:  # would a deeper mark for peat than the map's 0.4 m mend the middle of Wales?
                print("Wales 200 to 400 m, % of ground grown over 0.4, 0.5, 0.6 m:", [(100 * lay(t, cut, name == SOME)[:, middle].mean(1)).round(2).tolist() for cut in (peat_deep.DEEP, 0.5, 0.6)])
            if by is not first:
                for k in ("Britain", "Scottish hills", "south, deep"):
                    on, label, _, cut = regions[k]
                    print(f"{k}, less the first rule, 5 to 95 % over blocks, lead over wettest and drained:", [till_side._boot(g.at[on], by[cut][a, on], first[cut][a, on], label[on], g.wet[on], g.drained[on])[1][:, 3:].T.tolist() for a in range(3)], flush=True)


if __name__ == "__main__":
    {"ground": ground, "check": check, "field": field, "pits": pits, "score": score}[sys.argv[1]](*sys.argv[2:])
