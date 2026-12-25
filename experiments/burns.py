"""How far apart streams are, by the lines that wold drains to, by a fuller open map and by the rule for hollows (burns.yaml). No peat map is read.

uv run python experiments/burns.py points OUT.npz                 the map's streams as points 20 m apart; a minute
uv run python experiments/burns.py ways POINTS.npz LINES STORE OUT.npz     a minute; WOLD_RAW_PATH set
uv run python experiments/burns.py tell OUT.npz
uv run python experiments/burns.py hand OUT.npz FILE.npz          the mean way of each square, for runs of bogs
uv run python experiments/burns.py nation POINTS.npz LINES STORE DIR     the same for all Britain, as DIR/ways-britain-NAME.npz, named by what it holds; five minutes"""

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pyogrio
import shapely
from peat_streams import gathered
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from wold.grid import Grid
from wold.habitat import hollows
from wold.history.guard import BRITAIN
from wold.history.start import LINES_ACROSS, LINES_M, to_channel
from wold.rivers import directions
from wold.sources import Raw
from wold.sources.ground import BEDROCK, SUPERFICIAL
from wold.sources.terrain import os_terrain50
from wold.store import fetch

STEP, SPOT, PAD, FAR = 20.0, 50, 30, 5000.0  # m between points; m between spots; pixels round a square; m
UPLAND_M, NORTH_KM = 200.0, 550
HARD = ("felsic_igneous", "mafic_igneous", "volcaniclastic", "metamorphic_psammite_quartzite", "metamorphic_pelite_schist", "gneiss_migmatite")
KINDS = ("peat", "till", "other drift", "bare, hard rock", "bare, sandstone", "bare, limestone or chalk", "bare, mudstone", "bare, other")
BARE = {"sandstone": 4, "limestone": 5, "chalk": 5, "mudstone_shale": 6} | dict.fromkeys(HARD, 3)


def spread(lines) -> tuple[np.ndarray, np.ndarray]:
    """Points along lines, east and north, and the metres each stands for."""
    lines = shapely.get_parts(lines)
    long = shapely.length(lines)
    n = np.maximum(np.ceil(long / STEP).astype(int), 1)
    which = np.repeat(np.arange(len(lines)), n)
    k = np.arange(len(which)) - np.repeat(np.cumsum(n) - n, n)
    p = shapely.line_interpolate_point(lines[which], (k + 0.5) / n[which], normalized=True)
    return shapely.get_coordinates(p), (long / n)[which]


def points(out: str) -> None:
    path = Raw.default(download=False).get("os_vmd", "os_vmd/vmdvec_gb_esri_shape.zip")
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if re.search(r"SurfaceWater_(Line|Area)\.shp$", n)]
    at, metres = [], []
    for name in names:
        shape = pyogrio.read_dataframe(f"/vsizip/{path}/{name}", columns=[]).geometry.values
        line = name.endswith("Line.shp")
        xy, m = spread(shape if line else shapely.boundary(shape))
        at.append(xy.astype("f4"))
        metres.append((m if line else 0 * m).astype("f4"))  # a shore is a place to drain to, and no length of stream
    np.savez(out, at=np.concatenate(at), metres=np.concatenate(metres))
    print(f"{len(names)} sheets, {sum(map(len, at)):,} points, {sum(m.sum() for m in metres) / 1e6:,.0f} thousand km of line")


def kinds(drift, rock) -> np.ndarray:
    d, r = np.array(SUPERFICIAL)[drift], np.array(BEDROCK)[rock]
    bare = np.array([BARE.get(k, 7) for k in r])
    return np.select([d == "peat", (d == "till") | (d == "other_diamicton"), d != "none_mapped"], [0, 1, 2], bare)


def ways(found: str, lines: str, store: str, out: str) -> None:
    at = np.load(Path(__file__).with_name("peat_sample.npz"))["at"]
    f = {k: v[at[:, 0], at[:, 1]] for k, v in fetch(BRITAIN, "open", store).fields.items() if k in ("elevation", "slope", "superficial_class", "bedrock_class")}
    with np.load(found) as z:
        p, metres = z["at"], z["metres"]
    north = BRITAIN[3]
    r, c = np.floor((north - p[:, 1]) / 1000).astype(int), np.floor(p[:, 0] / 1000).astype(int)
    ok = (r >= 0) & (r < 1230) & (c >= 0) & (c < 660)
    km = np.bincount((r * 660 + c)[ok], metres[ok], 1230 * 660)[at[:, 0] * 660 + at[:, 1]] / 1000
    with np.load(lines) as z:
        cell, down = z["cell"], z["down"]
    lr, lc = np.divmod(cell, LINES_ACROSS)
    course = np.stack([(lc + 0.5) * LINES_M, north - (lr + 0.5) * LINES_M], 1)
    to = np.where(down >= 0, down, np.arange(len(down)))
    step = np.hypot(lr - lr[to], lc - lc[to]) * LINES_M
    km_now = np.bincount(lr // 20 * 660 + lc // 20, step, 1230 * 660)[at[:, 0] * 660 + at[:, 1]] / 1000
    k = np.arange(SPOT / 2, 1000, SPOT)
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    spots = np.stack([(at[:, 1, None] * 1000 + dx).ravel(), (north - at[:, 0, None] * 1000 - dy).ravel()], 1)
    now = cKDTree(course).query(spots)[0].reshape(len(at), -1)
    mapped = np.minimum(cKDTree(p).query(spots, distance_upper_bound=FAR)[0].reshape(len(at), -1), now)
    dem = os_terrain50(Raw.default(download=False), Grid("EPSG:27700", 50.0, *BRITAIN)).astype("f4")
    river = np.zeros(dem.shape, bool)
    river.ravel()[cell] = True
    rule = np.empty(now.shape, "f4")
    for i, (a, b) in enumerate(at):
        t, s = max(a * 20 - PAD, 0), max(b * 20 - PAD, 0)
        box = (slice(t, a * 20 + 20 + PAD), slice(s, b * 20 + 20 + PAD))
        z = np.nan_to_num(dem[box])
        area = gathered(directions(z, np.zeros(z.shape, bool)), z) * 0.0025
        on = hollows(dem[box], np.zeros(z.shape, bool), river[box], area, 50.0)
        far = 50 * np.maximum(distance_transform_edt(~on), 0.5) if on.any() else np.full(z.shape, PAD * 50.0)
        rule[i] = far[a * 20 - t : a * 20 - t + 20, b * 20 - s : b * 20 - s + 20].ravel()
    np.savez_compressed(out, at=at, km_now=km_now, km_map=km, taken=to_channel(lines, at), now=now.astype("f4"), mapped=mapped.astype("f4"), hollow=rule,
                        kind=kinds(np.nan_to_num(f["superficial_class"]).astype(int), np.nan_to_num(f["bedrock_class"]).astype(int)), high=f["elevation"], slope=f["slope"])


def tell(path: str) -> None:
    z = dict(np.load(path))
    up, north = z["high"] > UPLAND_M, 1230 - z["at"][:, 0] > NORTH_KM
    mean = {k: z[k].mean(1) for k in ("now", "mapped", "hollow")}
    print("the way now by 400 spots over that by the 25 that bogs take, middle:", f"{np.median(mean['now'] / z['taken']):.3f}")
    print("km a km2 now, by the map | middle spot, m: now, map, hollows | mean of a square, middle square, m: now, map, hollows | map over now, hollows over map")
    def row(name, on):
        if on.sum() < 20:
            return print(f"{name:34}{on.sum():5} squares, too few")
        spot = [np.median(z[k][on]) for k in mean]
        way = [np.median(v[on]) for v in mean.values()]
        print(f"{name:34}{on.sum():5}  {z['km_now'][on].mean():.2f} {z['km_map'][on].mean():.2f} | " + " ".join(f"{v:4.0f}" for v in spot) + " | " + " ".join(f"{v:4.0f}" for v in way)
              + f" | {np.median(mean['mapped'][on] / z['taken'][on]):.2f} {np.median(mean['hollow'][on] / mean['mapped'][on]):.2f}")
    row("lowland", ~up)
    for name, side in (("upland", up), ("upland, north", up & north), ("upland, south", up & ~north)):
        row(name, side)
        for j, k in enumerate(KINDS):
            row("   " + k, side & (z["kind"] == j))
    for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 90)):
        row(f"upland, slope {lo} to {hi} degrees", up & (z["slope"] >= lo) & (z["slope"] < hi))


def hand(path: str, out: str) -> None:
    with np.load(path) as z:
        np.savez(out, square=np.load(Path(__file__).with_name("peat_sample.npz"))["square"], at=z["at"], lines=z["taken"], mapped=z["mapped"].mean(1), hollow=z["hollow"].mean(1), km_lines=z["km_now"], km_mapped=z["km_map"], kind=z["kind"])



SPOTS = 10  # each way in a square
CREDIT = "Contains OS data (c) Crown copyright and database right 2026, Open Government Licence v3.0"


def nation(found: str, lines: str, store: str, folder: str) -> None:
    """Mean way, m, from the ground of each square kilometre to the nearest channel: `lines`, the river lines alone, and `mapped`, the map's streams with them; and km of stream a km2.
    Row 0 is the north, as a store has it; nan off the land."""
    f = fetch(BRITAIN, "open", store).fields
    land = np.nan_to_num(f["land_fraction"]) > 0
    at = np.argwhere(land)
    with np.load(found) as z:
        p, metres = z["at"], z["metres"]
    with np.load(lines) as z:
        lr, lc = np.divmod(z["cell"], LINES_ACROSS)
    north = BRITAIN[3]
    trees = cKDTree(np.stack([(lc + 0.5) * LINES_M, north - (lr + 0.5) * LINES_M], 1)), cKDTree(p, balanced_tree=False, compact_nodes=False)
    k = (np.arange(SPOTS) + 0.5) * 1000 / SPOTS
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    out = {n: np.full(land.shape, np.nan, "f4") for n in ("lines", "mapped")}
    for part in np.array_split(np.arange(len(at)), 40):
        a = at[part]
        spots = np.stack([(a[:, 1, None] * 1000 + dx).ravel(), (north - a[:, 0, None] * 1000 - dy).ravel()], 1)
        now = trees[0].query(spots, workers=2)[0]
        near = np.minimum(now, trees[1].query(spots, distance_upper_bound=FAR, workers=2)[0])
        for n, v in (("lines", now), ("mapped", near)):
            out[n][a[:, 0], a[:, 1]] = v.reshape(len(a), -1).mean(1)
    r, c = np.floor((north - p[:, 1]) / 1000).astype(int), np.floor(p[:, 0] / 1000).astype(int)
    ok = (r >= 0) & (r < 1230) & (c >= 0) & (c < 660)
    out["km_mapped"] = np.where(land, np.bincount((r * 660 + c)[ok], metres[ok], 1230 * 660).reshape(1230, 660) / 1000, np.nan).astype("f4")
    name = hashlib.sha256(b"".join(v.tobytes() for v in out.values())).hexdigest()[:8]
    about = {"what": nation.__doc__, "lines": Path(lines).stem, "map": "OS VectorMap District, surface water lines and areas", "licence": "Open Government Licence v3.0", "credit": CREDIT, "bounds": BRITAIN}
    path = Path(folder) / f"ways-britain-{name}.npz"
    np.savez_compressed(path, **out, about=json.dumps(about))
    print(path, f"{len(at):,} squares; middle way {np.nanmedian(out['lines']):.0f} m by lines, {np.nanmedian(out['mapped']):.0f} by the map")


if __name__ == "__main__":
    {"points": points, "ways": ways, "tell": tell, "hand": hand, "nation": nation}[sys.argv[1]](*sys.argv[2:])
