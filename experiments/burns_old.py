"""Mapped streams without cut ditches, and without those that lie wholly in peat (burns_old.yaml). No peat depth or peat map is read, only the open geology map.

uv run python experiments/burns_old.py pieces STORE LINES OUT.npz       two minutes; WOLD_RAW_PATH set
uv run python experiments/burns_old.py ditch PIECES.npz [judge T K G]    seconds
uv run python experiments/burns_old.py ways PIECES.npz WAYS.npz LINES T K G     the way to a channel on the squares of burns.py; a minute
uv run python experiments/burns_old.py nation PIECES.npz WAYS-BRITAIN.npz LINES STORE DIR     DIR/ways-NAME.npz for all Britain and DIR/ways-squares-NAME.npz for those of burns.py; a minute"""

import hashlib
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import shapely
from burns import CREDIT, FAR, KINDS, NORTH_KM, SPOT, SPOTS, UPLAND_M, spread
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy.spatial import cKDTree

from wold.history.guard import BRITAIN
from wold.history.start import LINES_ACROSS, LINES_M
from wold.sources import Raw
from wold.sources.ground import SUPERFICIAL, _bgs
from wold.store import fetch

CUT = {"drain", "dike", "dyke", "ditch", "sewer", "cut", "lode", "canal"}
NATURAL = {"burn", "beck", "brook", "gill", "sike", "stream", "bourne", "water"}
FIRST = {"allt", "nant", "afon"}  # Gaelic and Welsh say it first
NEAR_M, ON_LINES_M = 25.0, 60.0
TRY = (3.0, 6.0, 10.0), (0.6, 0.7, 0.8, 0.9), (1.0, 2.0, 3.0, 90.0)  # degrees of turn; share of points; degrees of slope
ENDS = 0.98  # a piece too short to turn is judged by its ends


def called(name) -> int:
    """1 a cut water by its name, 0 a natural one, -1 neither."""
    words = re.findall(r"[^\W\d_]+", name.lower() if isinstance(name, str) else "")
    if not words:
        return -1
    return 1 if words[-1] in CUT else 0 if words[-1] in NATURAL or words[0] in FIRST else -1


def course(lines: str) -> np.ndarray:
    with np.load(lines) as z:
        r, c = np.divmod(z["cell"], LINES_ACROSS)
    return np.stack([(c + 0.5) * LINES_M, BRITAIN[3] - (r + 0.5) * LINES_M], 1)


def pieces(store: str, lines: str, out: str) -> None:
    raw, f = Raw.default(download=False), fetch(BRITAIN, "open", store).fields
    path = raw.get("os_vmd", "os_vmd/vmdvec_gb_esri_shape.zip")
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if re.search(r"SurfaceWater_(Line|Area)\.shp$", n)]
    read = lambda kind: np.concatenate([shapely.get_parts(pyogrio.read_dataframe(f"/vsizip/{path}/{n}", columns=[]).geometry.values) for n in names if n.endswith(kind)])  # noqa: E731
    line, shore = read("Line.shp"), spread(shapely.boundary(read("Area.shp")))[0]
    long = shapely.length(line)
    a, b, mid = (shapely.get_coordinates(shapely.line_interpolate_point(line, k, normalized=True)) for k in (0, 1, 0.5))
    p, _ = spread(line)
    which = np.repeat(np.arange(len(line)), np.maximum(np.ceil(long / 20).astype(int), 1))
    square = lambda q: (np.clip(((BRITAIN[3] - q[:, 1]) // 1000).astype(int), 0, 1229), np.clip((q[:, 0] // 1000).astype(int), 0, 659))  # noqa: E731
    g = _bgs(str(raw.get("bgs625k", "bgs/superficial625k.geojson")), "EPSG:27700", "superficial")
    peat = rasterize(g.geometry[g["cls"] == SUPERFICIAL.index("peat")], (24_600, 13_200), transform=Affine(50, 0, 0, 0, -50, BRITAIN[3])).astype(bool)
    r, c = np.clip(((BRITAIN[3] - p[:, 1]) // 50).astype(int), 0, 24_599), np.clip((p[:, 0] // 50).astype(int), 0, 13_199)
    n = np.bincount(which, minlength=len(line))
    in_peat = np.bincount(which, peat[r, c], len(line)) == n
    on = np.bincount(which, cKDTree(course(lines)).query(p, distance_upper_bound=ON_LINES_M, workers=2)[0] < ON_LINES_M, len(line)) == n
    rivers = raw.get("os_open_rivers", "os_open_rivers/oprvrs_gpkg_gb.zip")
    o = pyogrio.read_dataframe(f"/vsizip/{rivers}/Data/oprvrs_gb.gpkg", layer="watercourse_link", columns=["watercourse_name"])
    said = np.array([called(v) for v in o["watercourse_name"]])
    o = gpd.GeoSeries(shapely.force_2d(o.geometry.values[said >= 0]))
    said, tree = said[said >= 0], shapely.STRtree(o.values)
    named = np.full((3, len(line)), -1)
    for j, q in enumerate((a, b, mid)):
        i, k = tree.query_nearest(shapely.points(q), max_distance=NEAR_M, all_matches=False)
        named[j, i] = said[k]
    named = np.where((named == named[0]).all(0), named[0], -1)
    np.savez(out, at=p.astype("f4"), which=which.astype("i4"), shore=shore.astype("f4"), long=long, straight=np.hypot(*(a - b).T) / np.maximum(long, 1e-6), mid=mid,
             slope=np.nan_to_num(f["slope"])[square(mid)], high=np.nan_to_num(f["elevation"])[square(mid)], in_peat=in_peat, on_lines=on, named=named)
    print(f"{len(line):,} pieces, {long.sum() / 1e6:,.0f} thousand km; wholly in peat {long[in_peat].sum() / 1e6:.0f}, on the river lines {long[on].sum() / 1e6:.0f}; named cut {long[named == 1].sum() / 1e3:,.0f} km, natural {long[named == 0].sum() / 1e3:,.0f} km")


def steady(at, which, many: int, turn: float) -> np.ndarray:
    """Of the points inside each piece, the share where the line turns by under `turn` degrees; nan with no point inside."""
    step = np.diff(at.astype(float), axis=0)
    way = np.arctan2(step[:, 1], step[:, 0])
    bend = np.abs((np.diff(way) + np.pi) % (2 * np.pi) - np.pi)
    inside = which[2:] == which[:-2]
    n = np.bincount(which[2:][inside], minlength=many)
    return np.where(n > 0, np.bincount(which[2:][inside], bend[inside] < np.radians(turn), many) / np.maximum(n, 1), np.nan)


def is_cut(z, turn: float, share: float, g: float) -> np.ndarray:
    s = steady(z["at"], z["which"], len(z["long"]), turn)
    return np.where(np.isnan(s), z["straight"] > ENDS, s > share) & (z["slope"] < g)


def ditch(path: str, half: str = "pick", *way: str) -> None:
    z = dict(np.load(path))
    turn = (z["mid"][:, 0] // 50_000 + z["mid"][:, 1] // 50_000).astype(int) % 2 == (half == "judge")
    share = lambda cut, on: z["long"][cut & on].sum() / z["long"][on].sum()  # noqa: E731
    drains, streams = turn & (z["named"] == 1), turn & (z["named"] == 0)
    high = z["high"] > UPLAND_M
    print(f"half that {half}s: named drains {z['long'][drains].sum() / 1e3:,.0f} km, streams {z['long'][streams].sum() / 1e3:,.0f} km. Called cut: of drains, of streams, of streams over 200 m")
    got = []
    for w in [tuple(map(float, way))] if way else itertools.product(*TRY):
        cut = is_cut(z, *w)
        got.append((share(cut, drains) - share(cut, streams), w, share(cut, drains), share(cut, streams), share(cut, streams & high)))
    for _, w, *v in sorted(got, reverse=True)[:6]:
        print(w, " ".join(f"{x:.3f}" for x in v))


def ways(path: str, before: str, lines: str, *way: str) -> None:
    z, w = np.load(path), dict(np.load(before))
    p, which, at = z["at"], z["which"], w["at"]
    cut = is_cut(z, *map(float, way)) & ~z["on_lines"]
    peat = z["in_peat"] & ~z["on_lines"]
    k = np.arange(SPOT / 2, 1000, SPOT)[::2] + SPOT / 2
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    spots = np.stack([(at[:, 1, None] * 1000 + dx).ravel(), (BRITAIN[3] - at[:, 0, None] * 1000 - dy).ravel()], 1)
    always = np.concatenate([course(lines), z["shore"]])
    out = {}
    for name, gone in (("all", np.zeros(len(cut), bool)), ("no ditches", cut), ("no peat", peat), ("neither", cut | peat)):
        tree = cKDTree(np.concatenate([always, p[~gone[which]]]), balanced_tree=False, compact_nodes=False)
        out[name] = tree.query(spots, distance_upper_bound=FAR, workers=2)[0].reshape(len(at), -1).mean(1)
    up, north = w["high"] > UPLAND_M, 1230 - at[:, 0] > NORTH_KM
    print("mean way of a square, middle square, m: now |", " | ".join(out), "| neither over now")
    for name, on in (("lowland", ~up), ("lowland, north", ~up & north), ("lowland, south", ~up & ~north), ("lowland under 10 m", w["high"] < 10), ("upland", up), ("upland, north", up & north),
                     *((f"upland {k}", up & (w["kind"] == j)) for j, k in enumerate(KINDS))):
        if on.sum() >= 20:
            print(f"{name:34}{on.sum():5}  {np.median(w['taken'][on]):4.0f} |", " ".join(f"{np.median(v[on]):5.0f}" for v in out.values()), f"| {np.median(out['neither'][on] / w['taken'][on]):.2f}")



def nation(path: str, britain: str, lines: str, store: str, folder: str) -> None:
    """Mean way, m, from the ground of each square kilometre to the nearest channel. `lines`: the river lines alone; `mapped`: the map's streams with them; `far`: those without streams
    wholly in peat on the open geology map. `upland`: true over 200 m. Row 0 is the north, as a store has it; nan off the land. The file by squares has them in the order of peat_sample.npz."""
    z, w = np.load(path), np.load(britain)
    keep = ~(z["in_peat"] & ~z["on_lines"])[z["which"]]
    tree = cKDTree(np.concatenate([z["at"][keep], z["shore"], course(lines)]), balanced_tree=False, compact_nodes=False)
    at = np.argwhere(np.isfinite(w["lines"]))
    k = (np.arange(SPOTS) + 0.5) * 1000 / SPOTS
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    way = np.full(w["lines"].shape, np.nan, "f4")
    for a in np.array_split(at, 40):
        spots = np.stack([(a[:, 1, None] * 1000 + dx).ravel(), (BRITAIN[3] - a[:, 0, None] * 1000 - dy).ravel()], 1)
        d = np.minimum(tree.query(spots, distance_upper_bound=FAR, workers=2)[0], FAR)
        way[a[:, 0], a[:, 1]] = d.reshape(len(a), -1).mean(1)
    way = np.clip(way, w["mapped"], np.maximum(w["lines"], w["mapped"]))  # ways over FAR are cut off above, and not by the river lines
    up = np.nan_to_num(fetch(BRITAIN, "open", store).fields["elevation"]) > UPLAND_M
    out = {"lines": w["lines"], "mapped": w["mapped"], "far": way, "upland": up}
    about = {"what": nation.__doc__, "lines": Path(lines).stem, "from": Path(britain).stem, "map": "OS VectorMap District; peat by BGS Geology 625k", "licence": "Open Government Licence v3.0",
             "credit": CREDIT + ". Contains British Geological Survey materials (c) UKRI", "bounds": BRITAIN}
    with np.load(Path(__file__).with_name("peat_sample.npz")) as q:
        few = {"square": q["square"], "at": q["at"]} | {k: v[q["at"][:, 0], q["at"][:, 1]] for k, v in out.items()}
    for kind, v in (("ways-", out), ("ways-squares-", few)):
        to = Path(folder) / f"{kind}{hashlib.sha256(b''.join(x.tobytes() for x in v.values())).hexdigest()[:8]}.npz"
        np.savez_compressed(to, **v, about=json.dumps(about))
        on = v["upland"] & np.isfinite(v["far"])
        print(to, f"{np.isfinite(v['far']).sum():,} squares, {on.sum():,} upland; there, middle:", " ".join(f"{k} {np.median(v[k][on]):.0f}" for k in ("lines", "mapped", "far")))


if __name__ == "__main__":
    {"pieces": pieces, "ditch": ditch, "ways": ways, "nation": nation}[sys.argv[1]](*sys.argv[2:])
