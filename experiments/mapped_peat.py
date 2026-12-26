"""Scotland's mapped peat on the boxes that were opened, and one score of both bog sets there (mapped_peat.yaml).

uv run python experiments/mapped_peat.py take BOX OUT.npz                       # fetch, clip and sort by class on 100 m cells
uv run python experiments/mapped_peat.py score BOX:MAP:READY:PARTS:USUAL ...    # once, on frozen files"""

import json
import sys
from pathlib import Path

import cover_today
import numpy as np
import shapely
import yaml
from rasterio.features import rasterize
from rasterio.transform import from_origin

ROOT = Path(__file__).parents[1]
SAID = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
WFS, LAYER = "https://ogc.nature.scot/geoserver/renewables/wfs", "renewables:carbonpeatlandmap2016"
CODES = [0, 1, 2, 3, 4, 5, -1, -2]
CELL, FINE, TILE, BLOCK = 100, 10, 5000, 5000


def name(code):
    return {-1: "unknown", -2: "no_soil"}.get(code, f"class_{code}")


def split(bounds):
    x0, y0, x1, y1 = (v // 1000 for v in bounds)
    part = np.load(ROOT / "checks/data/peat_map.npz")["part"][1230 - y1 : 1230 - y0, x0:x1]
    if (part == 3).any():
        raise SystemExit("a sealed square lies in the box")
    return part


def rectangles(ok):
    """The true cells of `ok` as rectangles, (row, column, row after, column after)."""
    out, top = [], 0
    for r in range(1, len(ok) + 1):
        if r == len(ok) or (ok[r] != ok[top]).any():
            edge = np.flatnonzero(np.diff(np.concatenate([[0], ok[top].astype(int), [0]])))
            out += [(top, a, r, b) for a, b in edge.reshape(-1, 2)]
            top = r
    return out


def tile(box):
    raw = json.loads(cover_today.get(WFS, service="WFS", version="2.0.0", request="GetFeature", typeNames=LAYER, propertyName="the_geom,importance", outputFormat="application/json", srsName="EPSG:27700", bbox=",".join(map(str, box)) + ",EPSG:27700"))
    if raw["numberMatched"] != len(raw["features"]):
        raise OSError("not all of the tile came")
    clip = shapely.box(*box)
    out = [(shapely.make_valid(shapely.geometry.shape(f["geometry"])).intersection(clip), CODES.index(int(f["properties"]["importance"])) + 1) for f in raw["features"]]
    out = [(g, v) for g, v in out if g.area > 0]
    shape = (box[3] - box[1]) // FINE, (box[2] - box[0]) // FINE
    return rasterize(out, out_shape=shape, transform=from_origin(box[0], box[3], FINE, FINE), fill=0, dtype="uint8") if out else np.zeros(shape, "uint8")


def take(which, out):
    cut(SAID["boxes"][which], split(SAID["boxes"][which]) > 0, out)


def cut(bounds, squares, out):
    """The classes on the squares of 1 km that are true; no others are asked for."""
    if Path(out).exists():
        raise FileExistsError(out)
    x0, y0, x1, y1 = bounds
    fine, n, km = np.zeros(((y1 - y0) // FINE, (x1 - x0) // FINE), "uint8"), TILE // 1000, 1000 // FINE
    for i in range(0, len(squares), n):
        for j in range(0, squares.shape[1], n):
            for r, c, r1, c1 in rectangles(squares[i : i + n, j : j + n]):
                r, c, r1, c1 = int(r) + i, int(c) + j, int(r1) + i, int(c1) + j
                fine[r * km : r1 * km, c * km : c1 * km] = tile((x0 + c * 1000, y1 - r1 * 1000, x0 + c1 * 1000, y1 - r * 1000))
    ok = np.kron(squares, np.ones((1000 // CELL,) * 2, bool))
    k = CELL // FINE
    shares = {name(c): np.where(ok, (fine == i + 1).reshape(ok.shape[0], k, ok.shape[1], k).mean((1, 3)), np.nan).astype("f4") for i, c in enumerate(CODES)}
    shares["peat"] = sum(shares[name(c)] for c in SAID["peat"])
    head = dict(box=bounds, cell_m=CELL, crs="EPSG:27700", row_0="north", unit="share of the cell", classes={name(c): SAID["classes"][c] for c in CODES}, peat="classes 1, 2 and 5", depth="none in the map", blank="nan: left out, not asked of the split", source=SAID["source"], licence="Open Government Licence v3.0", credit=SAID["credit"])
    np.savez_compressed(out, head=json.dumps(head), **shares)
    Path(out).chmod(0o444)
    print(f"{out}: {squares.mean():.0%} of the box; no class on {(fine == 0)[np.kron(squares, np.ones((km, km), bool))].mean():.2%} of it")


def cells(which, mapped, ready, parts, usual):
    """One row a cell with soil: place, part of the split, mapped shares, each set's peat, m, rain less evaporation, slope."""
    x0, y0, x1, y1 = SAID["boxes"][which]
    m, z = np.load(mapped), np.load(ready)
    p, u = np.load(parts), np.load(usual)
    x, y = p["cell_x"], p["cell_y"]
    assert np.array_equal(x, u["cell_x"]) and np.array_equal(y, u["cell_y"])
    order = np.lexsort((np.floor((y1 - z["y"]) / CELL) * 1e6 + np.floor((z["x"] - x0) / CELL),))
    assert np.allclose(z["x"][order], x) and np.allclose(z["y"][order], y)
    at = ((y1 - y) // CELL).astype(int), ((x - x0) // CELL).astype(int)
    soil = sum(m[name(c)][at] for c in CODES if c >= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(x=x, y=y, part=split(SAID["boxes"][which])[at[0] // 10, at[1] // 10], peat=m["peat"][at] / soil, wide=(m["peat"][at] + m["class_3"][at]) / soil, parts=p["cell_bog"][0], usual=u["cell_bog"][0],
                   rain=(z["k_pr"].sum(-1) - z["k_pet"].sum(-1))[order], flat=-z["b_tan"][order, 0])
    keep = soil >= 0.5
    if which != "rannoch":
        a, b, c, d = SAID["boxes"]["rannoch"]
        keep &= ~((x > a) & (x < c) & (y > b) & (y < d))
    return {k: v[keep] for k, v in out.items()}


def most(v, n):
    on = np.zeros(len(v), bool)
    on[np.argsort(-v, kind="stable")[:n]] = True
    return on


def told(t, deep=0.1, truth="peat"):
    real = t[truth] >= 0.5
    print(f"    mapped {real.mean():.1%} of {len(real):,} cells")
    block = np.unique(np.stack([t["x"] // BLOCK, t["y"] // BLOCK], 1), axis=0, return_inverse=True)[1].ravel()
    draws = np.random.default_rng(0).integers(0, block.max() + 1, (2000, block.max() + 1))
    for which in ("parts", "usual"):
        on = t[which] >= deep
        line = f"    {which:6} names {on.mean():.1%}; right {real[on].mean():.1%}, finds {on[real].mean():.1%}"
        for rule in ("rain", "flat"):
            r = most(t[rule], on.sum())
            hits = np.stack([np.bincount(block, v) for v in (on & real, on, r & real, r)])[:, draws].sum(-1)
            gain = hits[0] / np.maximum(hits[1], 1) - hits[2] / np.maximum(hits[3], 1)
            line += f"; {rule} in equal number right {real[r].mean():.1%}, gain {np.percentile(gain, 2.5):+.3f} to {np.percentile(gain, 97.5):+.3f}, better in {(gain > 0).mean():.1%}"
        print(line)


def score(*files):
    t = {f.split(":")[0]: cells(*f.split(":")) for f in files}
    every = {k: np.concatenate([v[k] for v in t.values()]) for k in next(iter(t.values()))}
    for which, v in (*t.items(), ("both", every)):
        for part, label in ((2, "test squares, the judge"), (1, "building squares, seen before")):
            on = v["part"] == part
            print(f"{which}, {label}")
            told({k: a[on] for k, a in v.items()})
    fresh = {k: a[every["part"] == 2] for k, a in every.items()}
    print("both, test squares, bog of 0.5 m or more")
    told(fresh, 0.5)
    print("both, test squares, peaty soils (class 3) counted as peat")
    told(fresh, 0.1, "wide")


if __name__ == "__main__":
    {"take": take, "score": score}[sys.argv[1]](*sys.argv[2:])
