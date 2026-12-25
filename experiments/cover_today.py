"""What grows today on wights' Lakes and Rannoch squares, as shares of each 250 m cell (cover_today.yaml). The mask comes first: a cell it covers is never asked for.

uv run python experiments/cover_today.py mask            # which cells may be opened; opens no map
uv run python experiments/cover_today.py take PLACE OUT  # fetch, sort and keep OUT/PLACE.npz"""

import csv
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
import shapely
import yaml
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT

ROOT = Path(__file__).parents[1]
SAID = yaml.safe_load(Path(__file__).with_suffix(".yaml").read_text())
KINDS = SAID["kinds"]
CELL, FINE = 250, 10
SCOT = "https://ogc.nature.scot/geoserver/habitatsandspecies/wcs"
ENGLAND = "https://services.arcgis.com/JJzESW51TqeY9uat/arcgis/rest/services/Living_England_2022_2023/FeatureServer"
WORLD = "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"


def middles(place):
    x0, y0, x1, y1 = SAID["places"][place]["box"]
    return np.meshgrid(np.arange(x0 + CELL / 2, x1, CELL), np.arange(y1 - CELL / 2, y0, -CELL))  # row 0 in the north


def allowed(place):
    x, y = middles(place)
    ok = np.ones(x.shape, bool)
    for wood, (e, n) in SAID["kept_woods"].items():
        ok &= np.hypot(x - e, y - n) > SAID["kept_radius_m"]
    if SAID["places"][place]["england"]:
        part = {r["square"]: r["part"] for r in csv.DictReader(open(ROOT / "checks/data/wet_ground_split.csv"))}
        ok &= np.vectorize(lambda e, n: part.get(f"{int(e // 1e4)}_{int(n // 1e4)}") == "build")(x, y)
    return ok


def window(place):
    """The rectangle that may be asked for, and the mask; refuses a mask that is not one rectangle."""
    ok, (x, y) = allowed(place), middles(place)
    box = x[ok].min() - CELL / 2, y[ok].min() - CELL / 2, x[ok].max() + CELL / 2, y[ok].max() + CELL / 2
    if ok.sum() * CELL**2 != (box[2] - box[0]) * (box[3] - box[1]):
        raise ValueError("the open cells are not one rectangle")
    return tuple(int(v) for v in box), ok


def get(url, **query):
    with urllib.request.urlopen(urllib.request.Request(f"{url}?{urllib.parse.urlencode(query, doseq=True)}", headers={"User-Agent": "wold"}), timeout=120) as r:
        return r.read()


def frame(box):
    return rasterio.transform.from_origin(box[0], box[3], FINE, FINE), ((box[3] - box[1]) // FINE, (box[2] - box[0]) // FINE)


def scotland(box, layer):
    raw = get(SCOT, service="WCS", version="2.0.1", request="GetCoverage", coverageId=f"habitatsandspecies__{layer}", format="image/tiff", subset=[f"E({box[0]},{box[2]})", f"N({box[1]},{box[3]})"])
    with MemoryFile(raw) as f, f.open() as src:
        a, (at, shape) = src.read(1), frame(box)
        if a.shape != shape or src.transform != at:
            raise ValueError(f"asked for {shape} at {at}, given {a.shape} at {src.transform}")
    return a


def england(box):
    """Outlines burnt at 10 m, by the class at each middle."""
    at, shape = frame(box)
    out, codes = np.zeros(shape, "uint8"), {k: i + 1 for i, k in enumerate(SAID["living_england"])}
    for zone in range(1, 14):
        got, page = [], None
        while page is None or page.get("properties", {}).get("exceededTransferLimit") or page.get("exceededTransferLimit"):
            page = json.loads(get(f"{ENGLAND}/{zone}/query", where="1=1", geometry=f"{box[0] + 1},{box[1] + 1},{box[2] - 1},{box[3] - 1}", geometryType="esriGeometryEnvelope", inSR=27700, outSR=27700,
                                  spatialRel="esriSpatialRelIntersects", outFields="Prmry_H", orderByFields="OBJECTID", resultOffset=len(got), resultRecordCount=1000, f="geojson"))
            if "error" in page:
                raise OSError(page["error"])
            got += page["features"]
        clip = [(shapely.make_valid(shapely.geometry.shape(f["geometry"])).intersection(shapely.box(*box)), codes[f["properties"]["Prmry_H"]]) for f in got if f["geometry"]]
        if clip := [(g, v) for g, v in clip if not g.is_empty and g.area > 0]:
            out = np.maximum(out, rasterize(clip, out_shape=shape, transform=at, fill=0, dtype="uint8"))
    return out


def world(box, tile):
    at, shape = frame(box)
    with rasterio.open(WORLD.format(tile)) as src, WarpedVRT(src, crs="EPSG:27700", transform=at, height=shape[0], width=shape[1]) as v:
        return v.read(1)


def shares(fine, classes, ok):
    """Share of each cell by kind; nan in a masked cell. A pixel without a class is in no kind."""
    n, out = CELL // FINE, {}
    rows, cols = fine.shape[0] // n, fine.shape[1] // n
    if odd := set(np.unique(fine)) - {0} - set(classes):
        raise ValueError(f"classes not named: {odd}")
    for kind in KINDS:
        is_kind = np.isin(fine, [c for c, k in classes.items() if k == kind])
        a = np.full(ok.shape, np.nan, "f4")
        a[ok] = is_kind.reshape(rows, n, cols, n).mean((1, 3)).ravel()
        out[kind] = a
    return out


def take(place, to):
    box, ok = window(place)
    here = SAID["places"][place]
    if here["england"]:
        fine, classes = england(box), {i + 1: k for i, k in enumerate(SAID["living_england"].values())}
        second = None
    else:
        fine, second = (scotland(box, f"HLCM_2024_EUNIS_{n}") for n in ("LEVEL2", "LEVEL2_V2"))
        classes = SAID["scotland"]
    wc = world(box, here["tile"])
    out, other = shares(fine, classes, ok), shares(wc, SAID["worldcover"], ok)
    head = dict(place=place, box=here["box"], cell_m=CELL, row_0="north", kinds=KINDS, opened=box, source="Living England 2022-23" if here["england"] else "Scotland Habitat and Land Cover Map 2024, EUNIS level 2",
                credit=SAID["credit"]["england" if here["england"] else "scotland"], beside="ESA WorldCover 2021 v200, under worldcover/", credit_beside=SAID["credit"]["worldcover"])
    to = Path(to)
    to.mkdir(parents=True, exist_ok=True)
    if (to / f"{place}.npz").exists():
        raise FileExistsError(to / f"{place}.npz")
    np.savez_compressed(to / f"{place}.npz", head=json.dumps(head), open=ok, **out, **{f"worldcover/{k}": v for k, v in other.items()})
    print(place, f"{ok.sum() * CELL**2 / 1e6:.0f} km2 of {ok.size * CELL**2 / 1e6:.0f} opened, {box}")
    for k in KINDS:
        print(f"  {k:8s} {100 * np.nanmean(out[k]):5.1f} %   WorldCover {100 * np.nanmean(other[k]):5.1f} %")
    print(f"  no class {100 * (fine == 0).mean():.1f} %   WorldCover {100 * (wc == 0).mean():.1f} %")
    named = np.vectorize(lambda c, d: d.get(c, "none"), otypes=[object])
    a, b = named(fine, classes), named(wc, SAID["worldcover"])
    for k in KINDS:
        if (a == k).mean() > 0.005:
            print(f"  {k} is in WorldCover: " + ", ".join(f"{j} {(b[a == k] == j).mean():.2f}" for j in KINDS if (b[a == k] == j).mean() >= 0.05))
    if second is not None:
        c = named(second, classes)
        print(f"  under 75 % sure: {(second > 0).mean():.2f} of the ground; the next guess another kind on {((second > 0) & (c != a)).mean():.2f}")
        pairs = {(i, j): float(((a == i) & (c == j)).mean()) for i in KINDS for j in KINDS if i != j}
        print("  first and next: " + ", ".join(f"{i} or {j} {v:.3f}" for (i, j), v in sorted(pairs.items(), key=lambda p: -p[1])[:8]))


if __name__ == "__main__":
    if sys.argv[1] == "mask":
        for place in SAID["places"]:
            x, y = middles(place)
            near = min((float(np.hypot(x - e, y - n).min()) / 1e3, w) for w, (e, n) in SAID["kept_woods"].items())
            box, ok = window(place)
            print(place, f"{ok.sum()} of {ok.size} cells may be opened, {ok.mean():.2f}; ask only for {box}; nearest kept wood {near[1]}, {near[0]:.0f} km")
    else:
        take(*sys.argv[2:])
