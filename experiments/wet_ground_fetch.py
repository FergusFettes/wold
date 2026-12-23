"""Mapped fen, reedbed and wet pasture in England by 1 km square, hectares (wet_ground.yaml). Sealed squares are never asked for.

uv run python experiments/wet_ground_fetch.py deal     # the split, from the outline of England alone
uv run python experiments/wet_ground_fetch.py fetch    # build and test squares, into data/raw/phi_wet_5m
uv run python experiments/wet_ground_fetch.py pack     # checks/data/wet_ground.npz"""

import csv
import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import box

from wold.cards import deal

ROOT = Path(__file__).parents[1]
SPLIT, RAW = ROOT / "checks/data/wet_ground_split.csv", ROOT / "data/raw/phi_wet_5m"
URL = "https://services.arcgis.com/JJzESW51TqeY9uat/ArcGIS/rest/services/Priority_Habitats_Inventory_England/FeatureServer/0/query"
KINDS = {"fen": "Lowland fens", "flush": "Upland flushes fens and swamps", "reed": "Reedbeds", "rush": "Purple moor grass and rush pastures", "marsh": "Coastal and floodplain grazing marsh"}
PARTS = ("build", "test")
PAGE = 1000
OFFSET_M = 5  # outlines simplified by the service


def split() -> dict[str, str]:
    return {r["square"]: r["part"] for r in csv.DictReader(open(SPLIT))}


def ask(**query) -> dict:
    body = urllib.parse.urlencode(query | {"f": query.get("f", "geojson")}).encode()
    with urllib.request.urlopen(urllib.request.Request(URL, body, {"User-Agent": "wold"}), timeout=60) as r:
        out = json.load(r)
    if "error" in out:
        raise OSError(out["error"])
    return out


def fetch(square: str) -> None:
    to = RAW / f"{square}.geojson"
    if to.exists():
        return
    e, n = (int(v) * 10_000 for v in square.split("_"))
    # drawn in by 1 m so that nothing lying wholly in a neighbour is sent
    where = " OR ".join(f"MainHabs LIKE '%{k}%'" for k in KINDS.values())
    features = []
    while True:
        got = ask(where=where, geometry=f"{e + 1},{n + 1},{e + 9999},{n + 9999}", geometryType="esriGeometryEnvelope", inSR=27700, outSR=27700,
                  spatialRel="esriSpatialRelIntersects", outFields="MainHabs", maxAllowableOffset=OFFSET_M, geometryPrecision=0, orderByFields="OBJECTID", resultOffset=len(features), resultRecordCount=PAGE)["features"]
        features += got
        if len(got) < PAGE:
            break
    part = to.with_suffix(".part")
    part.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    part.rename(to)


def pack() -> None:
    parts = split()
    out = {k: np.zeros((1230, 660), "float32") for k in KINDS}
    part = np.zeros((1230, 660), "uint8")  # 1 build, 2 test, 3 sealed; row 0 in the north
    for square, name in parts.items():
        e, n = (int(v) * 10 for v in square.split("_"))
        part[1230 - n - 10:1230 - n, e:e + 10] = 1 + ("build", "test", "sealed").index(name)
        if name not in PARTS:
            continue
        for f in json.loads((RAW / f"{square}.geojson").read_text())["features"]:
            if f["geometry"] is None:  # smaller than the simplification
                continue
            shape = shapely.make_valid(shapely.geometry.shape(f["geometry"]))
            x0, y0, x1, y1 = shape.bounds
            for y in range(max(int(y0 // 1000), n), min(int(y1 // 1000), n + 9) + 1):
                for x in range(max(int(x0 // 1000), e), min(int(x1 // 1000), e + 9) + 1):
                    area = shape.intersection(box(x * 1000, y * 1000, x * 1000 + 1000, y * 1000 + 1000)).area / 1e4
                    for k, words in KINDS.items():
                        if words.lower() in f["properties"]["MainHabs"].lower():
                            out[k][1229 - y, x] += area
    np.savez_compressed(ROOT / "checks/data/wet_ground.npz", part=part, **out)


if __name__ == "__main__":
    if sys.argv[1] != "deal":
        sys.exit("closed: see `hold` in wet_ground.yaml")
    if sys.argv[1] == "deal":
        england = gpd.read_file(ROOT / "data/raw/ons/england_buc.geojson").geometry.union_all()
        squares = [f"{e}_{n}" for e in range(66) for n in range(123) if england.intersects(box(e * 1e4, n * 1e4, e * 1e4 + 1e4, n * 1e4 + 1e4))]
        with open(SPLIT, "w") as f:
            f.write("square,part\n" + "".join(f"{k},{v}\n" for k, v in deal(squares, "wet ground").items()))
    elif sys.argv[1] == "fetch":
        RAW.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(fetch, [k for k, v in split().items() if v in PARTS]))
    else:
        pack()
