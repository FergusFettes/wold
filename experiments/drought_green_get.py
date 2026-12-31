"""Cover and greenness round the 420 opened Dutch wells for experiments/drought_green.py. Reads the wells' places alone, no level.

uv run --with pyogrio python experiments/drought_green_get.py cover WELLS.csv      # what grows on each 10 m cell within 40 m; needs the parcel files in out/green
uv run python experiments/drought_green_get.py scenes      # Sentinel-2 scenes of the chosen weeks
uv run python experiments/drought_green_get.py clear WELLS.csv    # the scenes' own cloud class round each well
uv run python experiments/drought_green_get.py cells       # red, near infrared and the scene's own cloud class at each cell"""

import csv
import json

import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent.parent / "out" / "green"
TOP10 = "https://api.pdok.nl/brt/top10nl/ogc/v1/collections/terrein_vlak/items"
SEARCH = "https://earth-search.aws.element84.com/v1/search"
RD = "http://www.opengis.net/def/crs/EPSG/0/28992"
BOOKED = (2017, 2018, 2021, 2022)  # years of parcels; 2023's file is 3 GB and was left
WEEKS = {2018: ("07-15", "08-14"), 2022: ("08-05", "09-04")}  # about the end of the 60 days with least rain less evaporation, 7 and 30 August; the same weeks in the ordinary years
ORDINARY = (2017, 2021, 2023)
NEAR, EDGE, FEWEST = 40, 5, 8  # m from the well; m inside the edge of its field; cells needed
FARM, ROUGH, WOOD = 1, 2, 3
CLEAR = (4, 5)  # the scene's own classes for plants and bare ground


def ask(url, body=None):
    for k in range(6):
        try:
            q = urllib.request.Request(url, body and json.dumps(body).encode(), {"User-Agent": "python", "Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(q, timeout=90))
        except OSError:
            if k == 5:
                raise
            time.sleep(2 * (k + 1))


def wells(path):
    r = list(csv.DictReader(open(path)))
    return [x["bro_id"] for x in r], np.array([[float(x["x_rd"]), float(x["y_rd"])] for x in r])


def ground(at):
    x, y = at
    return ask(f"{TOP10}?" + urllib.parse.urlencode({"f": "json", "limit": 1000, "bbox": f"{x - 60},{y - 60},{x + 60},{y + 60}", "bbox-crs": RD, "crs": RD}))["features"]


def cover(path):
    """Farm grass: a parcel booked as lasting grass in all four years. Rough: heath by the topographic map or a parcel booked as nature's grass or heath, or grass on the map that no year books as a parcel. Wood: by the map, never booked."""
    import pyogrio
    import shapely

    ids, xy = wells(path)
    step = np.arange(-NEAR + 5, NEAR, 10)
    off = np.array([(a, b) for a in step for b in step if np.hypot(a, b) <= NEAR])
    pts = (xy[:, None] + off[None]).reshape(-1, 2)
    points, owner = shapely.points(pts), np.repeat(np.arange(len(xy)), len(off))
    booked = {}
    names = Counter()
    for year in BOOKED:
        file = OUT / f"brp_{year}.gpkg" if year > 2020 else OUT / f"BRP_Gewaspercelen_{year}.gdb"
        got = [pyogrio.raw.read(file, bbox=(x - 60, y - 60, x + 60, y + 60)) for x, y in xy]
        geom, cols = np.concatenate([g[2] for g in got]), [np.concatenate([g[3][j] for g in got]) for j in range(len(got[0][3]))]
        meta = pyogrio.read_info(file)
        assert "28992" in str(meta["crs"]), meta["crs"]
        fields = [f.lower() for f in meta["fields"]]
        what = cols[next(j for j, f in enumerate(fields) if f in ("gewas", "gws_gewas"))]
        kind = cols[next(j for j, f in enumerate(fields) if f in ("category", "categorie", "cat_gewascategorie"))]
        shapes = shapely.buffer(shapely.from_wkb(geom), -EDGE)
        a, b = shapely.STRtree(shapes).query(points, predicate="within")
        got = np.full(len(points), "", object)
        got[a] = what[b]
        edge = np.zeros(len(points), bool)
        a, _ = shapely.STRtree(shapely.from_wkb(geom)).query(points, predicate="intersects")
        edge[a] = True
        got[edge & (got == "")] = "edge"
        booked[year] = got
        names.update((str(k), str(c)) for k, c in zip(what, kind))
        print(year, len(geom), "parcels", fields, flush=True)
    print(names.most_common(25))
    with ThreadPoolExecutor(4) as pool:
        maps = list(pool.map(ground, xy))
    land = np.full(len(points), "", object)
    for i, features in enumerate(maps):
        mine = np.flatnonzero(owner == i)
        for f in features:
            s = shapely.buffer(shapely.from_geojson(json.dumps(f["geometry"])), -EDGE)
            land[mine[shapely.within(points[mine], s)]] = f["properties"]["typelandgebruik"]
    print(Counter(land).most_common())
    b = np.stack([booked[y] for y in BOOKED], 1).astype(str)
    lasting = np.char.startswith(b, "Grasland, blijvend")
    wild = np.char.startswith(b, "Grasland, natuurlijk") | np.char.startswith(b, "Heide") | np.char.startswith(b, "Natuurterreinen")
    none = (b == "").all(1)
    kind = np.zeros(len(points), int)
    kind[lasting.all(1)] = FARM
    kind[(wild | (b == "")).all(1) & (wild.any(1) | np.isin(land, ["heide", "grasland"]))] = ROUGH
    kind[none & np.array(["bos" in v or v in ("griend", "populieren") for v in land])] = WOOD
    np.savez(OUT / "cover.npz", id=np.array(ids), xy=xy, points=pts, owner=owner, kind=kind, land=land.astype(str), booked=b)
    count = np.stack([np.bincount(owner[kind == k], minlength=len(xy)) for k in (FARM, ROUGH, WOOD)], 1)
    print("wells with cells enough", {k: int(v) for k, v in zip(("farm", "rough", "wood"), ((count.argmax(1) == j) & (count.max(1) >= FEWEST) for j in range(3))) for v in [v.sum()]})


def windows():
    for dry, (a, b) in WEEKS.items():
        for year in (dry, *ORDINARY):
            yield dry, year, f"{year}-{a}T00:00:00Z/{year}-{b}T23:59:59Z"


def scenes():
    out = {}
    for dry, year, when in windows():
        body, url = {"collections": ["sentinel-2-l2a"], "bbox": [4.5, 51.1, 7.3, 53.6], "datetime": when, "limit": 200, "query": {"eo:cloud_cover": {"lt": 80}}}, SEARCH
        while url:
            r = ask(url, body)
            for f in r["features"]:
                p, a = f["properties"], f["assets"]
                key = p["grid:code"], p["datetime"][:16]
                row = {"id": f["id"], "tile": key[0], "time": key[1], "cloud": p["eo:cloud_cover"], "base": p.get("s2:processing_baseline"), "taken_off": p.get("earthsearch:boa_offset_applied"), "box": f["bbox"], "shape": f["geometry"], "epsg": p.get("proj:epsg") or int(p["proj:code"].split(":")[1]),
                       "red": a["red"]["href"], "nir": a["nir"]["href"], "scl": a["scl"]["href"], "scale": [a[k]["raster:bands"][0].get("offset", 0) for k in ("red", "nir")], "for": [dry]}
                if key in out:  # booked twice, or in both sets of weeks: the newer making is kept
                    if dry not in out[key]["for"]:
                        out[key]["for"].append(dry)
                    if (row["base"] or "") <= (out[key]["base"] or ""):
                        continue
                    row["for"] = out[key]["for"]
                out[key] = row
            nxt = next((x for x in r.get("links", []) if x["rel"] == "next"), None)
            url, body = (nxt["href"], nxt.get("body")) if nxt else (None, None)
        print(dry, year, len(out), flush=True)
    json.dump(list(out.values()), open(OUT / "scenes.json", "w"))
    print(Counter((r["time"][:4], r["base"], r["taken_off"], tuple(r["scale"])) for r in out.values()))


QUICK = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "2", "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES", "GDAL_HTTP_USERAGENT": "python", "GDAL_CACHEMAX": 256, "GDAL_HTTP_LOW_SPEED_TIME": "60", "GDAL_HTTP_LOW_SPEED_LIMIT": "500"}


def home_tile(rows, xy):
    """The satellite tile each well lies deepest in: (epsg, tile) and the well's place in it."""
    from pyproj import Transformer

    best = [(-1e9, None)] * len(xy)
    for epsg, tile in sorted({(r["epsg"], r["tile"]) for r in rows}):
        import rasterio

        href = next(r["scl"] for r in rows if r["tile"] == tile)
        with rasterio.Env(**QUICK), rasterio.open(href) as f:
            left, low, right, top = f.bounds
        x, y = Transformer.from_crs(28992, epsg, always_xy=True).transform(*xy.T)
        deep = np.min([x - left, right - x, y - low, top - y], 0)
        for i, v in enumerate(deep):
            if v > best[i][0]:
                best[i] = (float(v), tile)
    return np.array([b[1] for b in best])


def _clear(job):
    """Class of the 7 x 7 cells of 20 m about each well; 255 where the read fails."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    row, xy = job
    x, y = Transformer.from_crs(28992, row["epsg"], always_xy=True).transform(*xy.T)
    out = np.full((len(xy), 7, 7), 255, np.uint8)
    try:
        q = urllib.request.Request(row["scl"], headers={"User-Agent": "python"})
        with rasterio.MemoryFile(urllib.request.urlopen(q, timeout=90).read()) as m, m.open() as f:
            for i, (a, b) in enumerate(zip(x, y)):
                r, c = f.index(a, b)
                out[i] = f.read(1, window=Window(c - 3, r - 3, 7, 7), boundless=True, fill_value=0)
    except (rasterio.errors.RasterioError, OSError) as e:
        print(row["id"], e, flush=True)
    return out


def clear(path):
    rows = json.load(open(OUT / "scenes.json"))
    ids, xy = wells(path)
    tile = home_tile(rows, xy)
    rows = [r for r in rows if (tile == r["tile"]).any()]
    out = np.zeros((len(rows), len(xy), 7, 7), np.uint8)
    with ThreadPoolExecutor(12) as pool:
        for k, (r, got) in enumerate(zip(rows, pool.map(_clear, [(r, xy[tile == r["tile"]]) for r in rows]))):
            out[k, tile == r["tile"]] = got
    np.savez_compressed(OUT / "clear.npz", id=np.array(ids), tile=tile, scene=np.array([r["id"] for r in rows]), cls=out)
    good = np.isin(out[:, :, 1:6, 1:6], CLEAR).all((2, 3))
    print(Counter(tile.tolist()), "failed", int((out == 255).any((2, 3)).sum()))
    for dry, year, _ in windows():
        q = [dry in r["for"] and int(r["time"][:4]) == year for r in rows]
        print(dry, year, sum(q), "scenes; clear days a well, 5 to 95 %", np.percentile(good[q].sum(0), [5, 25, 50, 75, 95]))


DAYS = 4  # clear days wanted in each year's weeks


def pick(rows, good):
    """For each drought's weeks, year and tile, the scenes that give the most wells a clear day they still want: (scene, wells)."""
    want = {}
    for dry, year, _ in windows():
        q = [k for k, r in enumerate(rows) if dry in r["for"] and int(r["time"][:4]) == year]
        for tile in {rows[k]["tile"] for k in q}:
            left, need = [k for k in q if rows[k]["tile"] == tile], np.full(good.shape[1], DAYS)
            while left:
                k = max(left, key=lambda k: (good[k] & (need > 0)).sum())
                take = good[k] & (need > 0)
                if not take.any():
                    break
                want[k] = want.get(k, np.zeros(good.shape[1], bool)) | take
                need[take] -= 1
                left.remove(k)
    return sorted(want.items())


def _cells(job):
    """Red and near infrared, as shares of light sent back, at points; NaN outside the scene. A making of 04.00 or later holds 1,000 too much unless the store took it off."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    row, pts, owner = job
    kept = OUT / "cells" / f"{row['id']}.npy"
    if kept.exists() and (old := np.load(kept)).shape == (2, len(pts)):
        return old
    x, y = Transformer.from_crs(28992, row["epsg"], always_xy=True).transform(*pts.T)
    out = np.full((2, len(pts)), np.nan)
    more = 1000 if (row["base"] or "") >= "04.00" and not row["taken_off"] else 0
    for b, band in enumerate(("red", "nir")):
        for tries in range(4):
            try:
                with rasterio.Env(**QUICK), rasterio.open(row[band]) as f:
                    c, r = (np.floor(v).astype(int) for v in ~f.transform * (x, y))
                    for i in np.unique(owner):
                        q = owner == i
                        c0, r0 = c[q].min(), r[q].min()
                        got = f.read(1, window=Window(c0, r0, np.ptp(c[q]) + 1, np.ptp(r[q]) + 1), boundless=True, fill_value=0).astype(float)
                        out[b, q] = np.where(got == 0, np.nan, (got - more) / 1e4)[r[q] - r0, c[q] - c0]
                break
            except rasterio.errors.RasterioError as e:
                if tries == 3:
                    print(row["id"], band, e, flush=True)
                    return out
    np.save(kept, out)
    return out


def cells():
    c, k = np.load(OUT / "cover.npz"), np.load(OUT / "clear.npz")
    assert (c["id"] == k["id"]).all()
    rows = {r["id"]: r for r in json.load(open(OUT / "scenes.json"))}
    rows = [rows[s] for s in k["scene"]]
    n = len(c["id"])
    many = np.stack([np.bincount(c["owner"][c["kind"] == v], minlength=n) for v in (FARM, ROUGH, WOOD)], 1)
    main = np.where(many.max(1) >= FEWEST, many.argmax(1) + 1, 0)
    good = np.isin(k["cls"][:, :, 1:6, 1:6], CLEAR).all((2, 3)) & (main > 0)
    chosen = pick(rows, good)
    point = np.flatnonzero((c["kind"] == main[c["owner"]]) & (main[c["owner"]] > 0))
    owner = c["owner"][point]
    print(len(chosen), "scenes for", (main > 0).sum(), "wells,", sum(w.sum() for _, w in chosen), "reads", flush=True)
    red, nir = np.full((2, len(chosen), len(point)), np.nan, np.float32)
    jobs = [(rows[s], c["points"][point[w[owner]]], owner[w[owner]]) for s, w in chosen]
    (OUT / "cells").mkdir(exist_ok=True)
    t = time.time()
    with ThreadPoolExecutor(8) as pool:
        for j, got in enumerate(pool.map(_cells, jobs)):
            red[j, chosen[j][1][owner]], nir[j, chosen[j][1][owner]] = got
            if j % 20 == 19:
                print(j + 1, f"{time.time() - t:.0f} s", flush=True)
    np.savez_compressed(OUT / "cells.npz", scene=np.array([rows[s]["id"] for s, _ in chosen]), point=point, red=red, nir=nir)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
