"""Dutch inputs for experiments/dutch_table.py, kept in out/dutch. Levels are fetched only for wells chosen from the building list.

uv run python experiments/dutch_table_get.py tubes     # screens and record addresses of the building wells, no levels
uv run python experiments/dutch_table_get.py deal      # squares into fit and check halves, wells chosen; writes the two csv files beside this one
uv run python experiments/dutch_table_get.py heights   # 25 m means of the 0.5 m height map, by square
uv run python experiments/dutch_table_get.py water     # mapped water, by square
uv run python experiments/dutch_table_get.py weather   # daily weather stations
uv run python experiments/dutch_table_get.py levels    # needs the two csv files committed
"""

import csv
import gzip
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import shapely

HERE = Path(__file__).parent
OUT = HERE.parent / "out" / "dutch"
BUILD = Path.home() / "orchestrator/wold-lib/data/dutch-wells/build/shallow-wells-build.csv"
SPLIT = Path.home() / "worldtree/personal/swarm/projects/landscape/dutch-well-split.csv"
RD = "http://www.opengis.net/def/crs/EPSG/0/28992"
WELLS = "https://api.pdok.nl/tno/bro-grondwatermonitoring-in-samenhang-karakteristieken/ogc/v1/collections"
TOP10 = "https://api.pdok.nl/brt/top10nl/ogc/v1/collections"
LIST = os.environ.get("DUTCH_WELLS", "dutch_table_wells.csv")  # which wells; another list keeps its results in a folder of its own
KEPT = OUT if LIST == "dutch_table_wells.csv" else OUT / Path(LIST).stem
SIDE, PAD = 25_000, 2_000
SALT = "dutch-table-2026-12-30"


def get(url: str, data: bytes | None = None, tries: int = 6) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, {"User-Agent": "python", "Accept-Encoding": "gzip"}), timeout=120) as r:
                raw = r.read()
                return gzip.decompress(raw) if r.headers.get("Content-Encoding") == "gzip" else raw
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                return b""
            if k == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(url)


def items(base: str, layer: str, box) -> list[dict]:
    q = urllib.parse.urlencode({"f": "json", "limit": 1000, "bbox": ",".join(map(str, box)), "bbox-crs": RD, "crs": RD})
    url, out = f"{base}/{layer}/items?{q}", []
    while url:
        d = json.loads(get(url))
        out += d["features"]
        url = next((n["href"] for n in d["links"] if n["rel"] == "next"), None)
    return out


def building() -> dict[str, dict]:
    return {r["bro_id"]: r for r in csv.DictReader(open(BUILD))}


def corner(square: str) -> tuple[int, int]:
    return tuple(int(v) * SIDE for v in square.split("-"))


def squares() -> list[str]:
    """Building squares that hold wells of the list."""
    return sorted({r["square"] for r in building().values()})


def tubes():
    wells = building()

    def one(sq):
        x, y = corner(sq)
        box = (x, y, x + SIDE, y + SIDE)
        tube = {t["properties"]["gm_gmw_monitoringtube_pk"]: t["properties"] for t in items(WELLS, "gm_gmw_monitoringtube", box) if t["properties"]["gmw_bro_id"] in wells}
        got = []
        for f in items(WELLS, "gm_gld", box):
            p = f["properties"]
            if (t := tube.get(p["gm_gmw_monitoringtube_fk"])) and t["screen_top_position"] is not None and t["screen_bottom_position"] is not None:
                got.append({"well": t["gmw_bro_id"], "tube": t["tube_number"], "top": t["screen_top_position"], "bottom": t["screen_bottom_position"], "record": p["bro_id"],
                            "first": p["research_first_date"], "last": p["research_last_date"], "urls": [p[f"series_{k}_csv_url"] for k in ("fully_assessed", "preliminary", "unknown")]})
        return got

    with ThreadPoolExecutor(4) as ex:
        out = [r for part in ex.map(one, squares()) for r in part]
    (OUT / "tubes.json").write_text(json.dumps(out))
    print(len(out), "records of", len({r["well"] for r in out}), "wells of", len(wells))


SANDS = ("Podzolgronden", "Kalkloze zandgronden", "Dikke eerdgronden", "Kalkhoudende zandgronden")


def texture(clay: float, silt: float) -> str:
    """USDA texture, with the classes wold does not hold put to the nearest it does."""
    sand = 100 - clay - silt
    if silt + 1.5 * clay < 15:
        return "sand"
    if silt + 2 * clay < 30:
        return "loamy_sand"
    if clay >= 40:
        return "silty_clay" if silt >= 40 else "clay"
    if clay >= 27:
        return "clay_loam"
    if silt >= 50:
        return "silt_loam"
    return "sandy_loam" if sand > 52 or (clay < 7 and silt < 50) else "loam"


class Soil:
    """The national soil map, 1:50,000: ground and texture at points. The map of water table classes is not in this file and is not to be opened."""

    def __init__(self):
        db = sqlite3.connect(f"file:{OUT / 'raw' / 'BRO_DownloadBodemkaart.gpkg'}?mode=ro", uri=True)
        kind = dict(db.execute("select code, mainsoilclassification from soil_units"))
        self.unit, self.under = {}, defaultdict(set)
        for a, c in db.execute("select maparea_id, soilunit_code from soilarea_soilunit order by soilunit_sequencenumber desc"):
            self.unit[a] = kind.get(c, "?")
        for a, c in db.execute("select maparea_id, soilcharacteristics_code from soilarea_soilunit_soilcharacteristicsbottomlayer"):
            self.under[a].add(c)
        layers = defaultdict(list)
        for n, top, bottom, clay, loam in db.execute("select normalsoilprofile_id, lowervalue, uppervalue, lutitecontent, loamcontent from soilhorizon"):
            layers[n].append((min(top, bottom), max(top, bottom), clay, loam))
        self.texture = {}
        for a, n in db.execute("select maparea_id, normalsoilprofile_id from soilarea_normalsoilprofile"):
            self.texture[a] = self._texture(layers[n])
        rows = db.execute("select maparea_id, geom from soilarea").fetchall()
        skip = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
        self.ids = [r[0] for r in rows]
        self.tree = shapely.STRtree(shapely.from_wkb([g[8 + skip[(g[3] >> 1) & 7]:] for _, g in rows]))

    @staticmethod
    def _texture(layers) -> str | None:
        """Mean clay and silt over the top metre, clay below 2 and loam below 50 micrometres."""
        w = [(max(min(b, 1.0) - a, 0), c, m) for a, b, c, m in layers if c is not None]
        if not sum(t for t, *_ in w):
            return None
        total = sum(t for t, *_ in w)
        clay = sum(t * c for t, c, _ in w) / total
        fine = sum(t * max(m or 0, c) for t, c, m in w) / total
        return texture(clay, fine - clay)

    def ground(self, a) -> str:
        if "x" in self.under[a] or self.unit.get(a) == "Keileemgronden":
            return "boulder clay"
        if "t" in self.under[a]:
            return "other old clay"
        k = self.unit.get(a, "?")
        if k in ("Leemgronden", "Brikgronden"):
            return "loam and loess"
        if k in SANDS:
            return "sand"
        if k in ("Veengronden", "Moerige gronden"):
            return "peaty"
        return "river or sea clay" if "klei" in k.lower() else "other"

    def at(self, x, y) -> list[tuple[str, str | None, str]]:
        out = [("not mapped", None, "")] * len(x)
        for i, j in zip(*self.tree.query(shapely.points(x, y), predicate="intersects"), strict=True):
            a = self.ids[j]
            out[i] = (self.ground(a), self.texture.get(a), self.unit.get(a, "?"))
        return out


YEARS = (1991, 2024)
WANTED = {"sand": 90, "boulder clay": 50, "peaty": 30, "other old clay": 30, "other": 10}  # wells a half
OTHERS = ("loam and loess", "river or sea clay", "other")


def _hash(*a) -> str:
    return hashlib.sha256("|".join(map(str, (SALT, *a))).encode()).hexdigest()


def _winters(spans) -> int:
    """Winters, October to March, that lie whole in one of the record's spans and in the years looked at."""
    out = set()
    for a, b in spans:
        out |= {y for y in range(YEARS[0], YEARS[1]) if a <= f"{y}-10-01" and b >= f"{y + 1}-03-31"}
    return len(out)


def deal():
    """Halves by whole squares, those with 20 or more wells on boulder clay first and the rest by zone, turn by turn in a hashed order. Then the wells, by map and dates."""
    wells = building()
    where = dict(zip(wells, Soil().at([float(r["x_rd"]) for r in wells.values()], [float(r["y_rd"]) for r in wells.values()]), strict=True))
    clay = Counter(wells[w]["square"] for w, g in where.items() if g[0] == "boulder clay")
    zone = {r["square"]: r["zone"] for r in csv.DictReader(open(SPLIT)) if r["part"] == "build"}
    group = {q: "0" if clay[q] >= 20 else z for q, z in zone.items()}
    order = sorted(zone, key=lambda q: (group[q], _hash(q)))
    first = int(_hash("first"), 16) % 2
    half = {q: ("fit", "check")[(i + first) % 2] for i, q in enumerate(order)}
    records = defaultdict(lambda: defaultdict(list))
    for r in json.loads((OUT / "tubes.json").read_text()):
        ground = float(wells[r["well"]]["ground_m_nap"])
        if ground - r["top"] >= 0 and ground - r["bottom"] <= 5 and r["first"] and r["last"]:
            records[r["well"]][r["tube"], round(ground - r["top"], 2), round(ground - r["bottom"], 2)].append((r["first"][:10], r["last"][:10]))
    pool = defaultdict(lambda: defaultdict(list))
    for w in sorted(wells, key=_hash):
        r, (kind, text, unit) = wells[w], where[w]
        x, y = float(r["x_rd"]), float(r["y_rd"])
        near = {f"{int((x + dx) // SIDE):02d}-{int((y + dy) // SIDE):02d}" for dx in (-1000, 0, 1000) for dy in (-1000, 0, 1000)}
        if kind == "not mapped" or any(half.get(q, half[r["square"]]) != half[r["square"]] for q in near):
            continue
        tubes = [k for k, spans in records[w].items() if _winters(spans) >= 5]
        if tubes:
            tube = min(tubes, key=lambda k: (k[2], k[0]))  # the shallowest whole screen
            pool[half[r["square"]], "other" if kind in OTHERS else kind][r["square"]].append((w, tube, kind, text, unit))
    chosen, cells = [], Counter()
    for (h, kind), by in sorted(pool.items()):
        n, queue = 0, sorted(by, key=_hash)
        while n < WANTED[kind] and queue:
            for q in list(queue):
                while by[q] and cells[c := (h, *(int(float(wells[by[q][0][0]][k]) // 1000) for k in ("x_rd", "y_rd")))] >= 2:
                    by[q].pop(0)
                if not by[q]:
                    queue.remove(q)
                elif n < WANTED[kind]:
                    chosen.append((h, *by[q].pop(0)))
                    cells[c] += 1
                    n += 1
    with open(HERE / "dutch_table_squares.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["square", "zone", "half"])
        out.writerows((q, zone[q], half[q]) for q in sorted(zone))
    with open(HERE / "dutch_table_wells.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["bro_id", "tube", "square", "half", "x_rd", "y_rd", "ground_m_nap", "screen_top_m", "screen_bottom_m", "ground", "texture", "soil"])
        for h, w, tube, kind, text, unit in sorted(chosen, key=lambda c: c[1]):
            r = wells[w]
            out.writerow([w, tube[0], r["square"], h, r["x_rd"], r["y_rd"], r["ground_m_nap"], tube[1], tube[2], kind, text, unit])
    print(Counter(half.values()), len(chosen), Counter((c[0], c[3]) for c in chosen))
    print({k: {q: len(v) for q, v in by.items()} for k, by in pool.items()})
    for h in ("fit", "check"):
        print(h, sorted(Counter((c[3], wells[c[1]]["square"]) for c in chosen if c[0] == h).items()))


def chosen() -> list[dict]:
    """The wells of the list, every one of them on the building list."""
    allowed, rows = building(), list(csv.DictReader(open(HERE / LIST)))
    if bad := [r["bro_id"] for r in rows if r["bro_id"] not in allowed]:
        raise ValueError(f"not building wells: {bad[:5]}")
    return rows


def used() -> list[str]:
    return sorted({r["square"] for r in chosen()})


def heights():
    """25 m squares of AHN's 0.5 m ground heights, of each square and PAD m about it. Gaps are buildings and water."""
    def one(job):
        q, j = job
        path = OUT / "heights" / f"{q}_{j}.tif"
        if path.exists():
            return
        x, y = corner(q)
        a, b = x - PAD, y - PAD + j * 7250
        if b + 7250 <= 306_250:  # south of the map
            return
        url = ("https://service.pdok.nl/rws/ahn/wcs/v1_0?service=WCS&version=2.0.1&request=GetCoverage&coverageId=dtm_05m&format=image/tiff"
               f"&subset=x({a},{a + 29000})&subset=y({b},{b + 7250})&scalesize=x(1160),y(290)")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(get(url))
        tmp.rename(path)

    (OUT / "heights").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, [(q, j) for q in used() for j in range(4)]))


def water():
    """TOP10NL lines and areas of water, of each square and PAD m about it, in tiles: geometry, width class, kind and whether main drainage."""
    def one(job):
        q, i, j = job
        path = OUT / "water" / f"{q}_{i}{j}.json"
        if path.exists():
            return
        x, y = corner(q)
        box = (x - PAD + i * 7250, y - PAD + j * 7250, x - PAD + (i + 1) * 7250, y - PAD + (j + 1) * 7250)
        keep = ("breedteklasse", "typewater", "hoofdafwatering", "fysiekvoorkomen", "getijdeinvloed", "lokaal_id")
        rows = [[layer[10:], [f["properties"].get(k) for k in keep], f["geometry"]] for layer in ("waterdeel_lijn", "waterdeel_vlak") for f in items(TOP10, layer, box)]
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(rows))
        tmp.rename(path)

    (OUT / "water").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, [(q, i, j) for q in used() for i in range(4) for j in range(4)]))


def weather():
    """KNMI daily warmth, rain and Makkink evaporation at every main station; and coldest and warmest hour, sun (hours, and J/cm2), damp and wind. The denser rain stations come without places, so are not used."""
    base = "https://www.daggegevens.knmi.nl/klimatologie/"

    def one(job):
        name, path, ask, a, b = job
        to = OUT / f"knmi_{name}_{a}.csv"
        if not to.exists():
            raw = get(base + path, f"start={a}&end={b}&{ask}".encode())
            if raw.lstrip()[:1] == b"<":
                raise ValueError(f"{to.name}: the service refused")
            to.write_bytes(raw)

    years = range(1988, YEARS[1] + 1)
    jobs = [(name, "daggegevens", f"vars={want}&stns=ALL&fmt=csv", f"{y}0101", f"{y}1231") for name, want in (("main", "TG:RH:EV24"), ("sun", "TG:TN:TX:SQ:Q:UG:FG")) for y in years]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(one, jobs))



def levels():
    """The records of the chosen tubes, three files at once. Refuses unless the list of wells is as committed, and any well that is not on it."""
    if any(subprocess.run(["git", *ask, str(HERE / LIST)], check=False, capture_output=True).returncode for ask in (("ls-files", "--error-unmatch"), ("diff", "--quiet", "HEAD", "--"))):
        raise ValueError(f"commit {LIST} first")
    want = {(r["bro_id"], int(r["tube"])) for r in chosen()}
    jobs = [(r["well"], r["tube"], r["record"], k, u) for r in json.loads((OUT / "tubes.json").read_text()) if (r["well"], r["tube"]) in want
            for k, u in zip(("full", "preliminary", "unknown"), r["urls"], strict=True) if u]
    allowed = building()

    def one(job):
        well, tube, record, kind, url = job
        if well not in allowed:
            raise ValueError(f"{well} is not a building well")
        to = OUT / "levels" / f"{well}_{tube}_{record}_{kind}.csv"
        if not to.exists():
            raw = get(url)
            tmp = to.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.rename(to)
        return to.stat().st_size

    (OUT / "levels").mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        size = list(ex.map(one, jobs))
    print(len(jobs), "files,", sum(n > 0 for n in size), "not empty, of", len({j[:2] for j in jobs}), "tubes")


if __name__ == "__main__":
    what = sys.argv[1]
    KEPT.mkdir(parents=True, exist_ok=True)
    globals()[what]()
