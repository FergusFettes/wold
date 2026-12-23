"""Deal the MIDAS Open stations and the 100 km squares of HadUK-Grid into build, test and sealed, before any value is read.

Stations within 10 km of each other are one place and go together. Hill places (a station over 300 m) and the rest are dealt apart.

uv run python experiments/station_split.py     reads the station lists only; writes checks/data/midas_split.csv and haduk_split.csv"""

import csv
import hashlib
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.cluster.hierarchy import fcluster, linkage

ROOT = Path(__file__).parents[1]
RAW = Path.home() / "worldtree/personal/wold/data/raw/ceda/midas"
SETS = ("mean-wind", "daily-weather", "daily-temperature", "daily-rain")
PLACE_M, HILL_M, YEARS = 10_000, 300, 20
SHUT = ("CAIRNGORM", "CAIRN GORM", "COIRE CAS")  # the last British check of gusts


def rows(name: str) -> list[dict]:
    lines = (RAW / f"midas-open_uk-{name}-obs_dv-202607_station-metadata.csv").read_text("latin1").splitlines()
    head = next(i for i, x in enumerate(lines) if x.startswith("src_id"))
    return [r for r in csv.DictReader(lines[head:]) if r.get("station_latitude")]


def deal(names: list, share=(0.45, 0.90)) -> dict:
    """45 build, 45 test, 10 sealed, in the order of a hash of the name."""
    order = sorted(names, key=lambda x: hashlib.sha256(f"wold {x}".encode()).hexdigest())
    cut = [round(len(order) * s) for s in share]
    return {x: "build" if i < cut[0] else "test" if i < cut[1] else "sealed" for i, x in enumerate(order)}


def main() -> None:
    to = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
    seen: dict = {}
    for name in SETS:
        for r in rows(name):
            years, high = int(r["last_year"]) - int(r["first_year"]) + 1, float(r["station_elevation"] or 0)
            if "northern-ireland" in r["authority"].lower() or r["historic_county"] in ("antrim", "armagh", "down", "fermanagh", "londonderry", "tyrone"):
                continue
            if name == "daily-rain" and high <= HILL_M or high <= HILL_M and years < YEARS:
                continue
            s = seen.setdefault(r["src_id"], dict(r, sets=[], high=high))
            s["sets"].append(name)
    ids = sorted(seen)
    x, y = to.transform([float(seen[i]["station_longitude"]) for i in ids], [float(seen[i]["station_latitude"]) for i in ids])
    place = fcluster(linkage(np.c_[x, y], "complete"), PLACE_M, "distance")
    first = {p: ids[int(np.argmax(place == p))] for p in np.unique(place)}
    hill = {p: max(seen[i]["high"] for i, q in zip(ids, place, strict=True) if q == p) > HILL_M for p in first}
    part = {}
    for kind in (True, False):
        part |= deal([first[p] for p in first if hill[p] == kind])
    shut = {p for i, p in zip(ids, place, strict=True) if any(w in seen[i]["station_name"].upper() for w in SHUT)}
    with open(ROOT / "checks/data/midas_split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("src_id county file name x y height_m first last sets place part".split())
        for i, p, e, n in zip(ids, place, x, y, strict=True):
            s = seen[i]
            w.writerow([i, s["historic_county"], s["station_file_name"], s["station_name"], round(e), round(n), s["high"], s["first_year"], s["last_year"],
                        " ".join(s["sets"]), first[p], "sealed" if p in shut else part[first[p]]])
    squares = sorted({f"{int(e // 100_000)}_{int(n // 100_000)}" for e, n in zip(x, y, strict=True)})
    with open(ROOT / "checks/data/haduk_split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["square_100km", "part"])
        w.writerows(sorted(deal(squares).items()))


if __name__ == "__main__":
    main()
