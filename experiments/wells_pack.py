"""Pack what check 2.4 needs: the wells' monthly levels, and the ground and weather of their cells (wells.yaml).

uv run python experiments/wells_pack.py FOLDER STORE      FOLDER as for wells_fetch.py; STORE a cut of Britain"""

import csv
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.engine import Record
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

DATA = Path(__file__).parents[1] / "checks" / "data"
YEARS = range(1991, 2021)
WEATHER_M = 50_000  # one weather record a square of this side


def main(folder: Path, store: str):
    wells = list(csv.DictReader(open(DATA / "wells.csv")))
    rows, level = [], []
    for w in wells:
        p = folder / "levels" / f"{w['id']}.csv"
        if w["part"] == "sealed" or not p.exists():
            continue
        a = np.full((len(YEARS), 12), np.nan)
        for ln in p.read_text().splitlines():
            when, v = ln.split(",")
            a[int(when[:4]) - YEARS[0], int(when[5:]) - 1] = float(v)
        if ((~np.isnan(a)).sum(1) >= 8).sum() >= 5:
            rows.append(w)
            level.append(a)
    print(len(rows), "wells with enough months:", {p: sum(r["part"] == p for r in rows) for p in ("build", "test")})
    keep, places, fields, mean = [], [], [], []
    for k, w in enumerate(rows):
        x, y = float(w["x"]), float(w["y"])
        try:
            p, f = read([store], [(w["id"], x, y)])
        except ValueError as e:
            print("left out:", w["name"], e)
            continue
        keep.append(k)
        places.append(p)
        fields.append(f)
        mean.append(float(f["elevation"][0]))
    raw, to = Raw.default(), Transformer.from_crs(27700, 4326, always_xy=True)
    square = [(int(float(rows[k]["x"]) // WEATHER_M), int(float(rows[k]["y"]) // WEATHER_M)) for k in keep]
    names = sorted(set(square))
    found = []
    for a, b in names:
        try:
            found.append(terraclimate(raw, *to.transform((a + 0.5) * WEATHER_M, (b + 0.5) * WEATHER_M)))
        except StopIteration:  # the middle of the square is out at sea: use a well in it
            w = rows[keep[square.index((a, b))]]
            found.append(terraclimate(raw, *to.transform(float(w["x"]), float(w["y"]))))
    r = Record.of(found)
    on = np.isin(r.years, [YEARS[0] - 1, *YEARS])  # a year before, to settle
    np.savez_compressed(
        DATA / "wells.npz", id=[rows[k]["id"] for k in keep], level=np.array([level[k] for k in keep], "float32"), habitats=places[0].habitats,
        cell_height=np.array(mean, "float32"), rock=[f["rock"][0] for f in fields], cover=[f["cover"][0] for f in fields],
        **{k: np.concatenate([getattr(p, k) for p in places]) for k in ("area", "soil_depth", "height", "wetness", "texture", "bog", "fen")},
        **{k: np.concatenate([f[k] for f in fields]).astype("float32") for k in ("tas", "pr", "pet")},
        weather=[names.index(q) for q in square], years=r.years[on], **{f"year_{k}": getattr(r, k)[on].astype("float32") for k in ("tas", "pr", "pet")})
    print(len(keep), "packed;", len(names), "weather records")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
