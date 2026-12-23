"""Britain's 50-year gust on open ground from ERA5 set right by German stations, and the new rule beside measured gusts (base_wind.yaml).

uv run python experiments/base_wind.py FOLDER      FOLDER as for hill_pairs.py, with era5/ and points.json"""

import csv
import json
import sys
from pathlib import Path

import hill_pairs as H
import numpy as np
from gusts import STATIONS
from hill_terrain import SPEC, STEP, lift
from storm_masts import SITES

from wold.engine import storm
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.terrain import os_terrain50

LOW = ("fen", "dry_riverbank", "coast", "clay")


def british_lift(raw, x, y):
    x, y = (int(v // STEP) * STEP for v in (x, y))  # the middle cell holds the place
    half = 25_000
    z = np.nan_to_num(os_terrain50(raw, Grid("EPSG:27700", STEP, x - half, y - half, x + half + STEP, y + half + STEP)))
    m = z.shape[0] // 2
    return float(lift(z, STEP, SPEC["winds_from"])[m, m]), float(z[m, m])


def main(folder: Path):
    raw = Raw.default(download=False)
    H.MASTS.update({s["id"]: s["mast"] for s in json.loads((folder / "usable.json").read_text())})
    era = {p.stem: {int(y): max(v) for y, v in json.loads(p.read_text())["winters"].items()} for p in (folder / "era5").glob("*.json")}
    right = []
    print("station over ERA5: median winter, 50-year")
    names = {r["id"]: r["name"] for r in csv.DictReader(open(folder / "stations.csv"))}
    for k in sorted(k for k in era if k.startswith("DE")):
        g = H.gusts(folder, k[2:])
        both = sorted(g.keys() & era[k].keys())
        r = float(np.median([np.log(g[w] / era[k][w]) for w in both]))
        right.append(r)
        print(f"  {names[k[2:]]:20s} {len(both)} winters  {np.exp(r):.2f}  {H.fifty([g[w] for w in both])[0] / H.fifty([era[k][w] for w in both])[0]:.2f}")
    k = float(np.exp(np.median(right)))
    print(f"  one number: {k:.3f}\n\nplace           ERA5 x number, 50-year    published    map x 1.52    share the map must rise    present rule")
    rows = {r["name"]: (float(r["x"]), float(r["y"]), None) for r in csv.DictReader(open(H.HERE / "places.csv")) if r["name"] in LOW}
    rows |= {n: p for n, (p, _) in STATIONS.items()}
    need = []
    for n, (x, y, _) in rows.items():
        s, z = british_lift(raw, x, y)
        here = k * H.fifty(list(era[n].values()))[0]
        base = 1.52 * float(storm.region(x, y))
        seen = np.mean([g / float(storm.gust(1.0, 1 - 1 / t)) for g, t in STATIONS[n][1]]) if n in STATIONS else np.nan
        need.append(here / base / float(H.shape(np.array(s), top=1.2)))
        print(f"{n:14s} {here:14.1f} {seen:18.1f} {here / seen - 1:+5.0%} {base:10.1f} {need[-1]:18.2f} {float(storm.fifty_year_gust_by_altitude(x, y, z)):24.1f}   ({z:.0f} m, lift {s:+.2f})")
    c = float(np.median(need))
    print(f"map must rise by {c:.3f}\n\nplace           height   lift   measured    present rule    map x {c:.2f} x shape")
    for n, (x, y, z, seen) in [(n, v[:4]) for n, v in SITES.items()] + [(n, (*p, float(np.mean([g / float(storm.gust(1.0, 1 - 1 / t)) for g, t in q])))) for n, (p, q) in STATIONS.items()]:
        s, ground = british_lift(raw, x, y)
        new = 1.52 * float(storm.region(x, y)) * c * float(H.shape(np.array(s), top=1.2))
        old = float(storm.fifty_year_gust_by_altitude(x, y, z))
        print(f"{n:14s} {z:4.0f} ({ground:.0f}) {s:+.2f} {seen:9.1f} {old:10.1f} {old / seen - 1:+5.0%} {new:12.1f} {new / seen - 1:+5.0%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
