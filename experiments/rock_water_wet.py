"""What the water table by rock does to how wet the ground is, at the build wells' squares, under grass.

uv run python experiments/rock_water_wet.py"""

import csv
import sys
from pathlib import Path

import numpy as np

from wold.engine import Engine, Places, Record, Weather

DATA = Path(__file__).parents[1] / "checks" / "data"
at = {r["id"]: r["part"] for r in csv.DictReader(open(DATA / "wells.csv"))}
d = dict(np.load(DATA / "wells.npz"))
on = np.array([at[i] == "build" for i in d["id"]])
d = {k: v if k in ("habitats", "years") or k.startswith("year_") else v[on] for k, v in d.items()}
w, wet, dry = d["weather"], {}, {}
for rock_table in (False, True):
    p = Places([str(i) for i in d["id"]], [str(h) for h in d["habitats"]], *(d[k] for k in ("area", "soil_depth", "height", "wetness", "texture")), bog=d["bog"], fen=d["fen"],
               rock=[str(r) for r in d["rock"]])
    r = Record(d["years"], *(d[f"year_{k}"][:, w].astype(float) for k in ("tas", "pr", "pet")))
    e = Engine(p, ["detailed"], ["simple"], ["off"], cover="grass", rock_table=rock_table)
    weather = Weather(*(d[k].astype(float) for k in ("tas", "pr", "pet")), r, np.arange(len(r.years))[None], np.zeros(1, int), ["simple"])
    years = [e.year(weather.year(y)) for y in range(len(r.years))][1:]
    wet[rock_table], dry[rock_table] = (np.mean([y[k][0] for y in years], 0) for k in ("wetness", "index"))
kinds = {"chalk": ["chalk"], "limestone": ["limestone"], "sandstone": ["sandstone"], "young sands": ["unconsolidated_tertiary"], "clay rocks": ["mudstone_shale", "siltstone_heterolithic"]}
print("wetness, soil's table to rock's (and drought index), mean over squares that have the habitat", file=sys.stdout)
for name, rocks in kinds.items():
    print(name)
    for h, habitat in enumerate(d["habitats"]):
        q = np.isin(d["rock"], rocks) & (d["area"][:, h] > 0)
        if q.sum() > 5:
            print(f"  {habitat:22s} {q.sum():4d}  land {d['area'][q, h].mean():.2f}  {d['height'][q, h].mean():6.1f} m  {wet[False][q, h].mean():.2f} to {wet[True][q, h].mean():.2f}"
                  f"   {dry[False][q, h].mean():.2f} to {dry[True][q, h].mean():.2f}")
