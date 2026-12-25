"""The yearly flow of chalk rivers with the soil's water alone and with the rock's (deep_store.yaml), at build gauges.

uv run python experiments/deep_rivers.py STORE BASINS.npz     under a minute; WOLD_RAW_PATH set"""

import csv
import json
import sys

import numpy as np
from autumn_rise import nearest, seen
from daily_flows import places
from sun_wind_evaporation import forms
from wet_ground import ROOT

from wold.engine import Engine, Places
from wold.engine.params import DEEP
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.climate import DAYS
from wold.sources.ground import BEDROCK, SUPERFICIAL
from wold.store import fetch


def leaves(tas, pr, pet, record, deep, settle=3):
    """mm a year from each basin's ground, by recorded years; under grass, as river_season.py has it, on wold's own soil of 1.3 m."""
    n = len(tas)
    one = np.ones((n, 1))
    free, holds = DEEP["chalk"] if deep else (0.0, 0.0)
    e = Engine(Places(["b"] * n, ["lower_slope"], one, 1.3 * one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam"), deep=holds * one, deep_free=free * one), ["simple"], ["off"], ["off"], cover="grass")
    for y in range(-settle, len(record.years)):
        if y == 0:
            before = e.books[0, :, 3].copy()
        k = max(y, 0)
        for m in range(12):
            e.month((tas[:, m] + record.tas[k, :, m])[None], (pr[:, m] * record.pr[k, :, m])[None], (pet[:, m] * record.pet[k, :, m])[None])
    return (e.books[0, :, 3] - before) / len(record.years)


def main(store, path):
    d, f, raw = np.load(path), fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    at = places(d, f)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    pet = next(v for t, v in forms(raw, f).items() if t != "Hargreaves").reshape(-1, 12)[at].astype(float)
    bare = ((np.nan_to_num(f["bedrock_class"], nan=-1) == BEDROCK.index("chalk")) & (np.nan_to_num(f["superficial_class"], nan=-1) == SUPERFICIAL.index("none_mapped"))).reshape(-1)[at].astype(float)
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & np.isfinite(pet).all(1)
    mean = lambda v: share @ np.where(ok.reshape(-1, *[1] * (v.ndim - 1)), np.nan_to_num(v.astype(float)), 0) / (share @ ok).reshape(-1, *[1] * (v.ndim - 1))  # noqa: E731
    tas, pr, pet, chalk = mean(d["tas"]), mean(d["pr"]), mean(pet), mean(bare)
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    note = json.loads((ROOT / "data/raw/nrfa/notes_build.json").read_text())
    country = np.array([float(note[i].get("lcm2015-built-up-areas") or 0) for i in ids]) < 0.1
    gauged = (seen(ids) * DAYS).sum(1) * 86400 / (np.array([float(place[i]["area_km2"]) for i in ids]) * 1e6) * 1000
    record = nearest(raw, x, y)
    soil, rock = (leaves(tas, pr, pet, record, deep) for deep in (False, True))
    rock = (1 - chalk) * soil + chalk * rock
    for name, on in {"half bare chalk or more": chalk >= 0.5, "the same, country": (chalk >= 0.5) & country, "a fifth or more": chalk >= 0.2, "no chalk, under 1000 mm of rain": (chalk < 0.01) & (pr.sum(1) < 1000)}.items():
        print(f"{name}: {on.sum()} gauges")
        for t, q in {"soil alone": soil, "soil and rock": rock}.items():
            miss = (q - gauged)[on]
            if on.sum():
                print(f"  {t:14s} middle flow too great by {np.median(miss):+4.0f} mm; middle size of the miss {np.median(np.abs(miss)):4.0f}; within a tenth {np.mean(np.abs(np.log(q / gauged))[on] < 0.1):.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
