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
from wold.engine.core import STEPS
from wold.engine.params import DEEP, DEEP_CLAY, DEEP_ENDS, DEEP_SAND
from wold.history.guard import BRITAIN
from wold.sources import Raw
from wold.sources.climate import DAYS
from wold.sources.ground import BEDROCK, DRIFT_UNITS, ROCK_UNITS, SUPERFICIAL
from wold.store import fetch


def leaves(tas, pr, pet, record, deep, settle=3, crowns=0.0, soil=1.3):
    """mm a year from each basin's ground, by recorded years; under grass, or under `crowns` from 0 to 1, as river_season.py has it, on `soil` m of ground, wold's own being 1.3."""
    n = len(tas)
    one = np.ones((n, 1))
    free, holds = deep or (0.0, 0.0)
    e = Engine(Places(["b"] * n, ["lower_slope"], one, np.reshape(soil, (-1, 1)) * one, 1000 * one, 0 * one, np.full((n, 1), "silt_loam"), deep=holds * one, deep_free=free * one), ["simple"], ["off"], ["on" if crowns else "off"], **({} if crowns else {"cover": "grass"}), steps=STEPS | {"simple": 4})
    if crowns:
        e.accept(np.full(e.seen.shape, crowns))
    for y in range(-settle, len(record.years)):
        if y == 0:
            before = e.books[0, :, 3].copy()
        k = max(y, 0)
        for m in range(12):
            e.month((tas[:, m] + record.tas[k, :, m])[None], (pr[:, m] * record.pr[k, :, m])[None], (pet[:, m] * record.pet[k, :, m])[None])
    return (e.books[0, :, 3] - before) / len(record.years)


def basins(store, path):
    """The basins of the build gauges: their own climate, what the air asks by each form, the share of each ground, the gauged flow in mm."""
    d, f, raw = np.load(path), fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    at = places(d, f)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    asked = {t: v.reshape(-1, 12)[at].astype(float) for t, v in forms(raw, f).items()}
    none, rock, drift = (np.nan_to_num(f[k], nan=-1) for k in ("superficial_class", "rock_unit", "drift_unit"))
    none = (none == SUPERFICIAL.index("none_mapped")) & (drift == 0)
    kinds = {k: (none & np.isin(rock, [ROCK_UNITS.index(u) for u in r])) | np.isin(drift, [DRIFT_UNITS.index(u) for u in s]) for k, (r, s) in {"clay": DEEP_CLAY, "sand": DEEP_SAND}.items()}
    kinds["chalk"] = none & (np.nan_to_num(f["bedrock_class"], nan=-1) == BEDROCK.index("chalk"))
    kinds = {k: v.reshape(-1)[at].astype(float) for k, v in kinds.items()}
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & np.all([np.isfinite(v).all(1) for v in asked.values()], 0)
    mean = lambda v: share @ np.where(ok.reshape(-1, *[1] * (v.ndim - 1)), np.nan_to_num(v.astype(float)), 0) / (share @ ok).reshape(-1, *[1] * (v.ndim - 1))  # noqa: E731
    tas, pr, asked, of = mean(d["tas"]), mean(d["pr"]), {t: mean(v) for t, v in asked.items()}, {k: mean(v) for k, v in kinds.items()}
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    note = json.loads((ROOT / "data/raw/nrfa/notes_build.json").read_text())
    told = np.array([float(note[i].get("saar-1961-1990") or np.nan) for i in ids])
    country = np.array([float(note[i].get("lcm2015-built-up-areas") or 0) for i in ids]) < 0.1
    gauged = (seen(ids) * DAYS).sum(1) * 86400 / (np.array([float(place[i]["area_km2"]) for i in ids]) * 1e6) * 1000
    return {"tas": tas, "pr": pr, "asked": asked, "of": of, "told": told, "country": country, "gauged": gauged, "record": nearest(raw, x, y)}


def main(store, path):
    tas, pr, asked, of, _, country, gauged, record = basins(store, path).values()
    pet = next(v for t, v in asked.items() if t != "Hargreaves")
    run = lambda deep: leaves(tas, pr, pet, record, deep)  # noqa: E731
    soil, chalk = run(None), run(DEEP["chalk"])
    flows = {"soil alone": soil, "chalk's rock": soil + of["chalk"] * (chalk - soil)}
    for end, v in DEEP_ENDS.items():
        flows[f"and clay, sand {end}"] = flows["chalk's rock"] + sum(of[k] * (run(v[k][2:]) - soil) for k in v)  # basins are mostly grass and crops
    for name, on in {**{f"half {k} or more": of[k] >= 0.5 for k in of}, "half clay, country": (of["clay"] >= 0.5) & country, "a fifth sand or more": of["sand"] >= 0.2, "under a tenth of all three": sum(of.values()) < 0.1, "all": pr.sum(1) > 0}.items():
        if not on.any():
            continue
        print(f"{name}: {on.sum()} gauges")
        for t, q in flows.items():
            miss = (q - gauged)[on]
            print(f"  {t:20s} middle flow too great by {np.median(miss):+4.0f} mm; middle size of the miss {np.median(np.abs(miss)):4.0f}; within a tenth {np.mean(np.abs(np.log(q / gauged))[on] < 0.1):.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
