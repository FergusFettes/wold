"""The river map's yearly balance and the engine's, on the old evaporation and the new, against the build gauges (two_balances.yaml).

uv run python experiments/two_balances.py STORE BASINS.npz     under a minute; WOLD_RAW_PATH set"""

import csv
import json
import sys

import numpy as np
from autumn_rise import nearest, runoff, seen
from daily_flows import places
from wold.history.guard import BRITAIN
from sun_wind_evaporation import forms
from wet_ground import ROOT

from wold import habitat
from wold.sources import Raw
from wold.sources.climate import DAYS
from wold.store import fetch


def main(store: str, path: str) -> None:
    d, f, raw = np.load(path), fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    at = places(d, f)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    air = {t.split(",")[0]: v.reshape(-1, 12)[at].astype(float) for t, v in forms(raw, f).items() if t != "Hargreaves"}
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & np.all([np.isfinite(v).all(1) for v in air.values()], 0)
    mean = lambda v: share @ np.where(ok.reshape(-1, *[1] * (v.ndim - 1)), np.nan_to_num(v.astype(float)), 0) / (share @ ok).reshape(-1, *[1] * (v.ndim - 1))  # noqa: E731
    tas, pr = mean(d["tas"]), mean(d["pr"])
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    record, rain = nearest(raw, x, y), pr.sum(1)
    note = json.loads((ROOT / "data/raw/nrfa/notes_build.json").read_text())
    country = np.array([float(note[i].get("lcm2015-built-up-areas") or 0) for i in ids]) < 0.1
    gauged = (seen(ids) * DAYS).sum(1) * 86400 / (np.array([float(place[i]["area_km2"]) for i in ids]) * 1e6) * 1000
    out = {}
    for t, v in air.items():
        out[f"map's formula, {t}"] = mean(habitat.runoff(np.nan_to_num(d["pr"].astype(float)), np.nan_to_num(v)))
        out[f"engine, average year, {t}"] = runoff(tas, pr, mean(v), None, "off").sum(1)
        out[f"engine, recorded years, {t}"] = runoff(tas, pr, mean(v), record, "off").sum(1)
    for name, on in {"all": rain > 0, "under 800 mm, country": (rain < 800) & country, "800 to 1500": (rain >= 800) & (rain < 1500), "over 1500": rain >= 1500}.items():
        print(f"{name}, {on.sum()}: gauges {np.median(gauged[on]):.0f} mm a year")
        for t, q in out.items():
            print(f"  {t:42s} flow too great by {np.median((q - gauged)[on]):+5.0f} mm; size of the miss {np.median(np.abs(q - gauged)[on]):4.0f}; within a tenth {np.mean(np.abs(np.log(q / gauged))[on] < 0.1):.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
