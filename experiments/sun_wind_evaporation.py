"""The engine's yearly loss at the build gauges, by the form of potential evaporation (sun_wind_evaporation.yaml).

uv run python experiments/sun_wind_evaporation.py STORE BASINS.npz     about a minute; WOLD_RAW_PATH set"""

import csv
import json
import sys

import numpy as np
from autumn_rise import nearest, runoff, seen, winter
from daily_flows import places
from past_ground import BRITAIN
from pyproj import Transformer
from river_months import flow
from wet_ground import ROOT

from wold import rivers
from wold.grid import Grid
from wold.sources import Raw, rasters
from wold.sources.climate import DAYS, _uk, hargreaves, penman_monteith
from wold.store import fetch


def forms(raw: Raw, f) -> dict[str, np.ndarray]:
    """Potential evaporation of Great Britain, (1230, 660, 12), mm a month, on the averages of 1981 to 2010."""
    grid, v = Grid("EPSG:27700", 1000.0, *BRITAIN), {}
    for k in ("tas", "tasmax", "tasmin", "sun", "pv", "sfcWind"):
        a, t, _ = _uk(str(raw.get("hadukgrid", f"hadukgrid/{k}_hadukgrid_uk_1km_mon-30y_198101-201012.nc")), k)
        v[k] = np.stack([rasters.warp(m.astype(float), t, "EPSG:27700", grid, "average") for m in a], -1)
    e, n = np.meshgrid(np.arange(660) * 1000 + 500, (1229 - np.arange(1230)) * 1000 + 500)
    lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(e, n)[1]
    span = v["tasmax"] - v["tasmin"]
    return {"Thornthwaite, as now": f["pet"].astype(float), "Hargreaves": hargreaves(v["tas"], span, lat),
            "FAO 56": penman_monteith(v["tas"], span, v["sun"] / DAYS, v["pv"] / 10, v["sfcWind"], lat, np.nan_to_num(f["elevation"].astype(float)))}


def main(store: str, path: str) -> None:
    d, f, raw = np.load(path), fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    at = places(d, f)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    lot = {t: v.reshape(-1, 12)[at] for t, v in forms(raw, f).items()}
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & np.all([np.isfinite(v).all(1) for v in lot.values()], 0)
    mean = lambda v: share @ np.where(ok[:, None], np.nan_to_num(v.astype(float)), 0) / (share @ ok)[:, None]  # noqa: E731
    tas, pr = mean(d["tas"]), mean(d["pr"])
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    record, months, rain = nearest(raw, x, y), seen(ids), pr.sum(1)
    town = np.array([float(json.loads((ROOT / "data/raw/nrfa/notes_build.json").read_text())[i].get("lcm2015-built-up-areas") or 0) for i in ids])
    gauged = (months * DAYS).sum(1) * 86400 / (np.array([float(place[i]["area_km2"]) for i in ids]) * 1e6) * 1000
    group = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"])
    part = np.stack([share[:, group == j].sum(1) for j in range(len(rivers.WAITS))], 1)
    now, lime = np.array([*rivers.WAITS.values(), np.log(rivers.P["wait_days"])]), np.array([n in ("chalk", "limestone") for n in rivers.WAITS])
    print(f"{ok.mean():.1%} of cells have every grid")
    for t, v in lot.items():
        pet = mean(v)
        q = runoff(tas, pr, pet, record, "off")
        swing = np.log(winter(flow(now, q, part, lime)) / winter(months))
        print(t)
        for name, s in (("under 800 mm", rain < 800), ("the same, no towns", (rain < 800) & (town < 0.1)), ("800 to 1500", (rain >= 800) & (rain < 1500)), ("over 1500", rain >= 1500)):
            gap = (rain - q.sum(1) - (rain - gauged))[s]
            print(f"  {name:20s} {s.sum():3d}: asked {np.median(pet.sum(1)[s]):.0f} mm, wold takes {np.median((rain - q.sum(1))[s]):.0f}, gauges {np.median((rain - gauged)[s]):.0f}; more by {np.median(gap):+.0f} (quarters {np.percentile(gap, 25):+.0f}, {np.percentile(gap, 75):+.0f}); winter over summer {np.exp(np.median(np.abs(swing[s]))):.2f} out, bias {np.exp(np.median(swing[s])):.2f}")
        print(f"  yearly flow within a tenth of the gauge's: {np.mean(np.abs(np.log(q.sum(1) / gauged)) < 0.1):.0%}; middle size of the miss {np.median(np.abs(q.sum(1) - gauged)):.0f} mm")


if __name__ == "__main__":
    main(*sys.argv[1:3])
