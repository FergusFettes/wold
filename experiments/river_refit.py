"""The river's waits fitted again on evaporation from sun, damp, wind and warmth (river_refit.yaml).

uv run python experiments/river_refit.py STORE BASINS.npz     about a minute; WOLD_RAW_PATH set"""

import csv
import json
import sys

import numpy as np
from autumn_rise import nearest, runoff, seen, winter
from daily_flows import places
from wold.history.guard import BRITAIN
from river_months import flow, score
from scipy.optimize import least_squares
from sun_wind_evaporation import forms
from wet_ground import ROOT

from wold import rivers
from wold.sources import Raw
from wold.store import fetch


def fit(q, part, months, lime, to) -> np.ndarray:
    n, real = part.shape[1], months / months.mean(1, keepdims=True)

    def miss(p):
        v = flow(p, q, part, lime)
        v = v / v.mean(1, keepdims=True)
        away = {"months": (np.log(np.maximum(v, 0.01) / real) / np.sqrt(12)).ravel(), "seasons": np.log(winter(v) / winter(real))}
        return np.r_[tuple(away[k] for k in to) + ((p[:n] - p[:n].mean()) * 0.5,)]

    return least_squares(miss, [0.5] * n + [np.log(90)], bounds=([0] * n + [np.log(20)], [1] * n + [np.log(1500)]), loss="soft_l1", f_scale=0.3).x


def main(store: str, path: str) -> None:
    d, f, raw = np.load(path), fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    at = places(d, f)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == "build"}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    lot = {t: v.reshape(-1, 12)[at] for t, v in forms(raw, f).items() if t != "Hargreaves"}
    ok = np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1) & np.all([np.isfinite(v).all(1) for v in lot.values()], 0)
    mean = lambda v: share @ np.where(ok[:, None], np.nan_to_num(v.astype(float)), 0) / (share @ ok)[:, None]  # noqa: E731
    tas, pr = mean(d["tas"]), mean(d["pr"])
    x, y = (np.array([float(place[i][c]) for i in ids]) for c in ("easting", "northing"))
    record, months, rain = nearest(raw, x, y), seen(ids), pr.sum(1)
    note = json.loads((ROOT / "data/raw/nrfa/notes_build.json").read_text())
    country = np.array([float(note[i].get("lcm2015-built-up-areas") or 0) for i in ids]) < 0.1
    group, names = rivers.waiting_rock(d["bedrock_class"], d["superficial_class"]), list(rivers.WAITS)
    part = np.stack([share[:, group == j].sum(1) for j in range(len(names))], 1)
    lime, basin = np.array([n in ("chalk", "limestone") for n in names]), np.array([int(i) // 1000 for i in ids])
    now = np.array([*rivers.WAITS.values(), np.log(rivers.P["wait_days"])])
    q = {(t, y): runoff(tas, pr, mean(v), rec, "off") for t, v in lot.items() for y, rec in (("average", None), ("recorded", record))}
    out = {"in use": flow(now, q["Thornthwaite, as now", "average"], part, lime), "old waits, new air": flow(now, q["FAO 56", "average"], part, lime)}
    for year in ("average", "recorded"):
        new = q["FAO 56", year]
        for t, to in {"both": ("months", "seasons"), "months": ("months",), "seasons": ("seasons",)}.items():
            v, areas = np.zeros_like(new), np.unique(basin)
            for i in range(6):
                left = np.isin(basin, areas[i::6])
                on = ~left & country
                v[left] = flow(fit(new[on], part[on], months[on], lime, to), new[left], part[left], lime)
            out[f"{year}, {t}"] = v
            p = fit(new[country], part[country], months[country], lime, to)
            print(f"{year} year(s), fitted to {t}, {country.sum()} gauges: {dict(zip(names, p[:4].round(2).tolist(), strict=True))}, {np.exp(p[4]):.0f} days")
    lead = part.argmax(1)
    for t, on in ({"all": rain > 0, "country": country} | {n: lead == j for j, n in enumerate(names)} | {"under 800 mm, country": (rain < 800) & country, "800 to 1500": (rain >= 800) & (rain < 1500), "over 1500": rain >= 1500}).items():
        print(f"{t}, {on.sum()}")
        for name, v in out.items():
            s = {a: b[on] for a, b in score(v, months).items()}
            print(f"  {name:20s} winter over summer {np.exp(np.median(np.abs(s['swing']))):.3f} out, within 1.5 {np.mean(np.abs(s['swing']) <= np.log(1.5)):.0%}, bias {np.exp(np.median(s['swing'])):.2f}; each month {np.median(s['month']):.3f}; autumn {np.median(s['late']):+.2f} months")


if __name__ == "__main__":
    main(*sys.argv[1:3])
