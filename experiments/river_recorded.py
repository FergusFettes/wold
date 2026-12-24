"""The river map's months from thirty recorded years on evaporation from sun, damp, wind and warmth: the waits fitted at the build gauges, then one look at
the test gauges (river_recorded.yaml).

uv run python experiments/river_recorded.py STORE BASINS.npz build|test     two minutes; WOLD_RAW_PATH set"""

import csv
import json
import sys

import numpy as np
from daily_flows import places
from wold.history.guard import BRITAIN
from river_months import flow, score
from river_refit import fit
from sun_wind_evaporation import forms
from wet_ground import ROOT

from wold import habitat, rivers
from wold.sources import Raw
from wold.sources.climate import DAYS
from wold.sources.records import haduk_years
from wold.store import fetch


def seen(ids: list[str], part: str) -> np.ndarray:
    total = {}
    for r in csv.DictReader(open(ROOT / f"data/raw/nrfa/monthly_{part}.csv")):
        total.setdefault((r["id"], int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
    return np.array([[np.mean(total.get((i, m), [np.nan])) for m in range(12)] for i in ids])


def tell(out, months, gauged, sets) -> None:
    for t, on in sets.items():
        print(f"{t}, {on.sum()}")
        for name, (v, year) in out.items():
            s = {a: b[on] for a, b in score(v, months).items()}
            print(f"  {name:22s} winter over summer {np.exp(np.median(np.abs(s['swing']))):.3f} out, within 1.5 {np.mean(np.abs(s['swing']) <= np.log(1.5)):.0%}, bias {np.exp(np.median(s['swing'])):.2f}; each month {np.median(s['month']):.3f}; "
                  f"autumn {np.median(s['late']):+.2f} months; year within a tenth {np.mean(np.abs(np.log(year / gauged))[on] < 0.1):.0%}, middle miss {np.median(np.abs(year - gauged)[on]):.0f} mm")


def main(store: str, path: str, which: str) -> None:
    d, f, raw = np.load(path), fetch(BRITAIN, "open", store).fields, Raw.default(download=False)
    place = {r["id"]: r for r in csv.DictReader(open(ROOT / "checks/data/river_gauges.csv")) if r["part"] == which}
    k = np.array([str(int(i)) in place for i in d["id"]])
    ids, km2 = [str(int(i)) for i in d["id"][k]], d["km2"][k].astype(float)
    share = km2 / km2.sum(1, keepdims=True)
    at = places(d, f)
    use = np.flatnonzero((share > 0).any(0) & np.isfinite(d["tas"]).all(1) & np.isfinite(d["pr"]).all(1))
    row, col = np.divmod(at[use], 660)
    air = {t: v.reshape(-1, 12)[at[use]].astype(float) for t, v in forms(raw, f).items() if t != "Hargreaves"}
    good = np.all([np.isfinite(v).all(1) for v in air.values()], 0)
    use, row, col, air = use[good], row[good], col[good], {t: v[good] for t, v in air.items()}
    old, new = air["Thornthwaite, as now"], air["FAO 56"]
    tas, pr = d["tas"][use].astype(float), d["pr"][use].astype(float)
    years = haduk_years(raw, col * 1000 + 500.0, (1229 - row) * 1000 + 500.0, f["dtr"].reshape(-1, 12)[at[use]].astype(float))
    group, names = rivers.waiting_rock(d["bedrock_class"][use], d["superficial_class"][use]), list(rivers.WAITS)
    w = share[:, use] / share[:, use].sum(1, keepdims=True)
    part = np.stack([w[:, group == j].sum(1) for j in range(len(names))], 1)
    lime = np.array([n in ("chalk", "limestone") for n in names])
    months, rain = seen(ids, which), w @ pr.sum(1)
    gauged = (months * DAYS).sum(1) * 86400 / (np.array([float(place[i]["area_km2"]) for i in ids]) * 1e6) * 1000

    def river(q, shares, days):
        held = np.array(list(shares.values()))[group][:, None]
        return w @ ((1 - held) * q + held * rivers.wait(q, days))

    a, b = rivers.monthly_runoff(tas, pr, old), rivers.monthly_runoff(tas, pr, new, years=years)
    out = {"in use": (river(a, rivers.WAITS, rivers.P["wait_days"]), w @ habitat.runoff(pr, old))}
    if which == "build":
        note = json.loads((ROOT / "data/raw/nrfa/notes_build.json").read_text())
        country = np.array([float(note[i].get("lcm2015-built-up-areas") or 0) for i in ids]) < 0.1
        basin, v, q = np.array([int(i) // 1000 for i in ids]), np.zeros((len(ids), 12)), np.stack([w[:, group == j] @ b[group == j] for j in range(len(names))], 1)
        whole, areas = q.sum(1), np.unique(basin)
        by_water = q.sum(2) / whole.sum(1, keepdims=True)  # a rock's share of the water, not of the land
        for i in range(6):
            left = np.isin(basin, areas[i::6])
            on = ~left & country
            v[left] = flow(fit(whole[on], by_water[on], months[on], lime, ("months", "seasons")), whole[left], by_water[left], lime)
        p = fit(whole[country], by_water[country], months[country], lime, ("months", "seasons"))
        print(f"fitted to {country.sum()} build gauges: {dict(zip(names, p[:4].round(2).tolist(), strict=True))}, {np.exp(p[4]):.0f} days")
        out |= {"new, basins left out": (v, w @ habitat.runoff(pr, new)), "new, fitted to all": (river(b, dict(zip(names, p[:4], strict=True)), np.exp(p[4])), w @ habitat.runoff(pr, new))}
    else:
        out["new, frozen"] = (river(b, rivers.RECORDED, rivers.RECORDED_DAYS), w @ habitat.runoff(pr, new))
    held = np.isfinite(months).all(1)
    print(f"{held.sum()} of {len(ids)} {which} gauges with every month")
    out = {t: (a[held], b[held]) for t, (a, b) in out.items()}
    rain, lead = rain[held], part.argmax(1)[held]
    tell(out, months[held], gauged[held], {"all": rain > 0, "chalk": lead == 0, "under 800 mm": rain < 800, "800 to 1500": (rain >= 800) & (rain < 1500), "over 1500": rain >= 1500})


if __name__ == "__main__":
    main(*sys.argv[1:4])
