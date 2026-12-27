"""Rain less river in valleys that should leak little, beside what wold's soil loses there, on two evaporations (water_books.yaml).

uv run python experiments/water_books.py BASINS.npz FLOWS LAND.json     inputs as rain_passes.py fields; about 40 s for 143 basins"""

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from rain_passes import CROP, FIRST, ROOT, TOWN, basins, flows, years

from wold import hub
from wold.history.start import to_channel

DAYS, WIND = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]), 2.0  # m/s at 2 m, FAO-56's stand-in where wind is not measured

FIRST_47 = set("27001 27003 27030 27043 27079 28003 28023 28039 28049 28080 34004 34006 34007 34010 35002 35010 37001 37005 37006 37007 37008 37012 37018 37019 37020 37024 40009 43018 45008 45012 46005 46007 47004 47009 47013 48001 48005 48006 48010 69032 72004 72007 72008 72015 76004 76008 76014".split())  # looked at before the rain rule's form was chosen (rain_passes.yaml)
# Rain of 2001 to 2020 over that of 1991 to 2020: the Met Office's regional series, https://www.metoffice.gov.uk/pub/data/weather/uk/climate/datasets/Rainfall/date/ (Open Government Licence).
# The record beside the wells cannot tell it: `Record.of` takes each month's trend out.
WETTER = {"north west": 1.012, "north east": 1.014, "midlands": 1.002, "east": 1.004, "south east": 0.997, "south west": 0.987}


def region(x: float, y: float) -> str:
    """About which of the Met Office's regions a gauge stands in, by straight lines."""
    if y > 380_000:
        return "north west" if x < 400_000 else "north east"
    if x > 540_000 and y > 220_000:
        return "east"
    if y > 230_000:
        return "midlands"
    return "south west" if x < 390_000 else "south east"


def reduced(tas, dtr, sun, height, lat=52.7):
    """FAO-56 equation 6 by the month where damp and wind are not at hand: vapour pressure from the night's lowest warmth, wind 2 m/s. `sun` MJ a m2 a day, height m."""
    held = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))  # noqa: E731
    high, low, j = tas + dtr / 2, tas - dtr / 2, 2 * np.pi * (30.4 * np.arange(12) + 15) / 365
    tilt = 0.409 * np.sin(j - 1.39)
    half = np.arccos(-np.tan(np.radians(lat)) * np.tan(tilt))
    top = 37.6 * (1 + 0.033 * np.cos(j)) * (half * np.sin(np.radians(lat)) * np.sin(tilt) + np.cos(np.radians(lat)) * np.cos(tilt) * np.sin(half))
    clear = np.clip(sun / ((0.75 + 2e-5 * height) * top), 0.3, 1)
    net = 0.77 * sun - 4.903e-9 * ((high + 273.16) ** 4 + (low + 273.16) ** 4) / 2 * (0.34 - 0.14 * np.sqrt(held(low))) * (1.35 * clear - 0.35)
    steep, damp = 4098 * held(tas) / (tas + 237.3) ** 2, 0.000665 * 101.3 * ((293 - 0.0065 * height) / 293) ** 5.26
    dry = (held(high) + held(low)) / 2 - held(low)
    return np.maximum((0.408 * steep * net + damp * 900 / (tas + 273) * WIND * dry) / (steep + damp * (1 + 0.34 * WIND)), 0.001) * DAYS


def clean(s: dict) -> bool:
    """Little rock that leaks, few towns, a quick river, and natural by the archive's code or a benchmark station."""
    return (s["high-perm-bedrock"] or 0) < 0.05 and (s["lcm2015-built-up-areas"] or 0) < 0.08 and s["gdf-base-flow-index"] < 0.6 and (s["factors-affecting-runoff"] in ("N", "", None) or s["benchmark"])


def main(path: str, where: str, land: str) -> None:
    info = {str(s["id"]): s for s in json.loads(Path(land).read_text())}
    p, g, d, box, sq, of, inside, weight = basins(path)
    p = replace(p, to_channel=to_channel(str(next(Path.home().glob(".cache/wold/*/britain-recorded-*.npz"), None) or hub.data().rivers), np.stack([sq // 660, sq % 660], 1)))
    with np.load(path) as z:
        f = {k: z[f"f {k}"].astype(float) for k in ("tas", "dtr", "rsds", "elevation", "pr", "site_fraction[class]")}
    ok = np.isfinite(f["pr"].sum(-1)) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0)
    f = {k: v[ok] for k, v in f.items()}
    area = {r["id"]: float(r["km2"]) for r in csv.DictReader(open(ROOT / "checks/data/leak_basins.csv"))}
    ids, index, mine = np.unique(of), {s: i for i, s in enumerate(sq)}, np.zeros((len(sq), 2))
    use_of = lambda i: np.array([info[i].get(f"lcm2015-{k}") or 0 for k in ("cropland", "built-up-areas")])  # noqa: E731
    for i in sorted(ids, key=lambda i: -area[i]):
        mine[[index[s] for s in inside[of == i] if s in index]] = use_of(i)
    fields = 1 + mine[:, :1] * (CROP - 1) + mine[:, 1:] * (TOWN - 1)
    seen = np.stack([flows(Path(where) / f"{i}.csv", area[i], int(d["years"][0]), len(d["years"])) for i in ids])
    seen[:, d["years"] < FIRST] = np.nan
    use = np.isfinite(seen).sum((1, 2)) >= 120
    seen, ids = seen[use], ids[use]
    A = np.nanmean(seen, 1)
    share = []
    for i in ids:
        j = np.array([index.get(s, -1) for s in inside[of == i]])
        w = np.where(j >= 0, weight[of == i], 0)
        share.append((j, w / w.sum()))
    drift = d["year_pr"].astype(float).mean(-1)
    late = d["years"] >= FIRST
    rain = np.array([info[i]["saar-1991-2020"] * WETTER[region(info[i]["easting"], info[i]["northing"])] for i in ids])
    told_rain = np.array([w @ (np.asarray(g["pr"]).sum(-1) * drift[late].mean(0)[box])[j] for j, w in share])  # the map's, as the engine is given it
    more = np.ones((len(sq), 1))
    for k in np.argsort([-area[i] for i in ids]):
        more[share[k][0][share[k][0] >= 0]] = rain[k] / told_rain[k]
    good, q = np.array([clean(info[i]) for i in ids]), A.sum(1)
    asks = {"warmth": np.asarray(g["pet"]), "reduced FAO-56": reduced(f["tas"], f["dtr"], f["rsds"], f["elevation"][:, None])}
    print(f"{len(ids)} rivers, {good.sum()} clean")
    for i, r, a, e in zip(ids[good], rain[good], q[good], [[w @ v.sum(1)[j] for v in asks.values()] for (j, w), k in zip(share, good, strict=True) if k], strict=True):
        print(f"  {i:6} {info[i]['name'][:34]:34} rain {r:5.0f} river {a:5.0f} used {r - a:4.0f} | asked by warmth {e[0]:.0f}, by FAO-56 {e[1]:.0f}")
    later = ~np.isin(ids, list(FIRST_47))
    print(f"clean, middle: used {np.median((rain - q)[good]):.0f} mm a year; the map's rain less the archive's {np.median((told_rain - rain)[good]):+.0f}")
    warm, sun = asks.values()
    arms = [("warmth, rain as it was", warm, 1.0, 2.0), ("warmth, no rain passes", warm, more, 0.0), ("warmth", warm, more, 2.0), ("reduced FAO-56, no rain passes", sun, more, 0.0), ("reduced FAO-56", sun, more, 2.0)]
    for name, pet, wetter, power in arms:
        sent = years(p, {**g, "pet": pet * fields, "pr": np.asarray(g["pr"]) * wetter}, d, box, passes=power)
        told = np.where(np.isfinite(seen), np.array([np.tensordot(w, sent[j], 1) for j, w in share]), np.nan)
        B = np.nanmean(told, 1)
        out, miss = B.sum(1) - q, 12 * np.abs(A / q[:, None] - B / B.sum(1, keepdims=True)).mean(1)
        print(f"{name:31} river told less seen, mm a year, middle: clean {np.median(out[good]):+.0f}, all {np.median(out):+.0f}; under 300 mm {np.median(out[q < 300]):+.0f}, over 700 {np.median(out[q > 700]):+.0f}; dry autumns {np.median(B[q < 300][:, 8:11].sum(1)):.0f} for {np.median(A[q < 300][:, 8:11].sum(1)):.0f}; within a tenth {np.mean(np.abs(out) < 0.1 * q):.0%}; monthly miss {miss.mean():.3f}, clean {miss[good].mean():.3f}, 47 first and 96 later {miss[~later].mean():.3f} {miss[later].mean():.3f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
