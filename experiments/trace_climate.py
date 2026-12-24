"""TraCE and HadCM3 beside today's record and each other, by region and time (trace_climate.yaml). No model of wood or peat is run.
uv run python experiments/trace_climate.py OUT.json"""

import json
import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.history.climate import CELL_M, MODELS, _between, _snapshots, _trace, _trace_ii, _weights, changes, modern_step
from wold.sources import Raw

REGIONS = {"south-east": (480, 130, 640, 340), "south-west": (180, 20, 400, 200), "Wales and Midlands": (240, 200, 460, 400), "north": (300, 420, 460, 620), "Highlands": (180, 700, 340, 940)}  # km
SUMMER = [5, 6, 7]
raw, out = Raw.default(download=False), {}
beyer, trace = _snapshots(raw), _trace(raw)
OWN = {"HadCM3, year 0": (*beyer[:2], beyer[2]["temperature"][0], beyer[2]["precipitation"][0]), "TraCE, 1900-1990": (*trace[:2], trace[2][0], trace[3][0])}


la2, lo2, land2, second = _trace_ii(raw)


def own(la, lo, warm, rain, km, today):
    """A model's own present over the pixels that lie on land within a box, and how many: before any difference is taken."""
    w, s, e, n = km
    ga, go = np.meshgrid(la, lo, indexing="ij")
    x, y = Transformer.from_crs(4326, 27700, always_xy=True).transform(go, ga)
    near = np.array([np.hypot(today[0] - a, today[1] - b).min() < 5000 for a, b in zip(x.ravel(), y.ravel(), strict=True)]).reshape(x.shape)
    ok = (x > w * 1e3) & (x < e * 1e3) & (y > s * 1e3) & (y < n * 1e3) & near & np.isfinite(np.where(np.abs(warm) < 1e10, warm, np.nan)).all(0)
    return warm[:, ok].mean(1), rain[:, ok].mean(1), ok.sum()


for name, (w, s, e, n) in REGIONS.items():
    x, y = (v.ravel() * 1000.0 for v in np.meshgrid(np.arange(w, e + 1, 20), np.arange(s, n + 1, 20)))
    step, wet = modern_step(raw, x, y)
    with np.load("out/modern-step.npz") as g:
        box = (g["e"] > w * 1e3) & (g["e"] < e * 1e3) & (g["n"] > s * 1e3) & (g["n"] < n * 1e3) & np.isfinite(g["tas_1901"]).all(0)
        rain, mild = g["rainfall_1901"][:, box].mean(1), g["tas_1901"][:, box].mean(1)
        today = [g[k][np.isfinite(g["tas_1901"]).all(0)] for k in "en"]
    print(f"\n{name}: the models' own present: July C, January C, rain of the year mm, of June to August mm")
    print(f"  {'HadUK, 1901-1930':18s} {mild[6]:5.1f} {mild[0]:5.1f} {rain.sum():6.0f} {rain[SUMMER].sum():5.0f}")
    for who, now in OWN.items():
        a, b, count = own(*now, (w, s, e, n), today)
        out[f"{name} {who}"] = {"july": a[6], "january": a[0], "rain": b.sum(), "summer rain": b[SUMMER].sum(), "pixels": int(count)}
        print(f"  {who:18s} {a[6]:5.1f} {a[0]:5.1f} {b.sum():6.0f} {b[SUMMER].sum():5.0f}   {count} pixels")
    cells = _weights(*Transformer.from_crs(4326, 27700, always_xy=True).transform(lo2, la2), x, y, CELL_M, np.inf, land2)
    a, b = ((second[k][-1] @ cells).mean(1) for k in ("temperature", "precipitation"))
    print(f"  {'TraCE II, 1901-1930':18s} {a[6]:5.1f} {a[0]:5.1f} {b.sum():6.0f} {b[SUMMER].sum():5.0f}   cells of 3.75 degrees")
    print(f"\n{name}: from 1901-1930; July C, January C, rain of the year %, rain of June to August %, July evaporation %")
    for model in MODELS:
        warm, pr, pet = changes(x, y, raw, model)
        t = np.nanmean(warm - step, -1)
        r = np.nanmean(pr / wet, -1) * rain
        p = np.nanmean(pet, -1)
        p = p / p[0]
        out[f"{name} {model}"] = {"july": t[:, 6].tolist(), "january": t[:, 0].tolist(), "rain": (r.sum(1) / rain.sum()).tolist(), "summer rain": (r[:, SUMMER].sum(1) / rain[SUMMER].sum()).tolist(), "july evaporation": p[:, 6].tolist()}
        if model in ("trace", "trace_ii"):
            mid = np.array([t[max(k - 5, 0): k + 6].mean(0) for k in range(len(t))])
            off = np.abs(t - mid)[:, 6]
            jump = np.abs(np.diff(t.mean(1)))
            print(f"  {model}, July off the thousand years about it: most {off[:81].max():.2f} C after 8,000 BP, at {100 * off[:81].argmax()}; yearly mean between centuries: most {jump.max():.1f} C at {100 * jump.argmax()} BP, {jump[:100].max():.1f} after 10,000")
        for k in range(13):
            v = [_between(np.array(out[f"{name} {model}"][q]), 1000 * k) for q in ("july", "january", "rain", "summer rain", "july evaporation")]
            print(f"  {model:12s} {k:2d}  {v[0]:+5.1f} {v[1]:+5.1f}  {100 * v[2] - 100:+4.0f} {100 * v[3] - 100:+4.0f}  {100 * v[4] - 100:+4.0f}")
Path(sys.argv[1]).write_text(json.dumps(out))
