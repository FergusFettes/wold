"""Why July of 7,000 BP differs between wold's past climate and landsim's, both from the same model's snapshots (past_summers.yaml). By places in the
south-east: today's July, the step back to before the warming, the model's change, and what smoothing does to it.
uv run python experiments/past_summers.py STORE [MODEL]     from the folder that holds out/ and data/; MODEL for the last table alone"""

import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.history.climate import KYR, Past, _snapshots, box, changes, modern_step
from wold.sources import Raw
from wold.store import fetch

PLACES = {"Breckland": (587, 283), "Norfolk": (610, 310), "Essex": (580, 210), "Thames": (480, 190), "Weald": (550, 130), "Fens": (540, 290)}
JULY, FLAT_K, LANDSIM_M = 6, 0.8, 30_000

raw = Raw.default(download=False)
x, y = (1000.0 * np.array([p[k] for p in PLACES.values()]) + 500 for k in (0, 1))
f = [fetch((a - 500, b - 500, a + 500, b + 500), "open", Path(sys.argv[1])).fields for a, b in zip(x, y, strict=True)]
now = {k: np.array([np.ravel(v[k]) for v in f], float) for k in ("tas", "pr", "pet")}
past = Past(now, x, y)
step = modern_step(raw, x, y)[0]
warm, rain, pet = changes(x, y, raw)
la, lo, v = _snapshots(raw)
t = v["temperature"]
lon, lat = Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)
pixel = np.array([(np.abs(la - b).argmin(), np.abs(lo - a).argmin()) for a, b in zip(lon, lat, strict=True)])
one = lambda k: t[k, JULY][pixel[:, 0], pixel[:, 1]] - t[0, JULY][pixel[:, 0], pixel[:, 1]]  # noqa: E731


def smooth(k, sigma):
    """landsim's and wold's smoothing: a bell over the model's land."""
    a = t[k, JULY] - t[0, JULY]
    ga, go = np.meshgrid(la, lo, indexing="ij")
    ok = np.isfinite(a) & (np.abs(np.nan_to_num(a, nan=1e20)) < 1e10)
    px, py = Transformer.from_crs(4326, 27700, always_xy=True).transform(go[ok], ga[ok])
    w = np.exp(-(np.hypot(px[:, None] - x, py[:, None] - y) ** 2) / (2 * sigma**2))
    return a[ok] @ w / w.sum(0)


print(f"{'':44s}" + "".join(f"{p:>11s}" for p in PLACES))
line = lambda name, a: print(f"{name:44s}" + "".join(f"{q:11.2f}" for q in a))  # noqa: E731
line("July now, 1981-2010", now["tas"][:, JULY])
line("step back, wold: July of 1901-1930 less it", step[JULY])
line("step back, landsim: every month", [-FLAT_K] * len(x))
line("model, 7,000 BP: nearest pixel", one(7))
line("  smoothed over 30 km, as landsim", smooth(7, LANDSIM_M))
line("  smoothed over 60 km, as wold", warm[7, JULY] - step[JULY])
line("July 7,000 BP, wold", past.at(7000)["tas"][:, JULY])
line("July 7,000 BP, landsim's way", now["tas"][:, JULY] - FLAT_K + smooth(7, LANDSIM_M))
line("warmest month 7,000 BP, wold", past.at(7000)["tas"].max(1))
for k in KYR[:12]:
    line(f"  model's July change at {k},000 BP, 60 km", warm[k, JULY] - step[JULY])
for name, a in (("rain, mm a year", "pr"), ("evaporation wanted, mm a year", "pet")):
    line(f"{name}, now", now[a].sum(1))
    line(f"{name}, 7,000 BP wold", past.at(7000)[a].sum(1))
line("rain May to August, 7,000 BP over now", past.at(7000)["pr"][:, 4:8].sum(1) / now["pr"][:, 4:8].sum(1))
line("evaporation May to August, over now", past.at(7000)["pet"][:, 4:8].sum(1) / now["pet"][:, 4:8].sum(1))

BOX, SOIL_MM = (480_000, 130_000, 640_000, 340_000), 150.0  # the south-east as weald took it; water a root zone holds, as landsim's bucket at 1 m


def taken(pr, pet):
    """Water taken up in a year over water wanted, from landsim's monthly bucket."""
    w, got = np.full(pr.shape[1], SOIL_MM), 0.0
    for m in range(48):
        there = w + pr[m % 12]
        e = np.minimum(pet[m % 12], there * np.clip(w / SOIL_MM, 0.2, 1))
        w = np.minimum(there - e, SOIL_MM)
        got = got + e if m >= 36 else 0.0
    return got / pet.sum(0)


whole = fetch(BOX, "open", Path(sys.argv[1])).fields
land = np.isfinite(whole["pr"]).all(-1) & (np.nan_to_num(whole["site_fraction[class]"])[..., 1:].sum(-1) > 0)
climate = box(Path(sys.argv[1]), BOX, raw, *sys.argv[2:])
ages = {k: {n: a[land].T for n, a in climate(1000 * k).items()} for k in range(12)}
print(f"\nland of E 480-640, N 130-340 km, {land.sum():,} squares\n{'BP':>7s}{'July':>8s}{'rain':>7s}{'May-Aug':>9s}{'wanted':>8s}{'taken/wanted':>14s}{'July over the thousand years either side':>42s}")
july = np.array([c["tas"][JULY].mean() for c in ages.values()])
for k, c in ages.items():
    beside = f"{july[k] - (july[k - 1] + july[k + 1]) / 2:42.2f}" if 0 < k < 11 else ""
    print(f"{1000 * k:7,d}{july[k]:8.2f}{c['pr'].sum(0).mean():7.0f}{c['pr'][4:8].sum(0).mean():9.0f}{c['pet'].sum(0).mean():8.0f}{taken(c['pr'], c['pet']).mean():14.2f}{beside}")
