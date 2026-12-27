"""Wicken Fen, April 2010 to March 2011, fed by its ditches by the difference in level, in place of an even 10 mm a month (fen_ditch.yaml).

uv run python experiments/fen_ditch.py CAMBRIDGE.txt [SPACING_M SUMMER_M WINTER_M]

CAMBRIDGE.txt: https://www.metoffice.gov.uk/pub/data/weather/uk/climate/stationdata/cambridgedata.txt (Met Office, Open Government Licence).
Its rain is scaled to the square's yearly mean; the square's evaporation is moved from year to year by Hargreaves' form on its warmth."""

import math
import re
import sys
from dataclasses import replace

import numpy as np
from downhill_sites import SITES

from wold import hub
from wold.engine import Engine
from wold.engine.core import FLUXES, STEPS
from wold.engine.site import read

YEARS, SETTLE, DAYS = range(1995, 2012), 8, 30.4
K, DEEP = {"drained a little": 0.36, "untouched": 4.2}, 1.5  # m a day, medians of East Anglian fen peat (fen_feed.yaml); m
STRENGTHS, DITCHES = (25, 50, 100), {"0.1 all year": (0.1, 0.1), "0.2 all year": (0.2, 0.2), "0.4 summer, 0.1 winter": (0.4, 0.1), "0.4 summer, brim winter": (0.4, 0.0), "0.5 summer, brim winter": (0.5, 0.0)}


def weather(path: str, g: dict) -> dict[str, np.ndarray]:
    """(years, months) of warmth, rain and evaporation."""
    rows = {}
    for line in open(path):
        t = [re.sub(r"[*#$]", "", x) for x in line.split()]
        if len(t) > 5 and t[0].isdigit() and int(t[0]) in YEARS:
            rows[int(t[0]), int(t[1])] = [float(t[i]) for i in (2, 3, 5)]
    high, low, rain = np.array([[rows[y, m] for m in range(1, 13)] for y in YEARS]).transpose(2, 0, 1)
    j, lat = 30.4 * np.arange(12) + 15, math.radians(52.3)
    tilt = 0.409 * np.sin(2 * math.pi * j / 365 - 1.39)
    sun = np.arccos(-math.tan(lat) * np.tan(tilt))
    top = (1 + 0.033 * np.cos(2 * math.pi * j / 365)) * (sun * math.sin(lat) * np.sin(tilt) + math.cos(lat) * np.cos(tilt) * np.sin(sun))
    asked = top * ((high + low) / 2 + 17.8) * np.sqrt(high - low)
    return {"tas": (high + low) / 2, "pr": rain * g["pr"][0].sum() / rain.mean(0).sum(), "pet": asked / asked.mean(0) * g["pet"][0]}


def seasons(summer: float, winter: float) -> np.ndarray:
    """How far under the ground the ditches stand, by month: low from May to August, half way in April and September."""
    half = (summer + winter) / 2
    return np.array([winter] * 3 + [half] + [summer] * 4 + [half] + [winter] * 3)


def run(p, w, soil: str, strength: float, ditch: np.ndarray):
    """Month means of depth, (years, months), and mm in from outside. `strength`: mm a month for each m the ditch stands over the fen; 0 is the even feed."""
    h = p.habitats.index("floodplain")
    if strength:
        p = replace(p, through=np.where(np.arange(len(p.habitats)) == h, strength / DAYS * p.soil_depth[0, h], 0.0)[None])
    head = {"head": np.asarray(ditch, float)[None, None]} if strength else {}
    e, depth, came = Engine(p, [soil], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 10}), [], []
    for y in [0] * SETTLE + list(range(len(YEARS))):
        before = e.books[0, 0].copy()
        depth.append(e.year({k: v[y][None, None] for k, v in w.items()} | head)["water_depth"][0, 0, h].copy())
        came.append(-dict(zip(FLUXES, e.books[0, 0] - before, strict=True))["stream"])
    assert np.abs(e.residual()).max() < 1e-6
    return np.array(depth[SETTLE:]), np.array(came[SETTLE:])


def tell(name: str, z: np.ndarray, came: np.ndarray) -> None:
    i = YEARS.index(2010)
    a, b = z[i], z[i + 1]
    print(f"  {name:44} summer {a[5:8].mean():.2f} winter {np.mean([a[11], b[0], b[1]]):.2f} lowest {a[3:11].max():.2f} in month {4 + a[3:11].argmax()} | usual year {np.median(z[:, 5:8]):.2f} {np.median(z[:, [0, 1, 11]]):.2f} | in from outside {np.median(came):.0f} mm a year")


def main(path: str, *given: str) -> None:
    p, g = read([hub.data().store], [("Wicken", *SITES["Wicken"][0])])
    w, i = weather(path, g), YEARS.index(2010)
    r, d = (np.r_[w[k][i, 8:], w[k][i + 1, :1]] for k in ("pr", "pet"))
    print(f"rain less what grass asks, 2010, mm: August {w['pr'][i, 7] - w['pet'][i, 7]:.0f}; September to December {(r - d)[:4].sum():.0f}; to January {(r - d).sum():.0f}")
    print("measured: summer 0.48, winter 0.11, lowest 0.66 in month 8 | usual year 0.33 0.12")
    if given:
        far, summer, winter = map(float, given)
        cases = [(f"ditches {far:.0f} m apart, peat {k}", 8 * v * DEEP * 1000 * DAYS / far**2, seasons(summer, winter)) for k, v in K.items()]
    else:
        cases = [(f"ditch {k}, {s} mm a month a m", s, seasons(*v)) for s in STRENGTHS for k, v in DITCHES.items()]
    for soil in ("simple", "detailed"):
        print(soil)
        for name, strength, ditch in [("even feed, 10 mm a month", 0.0, np.zeros(12)), *cases]:
            tell(name, *run(p, w, soil, strength, ditch))


if __name__ == "__main__":
    main(*sys.argv[1:])
