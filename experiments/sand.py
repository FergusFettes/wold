"""Why does the sand not turn acid? Causes one at a time, at three base-poor places, against measured pH.

uv run python experiments/sand.py out/e2b --stores out/e1
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from acidity import COVERS, HERE, drainage, garden, largest

from wold.engine.chemistry import FLUXES, Chemistry, carriers
from wold.engine.params import CHEM
from wold.engine.site import read

PLACES = ("sandy_heath", "pinewood_glen", "wet_west")
PLANTS = ("small-leaved lime", "pedunculate oak", "Scots pine", "grass", "bare")
YEARS = 6000
# Weathering slows with a soil's age as age^-0.71 (Taylor and Blum 1995). The manual's rate is taken to hold at 11,000
# years, the age of ground the ice left; Thursley was never under it, and 100,000 is a prior.
AGE = {"sandy_heath": 100_000}
# Bases in 20 kg/m2 of stems (prior), at the manual's table 5.8 contents: oak 0.165 eq/kg, pine 0.090; lime as oak.
WOOD = {"small-leaved lime": 3.3, "pedunculate oak": 3.3, "Scots pine": 1.8}
WEAK, STRONG = {"organic_acids": "santore"}, {"organic_acids": "oliver"}
CAUSES = {
    "as in E2": WEAK,
    "organic acids (Oliver)": STRONG,
    "weathering slows": WEAK | {"age": True},
    "one stand of wood grows": WEAK | {"wood": 150},
    "wood removed for ever": WEAK | {"wood": YEARS},
    "nitrate, 1.4 kg N/ha": WEAK | {"acid": 0.01},
    "150 years of acid rain": WEAK | {"rain": 0.1},
    "roots only in the top": WEAK | {"shallow": True},
    "both of those with a source": STRONG | {"age": True},
    "both, and acid rain": STRONG | {"age": True, "rain": 0.1},
}


def grow(places, f, water, organic_acids, age=False, wood=0, acid=0.0, rain=0.0, shallow=False, steps=(YEARS,)):
    n = len(PLANTS)
    c = Chemistry(places, list(f["rock"]), list(f["cover"]), f["tas"].mean(-1), np.array([COVERS[k] for k in PLANTS]),
                  np.zeros((len(places.names), 2)), acid=np.full(n, acid), organic_acids=organic_acids)
    if age:
        c.weather *= np.array([(AGE.get(p, 11_000) / 11_000) ** -0.71 for p in places.names])[:, None, None]
    if shallow:
        c.roots = np.array([1.0, 0.0])
    fell = f["pr"].sum(-1)[None].repeat(n, 0) / 1000
    build = -np.array([WOOD.get(k, 0.0) for k in PLANTS])[:, None, None, None] / 150 * c.roots
    kept = {}
    for y in range(1, YEARS + 1):
        if y <= wood:
            c.edit("bases", build, "wood")
            c.log.clear()
        if y == YEARS - 149:
            c.acid = c.acid + rain
        c.year(fell, water)
        if y in steps:
            kept[y] = (c.ph.copy(), c.base_saturation.copy(), c.last.copy())
    assert np.abs(c.residual()).max() < 1e-6
    return c, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--stores", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(HERE / "places.csv")) if r["name"] in PLACES]
    places, f = read([a.stores / r["name"] for r in rows], [(r["name"], float(r["x"]), float(r["y"])) for r in rows])
    water = drainage(places, f)[[{"grass": 1, "bare": 2}.get(k, 0) for k in PLANTS]]
    places, big = largest(places)
    here, table = np.arange(len(rows)), []
    c, kept = grow(places, f, water, **STRONG, steps=(100, 1000, YEARS))
    budget = []
    for y, (ph, bs, last) in kept.items():
        for (r, k), (j, h), n in itertools.product(enumerate(PLANTS), zip(here, big, strict=True), (0, 1)):
            q = water[r, j, h, n]
            budget.append((places.names[j], k, y, ("top", "below")[n], q, ph[r, j, h, n], bs[r, j, h, n], *last[r, j, h, n],
                           CHEM["deposition"][0] if n == 0 else 0.0, *(q * v for v in carriers(ph[r, j, h, n], *c.props[j, h, n, :9]))))
    pd.DataFrame(budget, columns=["place", "plants", "year", "layer", "drainage_m", "ph", "saturation", *FLUXES, "from_air", "bicarbonate",
                                  "organic", "hydrogen", "aluminium"]).to_csv(a.out / "budget.csv", index=False)
    for cause, how in CAUSES.items():
        c, _ = grow(places, f, water, **how)
        for way, ph in (("soil water", c.ph), ("water", c.measured("water")), ("cacl2", c.measured("cacl2"))):
            for r, k in enumerate(PLANTS):
                table += [(cause, places.names[j], k, way, ph[r, j, h, 0], c.base_saturation[r, j, h, 0]) for j, h in zip(here, big, strict=True)]
    t = pd.DataFrame(table, columns=["cause", "place", "plants", "method", "ph", "saturation"])
    t.to_csv(a.out / "causes.csv", index=False)
    for way in ("soil water", "water", "cacl2"):
        x = t[(t.method == way) & t.plants.isin(["small-leaved lime", "Scots pine", "bare"])]
        print(way)
        print(x.pivot_table(index="cause", columns=["place", "plants"], values="ph", sort=False).round(1).to_string())
    for x in (0.0, 0.1, 0.2):
        g = garden(x)
        print(f"garden, acid {x}: r = {g.saturation.corr(g.saturation_seen):.2f}, {g.ph.corr(g.ph_seen):.2f}; spread {np.ptp(g.saturation):.0f} against "
              f"{np.ptp(g.saturation_seen):.0f} %; pH off by {(g.ph - g.ph_seen).mean():+.2f} as soil water, {(g.ph_water - g.ph_seen).mean():+.2f} as measured")


if __name__ == "__main__":
    main()
