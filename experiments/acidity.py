"""How far does soil pH move in 6,000 years, and how much of that is litter against rainfall? Ground only.

uv run python experiments/acidity.py out/e2 --stores out/e1     (WOLD_RAW_PATH set, as for the engine)

Vegetation is fixed: nothing here lets soil change which trees grow.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from wold.engine import Engine
from wold.engine.chemistry import STAGNANT, Chemistry
from wold.engine.core import Places
from wold.engine.params import CHEM
from wold.engine.site import read

HERE = Path(__file__).parent
TOP_M = CHEM["top_m"][0]
# Reich et al. 2005, table 1 and 2, 0-20 cm: litter kg/ha a year, its calcium mg/g; pH, base saturation %.
GARDEN = {"small-leaved lime": (2901, 22.4, 4.64, 53.2), "sycamore": (3715, 20.5, 4.36, 51.0), "Norway maple": (2801, 19.0, 4.99, 47.9),
          "beech": (3091, 12.7, 4.14, 40.1), "silver birch": (2559, 12.6, 4.55, 35.5), "silver fir": (802, 12.5, 4.12, 46.8),
          "pedunculate oak": (2237, 11.5, 4.22, 40.0), "Norway spruce": (1845, 11.0, 3.85, 28.1), "red oak": (5595, 10.8, 4.18, 33.4),
          "Douglas fir": (1181, 9.7, 3.96, 34.0), "hornbeam": (1662, 9.0, 4.15, 41.5), "larch": (1293, 7.0, 4.03, 41.5),
          "Scots pine": (3293, 5.8, 4.01, 28.9), "black pine": (2794, 3.7, 4.11, 27.9)}
CALCIUM = {k: v[0] * v[1] / 20.04 / 1e4 for k, v in GARDEN.items()}  # eq/m2 a year
COVERS = {k: CALCIUM[k] for k in ("small-leaved lime", "beech", "pedunculate oak", "silver birch", "Scots pine")} | {"grass": 0.08, "bare": 0.0}  # grass: prior
RAIN = (0.5, 1.0, 1.5)  # drainage and sea salt, against the place's own
# prior: carbonate at the start, % by mass, top and below, by cover and then rock. None: no carbonate.
CARBONATE = {"till": 10.0, "alluvium": 5.0, "blown_sand": 3.0, "chalk": 50.0, "limestone": 5.0, "peat": 0.0}


def garden(acid: float) -> pd.DataFrame:
    """Reich's 30 years: loamy sand under former pine, 8.2 degC. Start: what the Scots pine plots still hold."""
    one = np.ones((1, 1))
    p = Places(["Siemianice"], ["all"], one, one, one, 0 * one, np.array([["loamy_sand"]]))
    n = len(GARDEN)
    c = Chemistry(p, ["sand"], ["glaciofluvial_sand_gravel"], np.array([8.2]), np.array(list(CALCIUM.values())), np.zeros((1, 2)),
                  start=0.29, acid=np.full(n, acid))
    for _ in range(30):
        c.year(np.full((n, 1), 0.55), np.broadcast_to([0.30, 0.15], (n, 1, 1, 2)))
    seen = np.array(list(GARDEN.values()))
    return pd.DataFrame({"species": list(GARDEN), "acid": acid, "ph": c.ph[:, 0, 0, 0], "ph_water": c.measured()[:, 0, 0, 0], "ph_seen": seen[:, 2],
                         "saturation": 100 * c.base_saturation[:, 0, 0, 0], "saturation_seen": seen[:, 3]})


def drainage(places: Places, fields: dict, years: int = 20) -> np.ndarray:
    """Water leaving each layer in an average year, m, under forest, grass and bare ground, from the two-layer store.
    Bare ground has no roots: it dries from its top layer only, so what leaves that leaves the soil."""
    thin = replace(places, soil_depth=np.minimum(places.soil_depth, TOP_M))
    out = []
    for p, cover in ((places, "off"), (places, "grass"), (thin, "on")):
        e = Engine(p, ["detailed"], ["off"], [cover], top_m=TOP_M)
        climate = {k: fields[k][None] for k in ("tas", "pr", "pet")}
        for _ in range(years):
            m = e.year(climate, keep=True)["months"]
        out.append(np.stack([m["passed"].sum(-1)[0], m["recharge"].sum(-1)[0]], -1))
    return np.stack(out) / 1000


def largest(places: Places) -> tuple[Places, np.ndarray]:
    """Only each place's largest habitat, the one reported, and which it is."""
    big = places.area.argmax(1)
    return replace(places, area=np.eye(places.area.shape[1])[big]), big


def lean(c: Chemistry, what: str | None):
    """Moves one weak constant, in place."""
    from wold.engine.params import EXCHANGE_SD, SOIL_GROUP
    name, _, way = (what or "").partition(" ")
    up = 1 if way == "up" else -1
    if name == "exchange":  # H and Al constants together, one standard deviation
        sd = np.array([[EXCHANGE_SD[SOIL_GROUP[t]] for t in row] for row in c.places.texture])
        c.props[..., 9:11] += up * sd[:, :, None, :]
    elif name == "weathering":
        c.weather *= 2.0**up
    elif name == "co2":
        c.props[..., 0] *= 2.0**up
        c.set_limit()
    elif what == "carbon same at every pH":  # as at pH 5
        c.props[..., 1] -= 5 * c.props[..., 2]
        c.props[..., 2] = 0
    elif name == "carbon":  # dissolved organic carbon, mg/l
        c.props[..., 1] += up * 20
    elif name:
        raise ValueError(what)


LEANS = [None, *(f"{k} {w}" for k in ("exchange", "weathering", "co2", "carbon") for w in ("down", "up")), "carbon same at every pH"]


def carbonate_ages() -> pd.DataFrame:
    """Years for 0.3 m of drainage a year to clear the top 0.2 m, and the depth cleared in 11,000 years."""
    from wold.engine.chemistry import alkalinity, calcite_ph
    from wold.engine.params import ORGANIC
    out = []
    for name, share in (("dune sand 1 %", 0.01), ("dune sand 5 %", 0.05), ("loess 15 %", 0.15), ("till 10 %", 0.10), ("till 30 %", 0.30)):
        for times in (5, 10, 17.5):
            co2 = CHEM["co2_air"][0] * times
            grams = 0.3 * alkalinity(calcite_ph(co2, 9.0), co2, 54.02, 6.67, 2.37, 1.88, *ORGANIC["santore"]) * 50.04
            per_m = share * 1.5e6
            out.append((name, times, grams, 0.2 * per_m / grams, 11000 * grams / per_m))
    return pd.DataFrame(out, columns=["ground", "co2_times_air", "g_m2_a_year", "years_top_20cm", "metres_in_11000_years"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--stores", type=Path, required=True)
    ap.add_argument("--years", type=int, default=6000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    g = pd.concat([garden(x) for x in (0.0, 0.1, 0.2)])
    g.to_csv(a.out / "garden.csv", index=False)
    for x, d in g.groupby("acid"):
        print(f"garden, acid {x}: r = {d.saturation.corr(d.saturation_seen):.2f} base saturation, {d.ph.corr(d.ph_seen):.2f} pH; "
              f"spread {np.ptp(d.saturation):.0f} % against {np.ptp(d.saturation_seen):.0f} %; pH off by {(d.ph - d.ph_seen).mean():+.2f}")

    rows = list(csv.DictReader(open(HERE / "places.csv")))
    places, f = read([a.stores / r["name"] for r in rows], [(r["name"], float(r["x"]), float(r["y"])) for r in rows])
    drain = drainage(places, f)
    places, big = largest(places)
    runs = list(itertools.product(COVERS, RAIN))
    use = np.array([{"grass": 1, "bare": 2}.get(c, 0) for c, _ in runs])
    wet = np.array([r for _, r in runs])
    rocks, covers = list(f["rock"]), list(f["cover"])
    lime = np.array([CARBONATE.get(c, CARBONATE.get(r, 0.0)) for r, c in zip(rocks, covers, strict=True)]) / 100
    rain = f["pr"].sum(-1)[None] / 1000 * wet[:, None]
    water = drain[use] * wet[:, None, None, None]

    def grow(what=None, at=()):
        c = Chemistry(places, rocks, covers, f["tas"].mean(-1), np.array([COVERS[k] for k, _ in runs]), np.repeat(lime[:, None], 2, 1))
        lean(c, what)
        keep, gone = {}, np.full(c.state["carbonate"].shape, np.nan)
        for y in range(1, a.years + 1):
            c.year(rain, water)
            gone[np.isnan(gone) & (c.state["carbonate"] <= 0)] = y
            if y in at:
                keep[y] = (c.ph.copy(), c.base_saturation.copy())
        return c, keep, gone

    t0 = time.perf_counter()
    c, keep, gone = grow(at=(1, 100, 300, 1000, 2000, 4000, a.years))
    print(f"{a.years} years x {len(runs)} runs x {len(rows)} places: {time.perf_counter() - t0:.1f} s; "
          f"bases unaccounted for {np.abs(c.residual()).max():.1e}, solver left over {c.unsolved.max():.1e} eq/m2; most held {np.nanmax(c.base_saturation):.3f} of capacity")
    for j, h in enumerate(big):
        if (water[:, j, h] < STAGNANT).any():
            print(f"{places.names[j]}: too little drainage below the top layer for its pH to mean anything; left blank")
    table = [(places.names[j], places.habitats[h], rocks[j], covers[j], *runs[r], y, float(water[r, j, h, 0]), float(ph[r, j, h, 0]), float(ph[r, j, h, 1]) if water[r, j, h, 1] >= STAGNANT else np.nan,
              float(bs[r, j, h, 0]), gone[r, j, h, 0], gone[r, j, h, 1])
             for y, (ph, bs) in keep.items() for r in range(len(runs)) for j, h in enumerate(big)]
    pd.DataFrame(table, columns=["place", "habitat", "rock", "cover", "litter", "rain", "year", "drainage_m", "ph_top", "ph_sub", "saturation_top",
                                 "carbonate_gone_top", "carbonate_gone_sub"]).to_csv(a.out / "table.csv", index=False)
    carbonate_ages().to_csv(a.out / "carbonate.csv", index=False)

    here = np.arange(len(big))
    trees = [i for i, (k, r) in enumerate(runs) if r == 1.0 and k not in ("grass", "bare")]
    rains = [i for i, (k, _) in enumerate(runs) if k == "beech"]
    weak = []
    for what in LEANS:
        c, *_ = grow(what)
        ph, bs = c.ph[:, here, big, 0], c.base_saturation[:, here, big, 0]
        weak += [(what or "as sourced", places.names[j], ph[rains[1], j], np.ptp(ph[trees, j]), ph[trees[0], j] - ph[trees[-1], j], np.ptp(ph[rains, j]), np.ptp(bs[trees, j]), np.ptp(bs[rains, j]))
                 for j in here]
    weak = pd.DataFrame(weak, columns=["constant", "place", "ph_beech", "ph_litter", "lime_less_pine", "ph_rain", "saturation_litter", "saturation_rain"])
    weak.to_csv(a.out / "weak.csv", index=False)
    print(weak.pivot_table(index="place", columns="constant", values="lime_less_pine", sort=False)[["as sourced", "carbon same at every pH", "carbon down", "carbon up"]].round(2).to_string())
    print(weak.groupby("constant", sort=False).median(numeric_only=True).round(2).to_string())


if __name__ == "__main__":
    main()
