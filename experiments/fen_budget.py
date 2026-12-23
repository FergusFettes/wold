"""The fen's water, month by month: what comes, what goes and where the store is, at Wicken by the fen rule under open grass (fen_budget.yaml).

uv run python experiments/fen_budget.py STORE     WOLD_RAW_PATH set"""

import sys

import numpy as np
from pyproj import Transformer
from wicken import CELL, SETTLE

from wold.engine import Engine, Record, Weather
from wold.engine.site import read
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.climate import sunny
from wold.sources.records import haduk_rain, terraclimate


def ground(raw, store):
    p, g = read([store], [("fen", *CELL)])
    s = terraclimate(raw, *Transformer.from_crs(27700, 4326, always_xy=True).transform(*CELL))
    rain = haduk_rain(raw, *CELL)
    both = np.intersect1d(s["years"], rain["years"])
    rec = Record.of([{k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]}])
    x, y = (v // 1000 * 1000 for v in CELL)
    new = sunny(raw, Grid("EPSG:27700", 1000.0, x, y, x + 1000, y + 1000), np.array([[float(g["elevation"][0])]]))[0]
    return p, g, rec, new


def run(p, g, rec, pet, soil="simple", **rule):
    n, h = len(rec.years), p.habitats.index("floodplain")
    w = Weather(g["tas"], g["pr"], pet, rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
    e, out = Engine(p, [soil], ["limited"], ["grass"], fen=True, held_floodplain=True, **rule), []
    for q in range(-SETTLE, n):
        c = w.year(max(q, q % SETTLE))
        e.accept(np.zeros(e.seen.shape))
        o = e.year(c, keep=True)
        m = {k: o["months"][k][0, 0, h] for k in ("evap", "want", "soil", "subsoil", "held", "risen", "recharge")} | {"rain": c["pr"][0, 0], "pet": c["pet"][0, 0], "depth": o["water_depth"][0, 0, h]}
        out.append(m)
    return e, h, {k: np.array([o[k] for o in out[SETTLE:]]) for k in out[0]}


def main(store: str) -> None:
    raw = Raw.default(download=False)
    p, g, rec, new = ground(raw, store)
    np.set_printoptions(linewidth=200, suppress=True)
    for title, pet in {"warmth": g["pet"], "sun": new}.items():
        e, h, v = run(p, g, rec, pet)
        cap, base, sy = e.cap.reshape(-1, len(p.habitats))[0, h], e._base.reshape(-1, len(p.habitats))[0, h], e._held_yield.reshape(-1, len(p.habitats))[0, h]
        whole = v["soil"] + v["held"]
        step = np.diff(np.r_[whole[0, :1], whole.ravel()]).reshape(whole.shape)
        spill = v["rain"] + e.fen_supply_mm - v["evap"] - step  # what is fed is less when full, so spill is at most this
        print(f"{title}: soil holds {cap:.0f} mm in {p.soil_depth[0, h]:.2f} m, floor at {base:.2f} m, yield {sy:.2f}; mean of {len(rec.years)} years, mm, January first")
        for k, a in {"rain": v["rain"], "asked": v["pet"], "grass drinks": v["evap"], "rain less drink": v["rain"] - v["evap"], "store's change": step, "fed and not spilt": step - v["rain"] + v["evap"], "soil lacks": cap - v["soil"], "water below lacks": 1000 * sy * base - v["held"]}.items():
            print(f"  {k:20s} {a.mean(0).round(0).astype(int)}  year {a.mean(0).sum():.0f}")
        print(f"  {'depth, m':20s} {v['depth'].mean(0).round(2)};  spills at most {np.maximum(spill, 0).sum(1).mean():.0f} mm a year; years filled to 0.1 m in any month {np.mean(v['depth'].min(1) < 0.1):.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
