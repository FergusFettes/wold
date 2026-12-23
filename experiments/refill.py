"""What a floodplain lacks in autumn, and what rain and the hill beside it have to give by spring (refill.yaml).

uv run python experiments/refill.py STORE     WOLD_RAW_PATH set"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.core import FLUXES
from wold.engine.site import read
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.climate import sunny
from wold.sources.records import haduk_rain, terraclimate

WHERE = ("fen", "fen_swaton", "bure", "fp_chalk", "fp_sand", "fp_clay")
SETTLE = 5
np.set_printoptions(linewidth=200, suppress=True)


def main(store: str) -> None:
    raw = Raw.default(download=False)
    spots = {r["name"]: (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(Path(__file__).with_name("places.csv"))) if r["name"] in WHERE}
    print("mm over the floodplain, October to March: middle year, and the year of ten with least rain left over")
    for name, (x, y) in spots.items():
        p, g = read([store], [(name, x, y)])
        s, rain = terraclimate(raw, *Transformer.from_crs(27700, 4326, always_xy=True).transform(x, y)), haduk_rain(raw, x, y)
        both = np.intersect1d(s["years"], rain["years"])
        rec = Record.of([{k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]}])
        e0, n0 = x // 1000 * 1000, y // 1000 * 1000
        pet = sunny(raw, Grid("EPSG:27700", 1000.0, e0, n0, e0 + 1000, n0 + 1000), np.array([[float(g["elevation"][0])]]))[0]
        w, h = Weather(g["tas"], g["pr"], pet, rec, np.arange(len(rec.years))[None], np.zeros(1, int), ["simple"]), p.habitats.index("floodplain")
        fen = "fen" in name
        e = Engine(p, ["simple"], ["limited"], ["grass"], fen=fen, held_floodplain=True)
        off = np.ones(len(p.habitats), bool)
        off[[i for i, k in enumerate(p.habitats) if k in ("water", "riverbank", "floodplain")]] = False
        hill = Engine(replace(p, area=np.where(off, p.area, 0.0)), ["simple"], ["off"], ["off"], cover="grass", fen=False, held_floodplain=False)
        a, own = p.area[0, h], p.area[0, off].sum()
        cap = e.cap.reshape(-1, len(p.habitats))[0, h] + 1000 * (e._held_yield * e._base).reshape(-1, len(p.habitats))[0, h]
        full, left, sent, depth = [], [], [], []
        for i in range(-SETTLE, len(rec.years)):
            c = w.year(max(i, i % SETTLE))
            e.accept(np.zeros(e.seen.shape))
            o, before, b = e.year(c, keep=True), hill.books[0, 0].copy(), []
            for m in range(12):
                hill.month(*(c[k][..., m] for k in ("tas", "pr", "pet")))
                b.append(hill.books[0, 0, FLUXES.index("stream")])
            if i >= 0:
                k = o["months"]
                full.append((k["soil"] + k["subsoil"] + k["held"])[0, 0, h])
                left.append(c["pr"][0, 0] - k["evap"][0, 0, h])
                sent.append(np.diff(np.r_[before[FLUXES.index("stream")], b]))
                depth.append(o["water_depth"][0, 0, h])
        full, left, sent, depth = map(np.array, (full, left, sent, depth))
        lacks = np.maximum(cap - full[:-1, 8], 0)
        winter = lambda v: v[:-1, 9:].sum(1) + v[1:, :3].sum(1)  # noqa: E731
        r, u = winter(left), winter(sent) / max(a, 1e-6)
        fall = float((p.slope[0, off] * p.area[0, off]).sum() / own) if own > 0 else 0.0
        carried = 0.156 * 1.5 * fall * 2 * 1000 / max(a * 1e6, 1) * 1000 * 182  # both sides of a kilometre of valley
        dry = np.argsort(r)[len(r) // 10]
        say = lambda v: f"{np.median(v):5.0f} {v[dry]:5.0f}"  # noqa: E731
        end, kept = depth[1:, 2], winter(np.diff(np.r_[full[:1, :1], full.ravel()[:, None]], axis=0).reshape(full.shape))
        print(f"  {name:11s} plain {a:4.0%}, hill {own:4.0%} at {fall:.3f} | lacks {say(lacks)} | rain left {say(r)} | store gains {say(kept)} | hill sends {say(u)} | silt carries {carried:4.0f} | depth end of March {np.median(end):.2f} {end[dry]:.2f} m, over 0.3 m in {np.mean(end > 0.3):.0%} of years")


if __name__ == "__main__":
    main(sys.argv[1])
