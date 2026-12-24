"""Water lent by rivers to cells of 1 km, 100 m and 50 m cut from the same maps, over recorded years (cell_rivers.yaml). A cell draws on the largest natural river in its square kilometre.

uv run python experiments/cell_rivers.py FOLDER NATION LINES NAMES [SIZES [TABLE [ARM]]]     the last arm works fine cells by the square; TABLE limited, or lent as in joined runs; WOLD_RAW_PATH set; FOLDER holds NAME-1000m and so on; a minute a box"""

import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.core import FLUXES
from wold.engine.site import read_cells
from wold.engine.squares import squares
from wold.engine.stream import limits
from wold.sources import Raw
from wold.sources.records import haduk_rain, terraclimate
from wold.store import fetch, load_manifest

YEARS_OF = {"lakes": (315500, 612500), "rannoch": (245500, 805500), "breckland": (615500, 325500), "humber": (545500, 295500)}  # places whose record is on disk
FIRST, SETTLE, SUMMER, WET_M = 2003, 5, slice(5, 9), 0.3


def years(name, raw):
    at = YEARS_OF[name]
    s, rain = terraclimate(raw, *Transformer.from_crs(27700, 4326, always_xy=True).transform(*at)), haduk_rain(raw, *at)
    both = np.intersect1d(np.arange(FIRST, 2026), np.intersect1d(s["years"], rain["years"]))
    return {k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]}


def run(p, g, land, t, one, table):
    """Per year and month: evaporation, water lent and shed, mm over the land; and each habitat's water table by place."""
    n = len(one["years"])
    e = Engine(replace(p, near=t.near if table == "limited" else None), ["simple"], [table], ["off"], cover="grass", bog=False, steps={"simple": 4}, level="mean")
    w = Weather(g["tas"], g["pr"], g["pet"], Record.of([one] * len(p.names)), np.arange(n)[None], np.zeros(1, int), ["simple"])
    flux, deep, by, start = np.zeros((n, 12, 3)), np.zeros((n, *p.area.shape)), land / land.sum(), time.time()
    dry, gone = [FLUXES.index(k) for k in ("intercepted", "evaporated")], FLUXES.index("stream")
    for i in range(-SETTLE, n):
        j, c = max(i, 0), w.year(max(i, 0))
        for m in range(12):
            was = e.books[0].copy()
            out = e.month(c["tas"][..., m], c["pr"][..., m], c["pet"][..., m], flow=t.flow[j][t.index][None, :, m])
            if i >= 0:
                d = e.books[0] - was
                flux[i, m] = (d[:, dry].sum(1) * by).sum(), (np.maximum(-d[:, gone], 0) * by).sum(), (np.maximum(d[:, gone], 0) * by).sum()
                if SUMMER.start <= m < SUMMER.stop:
                    deep[i] += np.nan_to_num(out["deep"][0]) / (SUMMER.stop - SUMMER.start)
    return flux, deep, (time.time() - start) / (n + SETTLE)


def main(folder, nation, lines, names, sizes="1000,100,50", table="limited", only=""):
    raw = Raw.default(download=False)
    for name in names.split(","):
        one, high = years(name, raw), {}
        for res in map(int, sizes.split(",")):
            store = Path(folder) / f"{name}-{res}m"
            m = load_manifest(store, "open")
            box, f = m["bounds"], fetch(m["bounds"], "open", store).fields
            share, soil = f["site_fraction[class]"], [not c["treeless"] for c in m["classes"]]
            r, c = np.nonzero((share[..., soil].sum(-1) > 0) & np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["pet"].sum(-1)))
            p, g = read_cells(store, box, r, c)
            land = share[r, c][:, soil].sum(-1)
            t = limits(p, box, res, r, c, Record.of([one]), Path(lines), Path(nation), raw)
            low = {h: p.area[:, p.habitats.index(h)] * land for h in ("floodplain", "valley_floor")}
            mean = lambda v, w: float((v * w).sum() / w.sum()) if w.sum() > 0 else float("nan")  # noqa: E731
            stands = {h: mean(p.height[:, p.habitats.index(h)], w) for h, w in low.items()}
            high = high or stands
            arms = {"as cut": p}
            if res < 1000:
                x = p.height.copy()
                for h in low:
                    if stands[h] > 0:
                        x[:, p.habitats.index(h)] *= high[h] / stands[h]
                arms["heights of 1 km"] = replace(p, height=x)
                s = squares(p, land, box, res, r, c)
                arms["by the square"] = s.places
            for arm, q in arms.items():
                if res < 1000 and only not in arm:
                    continue
                if arm == "by the square":
                    air = {k: s.climate(g[k]) for k in ("tas", "pr", "pet")}
                    of = limits(q, s.bounds, 1000, s.rows, s.columns, Record.of([one]), Path(lines), Path(nation), raw)
                    flux, deep, took = run(q, air, np.bincount(s.of, land), of, one, table)
                else:
                    flux, deep, took = run(q, g, land, t, one, table)
                thirsty = np.argsort(flux[:, SUMMER, 1].sum(1) - flux[:, SUMMER, 2].sum(1))[-max(len(flux) // 5, 1) :]
                if arm == "by the square":
                    deep = np.nan_to_num(s.lay(deep[None].transpose(0, 2, 3, 1))[0].transpose(2, 0, 1))
                line = [f"{name:10s}{res:5d} m, {arm:16s}{len(r):6,d} cells: evaporated {flux[..., 0].sum(1).mean():.0f}, lent in summer {flux[:, SUMMER, 1].sum(1).mean():.1f}, shed {(flux[..., 2] - flux[..., 1]).sum(1).mean():.0f} mm"]
                for h, w in low.items():
                    d = deep[:, :, p.habitats.index(h)]
                    line.append(f"{h} {w.sum() / land.sum():.1%}, fed {mean(t.near, w):.2f}, over its river {high[h] if arm == 'heights of 1 km' else stands[h]:.2f} m, water {mean(d.mean(0), w):.2f} m down in summer, {mean(d[thirsty].mean(0), w):.2f} in the driest fifth, wet on {mean(d.mean(0) < WET_M, w):.0%}")
                print("; ".join(line) + f"; {took:.3f} s a year, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB at most", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
