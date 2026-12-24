"""Floodplains whose floor is open to the ground water below, at building sites already read (gravel_floor.yaml).

uv run python experiments/gravel_floor.py STORE LINES     WOLD_RAW_PATH set; LINES from python -m wold.rivers"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import stream
from pyproj import Transformer

from wold import rivers
from wold.engine import Engine, Record, Weather
from wold.engine.params import TEXTURES
from wold.engine.site import read
from wold.engine.stream import lag, under_plain
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.climate import sunny
from wold.sources.records import haduk_rain, terraclimate

SETTLE = 5
SUMMER, WINTER = [5, 6, 7, 8], [0, 1, 11]
SITES = {  # place, permeable below by the map, what was measured
    "hunworth": ((606357, 336026), True, "June to September 2007, 2008, 2009: 0.10 0.33 0.57; lowest October 2009, 0.73; December to February 0.04 to 0.10"),
    "boxford": ((442879, 172000), True, "summer 0.18, winter 0.11"),
    "wicken": ((555500, 270500), False, "summer 0.48 and 0.33, winter 0.11 and 0.12, lowest 0.66 and 0.40"),
}


def main(store: str, lines: str) -> None:
    stream.NATION, raw, net = Path(store), Raw.default(), rivers.Network.load(lines)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    row, col = np.divmod(net.cell, net.shape[1])
    for name, ((x, y), open_, seen) in SITES.items():
        p, g = read([store], [(name, x, y)])
        s, rain = terraclimate(raw, *to.transform(x, y)), haduk_rain(raw, x, y)
        both = np.intersect1d(s["years"], rain["years"])
        rec = Record.of([{k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]}])
        e0, n0 = x // 1000 * 1000, y // 1000 * 1000
        pet = sunny(raw, Grid("EPSG:27700", 1000.0, e0, n0, e0 + 1000, n0 + 1000), np.array([[float(g["elevation"][0])]]))[0]
        here = np.flatnonzero((row // 20 == int((net.bounds[3] - y) // 1000)) & (col // 20 == int(x // 1000)))
        at = here[net.mean[here].argmax()]
        mean, deep = float(net.mean[at]), float(rivers.depth(net.mean[at], net.mean[at], net.slope[at]))
        h, n, years = p.habitats.index("floodplain"), len(rec.years), np.asarray(rec.years)
        half = 500 * p.area[0, h]
        flow = stream.runoff(Path(store), name, rec, 0)[:-1, None]
        print(f"\n{name}: {g['rock'][0]}, floodplain {p.area[0, h]:.0%}, fen {bool(p.fen[0])}, river {mean:.2f} m3/s, {deep:.2f} m deep at mean flow; the map puts the plain {p.height[0, h]:.2f} m over it\n  measured: {seen}")
        k = TEXTURES[str(p.texture[0, h])][2]
        cases = {"shut, as now": (0, 300)} | ({"open": (k, 300), "open, tight silt": (10, 300), "open, thin gravel": (k, 100), "open, thick gravel": (k, 1000)} if open_ else {"the rule: clay below, shut": (0, 300)})
        for title, (through, t) in cases.items():
            q = np.zeros(p.area.shape)
            q[0, h] = through
            e, out = Engine(replace(p, through=q if through else None), ["simple"], ["limited"], ["grass"], fen=True, held_floodplain=True), []
            w = Weather(g["tas"], g["pr"], pet, rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
            head = under_plain(flow, [deep], lag(half, transmits=t))
            for i in range(-SETTLE, n):
                e.accept(np.zeros(e.seen.shape))
                j = max(i, i % SETTLE)
                out.append(e.year(w.year(j) | {"head": head[None, j]})["water_depth"][0, 0, h])
            assert np.abs(e.residual()).max() < 1e-6
            d = np.array(out[SETTLE:])
            say = f"  {title:28s} usual summer {np.median(d[:, SUMMER].mean(1)):.2f}, winter {np.median(d[:, WINTER].mean(1)):.2f}, lowest {np.median(d.max(1)):.2f}"
            if through:
                say += f"; head below, summer {np.median(head[:, 0, SUMMER]):.2f}, winter {np.median(head[:, 0, WINTER]):.2f}, late by {lag(half, transmits=t):.0f} days"
            if name == "hunworth":
                a = {v: d[years == v][0] for v in (2007, 2008, 2009, 2010)}
                say += "; summers 2007 to 2009 " + " ".join(f"{a[v][SUMMER].mean():.2f}" for v in (2007, 2008, 2009)) + f", October 2009 {a[2009][9]:.2f}, winters " + " ".join(f"{np.mean([a[v][11], *a[v + 1][:2]]):.2f}" for v in (2007, 2008, 2009))
            if name == "boxford":
                on = (years >= 2012) & (years <= 2014)
                say += f"; 2012 to 2014 summer {d[on][:, SUMMER].mean():.2f}, winter {d[on][:, WINTER].mean():.2f}"
            print(say)


if __name__ == "__main__":
    main(*sys.argv[1:])
