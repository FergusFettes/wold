"""How much water squares take from streams that the river below never misses (lent_water.yaml).

uv run python experiments/lent_water.py STORE NATION LINES [limited|simple]     WOLD_RAW_PATH set; simple is the water table of exchange.MapGround"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyproj import Transformer

from wold.engine import Engine, Record, Weather
from wold.engine.core import FLUXES, STEPS
from wold.engine.site import read_cells
from wold.engine.stream import limits
from wold.grid import YEAR_S
from wold.sources import Raw
from wold.sources.records import haduk_rain, terraclimate
from wold.store import fetch

BOXES = {"Fens": (520000, 270000), "Norfolk": (590000, 300000), "Thames clays": (440000, 190000), "mid Wales": (270000, 250000), "Highlands": (220000, 780000), "the tile": (320000, 540000)}
YEARS_OF = {"the tile": (315500, 612500)}  # good and bad years from Carrifran, whose record is on disk
SPAN, SETTLE, SUMMER = 50_000, 5, slice(5, 9)


def box(job):
    name, (x, y), table, store, nation, lines = job
    raw, bounds = Raw.default(), (x, y, x + SPAN, y + SPAN)
    at = YEARS_OF.get(name, (x + SPAN / 2 + 500, y + SPAN / 2 + 500))
    s, rain = terraclimate(raw, *Transformer.from_crs(27700, 4326, always_xy=True).transform(*at)), haduk_rain(raw, *at)
    both = np.intersect1d(np.arange(1981, 2026), np.intersect1d(s["years"], rain["years"]))
    one = {k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], both)]}
    rows, columns = (v.ravel() for v in np.indices((SPAN // 1000, SPAN // 1000)))
    f = fetch(bounds, "open", store).fields
    ok = (f["site_fraction[class]"][..., 1:].sum(-1) > 0.3) & np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1)
    k = np.flatnonzero(ok.ravel())
    p, g = read_cells(store, bounds, rows[k], columns[k])
    t = limits(p, bounds, 1000, rows[k], columns[k], Record.of([one]), Path(lines), Path(nation), raw)
    e = Engine(replace(p, near=t.near), ["simple"], [table], ["off"], steps=STEPS | {"simple": 4}, level="mean")
    n = len(both)
    w = Weather(g["tas"], g["pr"], g["pet"], Record.of([one] * len(k)), np.arange(n)[None], np.zeros(1, int), ["simple"])
    took, gave, at = np.zeros((n, 12)), np.zeros((n, 12)), FLUXES.index("stream")
    for i in range(-SETTLE, n):
        j, c = max(i, 0), w.year(max(i, 0))
        for m in range(12):
            was = e.books[0, :, at].copy()
            e.month(c["tas"][..., m], c["pr"][..., m], c["pet"][..., m], flow=t.flow[j][t.index][None, :, m])
            net = e.books[0, :, at] - was
            if i >= 0:
                took[i, m], gave[i, m] = -net[net < 0].sum() / len(k), net[net > 0].sum() / len(k)
    assert np.abs(e.residual()).max() < 1e-6
    dry = np.argsort(gave[:, SUMMER].sum(1) - took[:, SUMMER].sum(1))[: n // 5]
    share = lambda a, b: a.sum() / b.sum()  # noqa: E731
    river = t.flow[:, t.flow.mean((0, 2)).argmax()] * 1000 / YEAR_S * 12  # m3/s, the largest in the box
    lent = took * len(k) * 1000 / YEAR_S * 12
    return (f"{name:13s} {len(k):5d} squares, {n} years: runoff {gave.sum(1).mean():5.0f} mm, taken {took.sum(1).mean():5.1f} mm, {share(took, gave):5.1%} of it; June to September "
            f"{gave[:, SUMMER].sum(1).mean():5.1f} and {took[:, SUMMER].sum(1).mean():5.1f} mm, {share(took[:, SUMMER], gave[:, SUMMER]):5.0%}; driest fifth of summers {share(took[dry][:, SUMMER], gave[dry][:, SUMMER]):5.0%}; "
            f"taken in summer {lent[:, SUMMER].mean():.2f} m3/s where the largest river carries {river[:, SUMMER].mean():.1f}, and {lent[dry][:, SUMMER].mean():.2f} of {river[dry][:, SUMMER].mean():.1f} in the driest fifth")


def main(store: str, nation: str, lines: str, table: str = "limited") -> None:
    with ProcessPoolExecutor(2) as pool:
        for line in pool.map(box, [(n, at, table, store, nation, lines) for n, at in BOXES.items()]):
            print(line, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
