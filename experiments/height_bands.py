"""One mean height for each habitat against height bands within it: what it does to the drought index at the twelve places. No trees.

uv run python experiments/height_bands.py out/e1-water out/bands     (WOLD_RAW_PATH set; Newark and Glen Affric with their context)

Each habitat's 50 m pixels are sorted by height over the water and split into bands of equal area, each with its mean height.
Soil, weather and the cell's one water table stay as they are. The riverbank keeps one height. Storage from British measurements,
76 recorded years, two layers, the river under its bank.

Fixed before the first run:
- the bar: a habitat (2 % of the cell or more) is "moved" if bands change its area-years too dry for oak and ash (index 0.75 or less)
  or for alder (0.92 or less) by 5 points or more;
- expected: low ground at Newark, the fen and the coast is moved, towards drier. Slopes are not: their water is out of reach of every band.
- 3 bands are enough if they come within 2 points of 20."""

import csv
import sys
from pathlib import Path

import numpy as np
from cut_off import CONTEXT
from holds import sourced
from pyproj import Transformer

from wold import habitat
from wold.cut import Box, Rules, _pixel_grid, _pixels, climate_fields, plan_sources
from wold.engine import Engine, Places, Record, Weather
from wold.engine.site import read
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.records import terraclimate
from wold.store import load_manifest

NUMBERS = (1, 3, 20)


def pixels(raw, root, name, x, y, bounds=None, heights=None):
    """Height and area by habitat of the 50 m pixels in the cell at (x, y), cut as its store was, or in a smaller box of it."""
    m = load_manifest(root / name, "open")
    g = Grid(m["crs"], m["res"], *(bounds or m["bounds"]))
    _, plan = plan_sources(g, m["region"], None)
    raw.reach = g
    clim, _ = climate_fields(raw, g, plan)
    fine, f, halo = _pixel_grid(g, "os_terrain50")
    runoff = np.pad(habitat.runoff(clim["pr"], clim["pet"]), halo, mode="edge")
    context = Grid(g.crs, 1000, *CONTEXT[name]) if name in CONTEXT else None
    rules = Rules(m["water"], m["floodplain"], heights or m["heights"], m.get("follow", "terrain"), m.get("beds", "pixel"))
    px, *_ = _pixels(raw, Box(g, fine, f, halo, plan, "os_terrain50", runoff), rules, context)
    r, c = int((g.ymax - y) // g.res) * f, int((x - g.xmin) // g.res) * f
    s = slice(r, r + f), slice(c, c + f)
    rest = (1 - px.water - px.bank)[s].ravel()
    return px.height[s].ravel(), rest, px.kind[s].ravel()


def bands(h, a, n):
    """Mean height of `n` bands of equal area; a pixel on an edge is shared."""
    o = np.argsort(h, kind="stable")
    h, a = h[o], a[o]
    edge = np.r_[0, np.cumsum(a)]
    volume = np.r_[0, np.cumsum(a * h)]
    return np.diff(np.interp(np.linspace(0, edge[-1], n + 1), edge, volume)) / (edge[-1] / n)


def main():
    stores, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    raw = Raw.default(download=False)
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in csv.DictReader((Path(__file__).parent / "places.csv").open())]
    p, f = read([(Path("out/e1-river") if q[0] in CONTEXT else stores) / q[0] for q in points], points)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    years = len(record.years)
    w = Weather(f["tas"], f["pr"], f["pet"], record, np.arange(years)[None], np.zeros(1, int), ["simple"])
    J, H = p.area.shape
    held = {}
    for j, q in enumerate(points):
        saved = out / f"{q[0]}.npz"
        if not saved.exists():
            h, a, k = pixels(raw, Path("out/e1-river") if q[0] in CONTEXT else stores, *q)
            np.savez(saved, h=h, a=a, k=k)
        held[j] = np.load(saved)
    bank = p.habitats.index("riverbank")
    got = {}
    for n in NUMBERS:
        height = np.repeat(p.height[..., None], n, -1)
        for j in range(J):
            for k in range(H):
                mine = held[j]["k"] == k
                if k != bank and p.area[j, k] > 0 and held[j]["a"][mine].sum() > 0:
                    height[j, k] = bands(held[j]["h"][mine], held[j]["a"][mine], n)
        off = np.abs(height.mean(-1) - p.height)[p.area > 0].max()
        assert off < 0.02, f"bands do not average to the store's height: {off}"

        def wide(v):
            return np.repeat(v, n, 1)  # noqa: B023

        q = Places(p.names, [h for h in p.habitats for _ in range(n)], wide(p.area) / n, wide(p.soil_depth), height.reshape(J, -1), wide(p.wetness), wide(p.texture))
        e = Engine(q, ["detailed"], ["river"], ["off"])
        for j in range(J):
            top, sub = sourced(p, f, j)
            e.cap_top[j], e.cap[j] = np.repeat(top, n), np.repeat(top + sub, n)
        e.state["soil"][0], e.state["subsoil"][0] = e.cap_top, e.cap - e.cap_top
        e.start = e.stored()
        done = [e.year(w.year(y)) for y in range(years)]
        assert np.abs(e.residual()).max() < 1e-6
        ix, wet = (np.stack([d[k][0] for d in done]).reshape(years, J, H, n) for k in ("index", "wetness"))
        got[n] = {"height": height, "oak": (ix <= 0.75).mean(0), "alder": (ix <= 0.92).mean(0), "wet": wet.mean(0), "index": ix.mean(0)}
    print("Share of area-years too dry, one height -> 3 bands -> 20 bands; * marks a habitat moved by 5 points or more")
    print(f"{'place':14s}{'habitat':13s}{'area':>5s}  {'height: mean (5 to 95 % of area)':33s}{'oak, ash stop':>20s}{'alder stops':>22s}{'mean index':>20s}{'roots in water':>20s}")
    rows, far = [], 0.0
    for j in range(J):
        for k in range(H):
            if p.area[j, k] < 0.02 or k == bank:
                continue
            v = {m: [got[n][m][j, k].mean() for n in NUMBERS] for m in ("oak", "alder", "wet", "index")}
            h = got[20]["height"][j, k]
            moved = any(abs(v[m][2] - v[m][0]) >= 0.05 for m in ("oak", "alder"))
            far = max(far, *(abs(v[m][2] - v[m][1]) for m in ("oak", "alder")))
            say = lambda x, f: " -> ".join(format(i, f) for i in x)  # noqa: E731
            print(f"{p.names[j]:14s}{p.habitats[k]:13s}{p.area[j, k]:5.2f}  {f'{p.height[j, k]:.2f} ({h[1]:.2f} to {h[-2]:.2f})':33s}{say(v['oak'], '.0%'):>20s}{say(v['alder'], '.0%'):>22s}"
                  f"{say(v['index'], '.2f'):>20s}{say(v['wet'], '.2f'):>20s}{' *' if moved else ''}")
            rows.append({"place": p.names[j], "habitat": p.habitats[k], "area": p.area[j, k], "height": p.height[j, k], "moved": moved}
                        | {f"{m}_{n}": v[m][i] for m in v for i, n in enumerate(NUMBERS)})
    print(f"\n3 bands against 20: at most {far:.1%} apart")
    for j in range(J):
        a = p.area[j]
        print(f"{p.names[j]:14s} whole cell: oak {' -> '.join(f'{(got[n]['oak'][j].mean(-1) * a).sum():.1%}' for n in NUMBERS)} | alder "
              f"{' -> '.join(f'{(got[n]['alder'][j].mean(-1) * a).sum():.1%}' for n in NUMBERS)} | driest twentieth of each habitat, oak "
              f"{(got[20]['oak'][j][:, -1] * a).sum():.0%}")
    with (out / "bands.csv").open("w", newline="") as fh:
        o = csv.DictWriter(fh, rows[0])
        o.writeheader()
        o.writerows(rows)


if __name__ == "__main__":
    main()
