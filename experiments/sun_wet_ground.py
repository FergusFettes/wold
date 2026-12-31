"""Does evaporation by the sun, in place of warmth, make wold's floodplains and fens fit worse? (sun_wet_ground.yaml). Open and spent places only. WOLD_RAW_PATH set.

uv run python experiments/sun_wet_ground.py sites STORE RIPARIAN_ZIP            five floodplains, dry tubes one-sided
uv run python experiments/sun_wet_ground.py gate STORE KINDS.npy LANDIS_FOLDER  the country's floodplain
uv run python experiments/sun_wet_ground.py fen STORE                           Wicken; every part under a minute"""

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaporation_again import both  # noqa: E402

from wold.engine import Engine, Record, Weather  # noqa: E402
from wold.engine.core import STEPS  # noqa: E402
from wold.engine.site import read  # noqa: E402
from wold.sources import Raw  # noqa: E402
from wold.sources.records import haduk_rain, terraclimate  # noqa: E402

WAYS = {"as the release": ("simple", 4), "as scored before": ("detailed", 20)}  # soil, water steps a month


def sites(store, tubes_zip):
    from dry_tubes import BOXFORD, SUMMER, WINTER, miss, season, tell, together, tubes
    from silt_water import SITES

    from wold.store import fetch

    raw = Raw.default(download=False)
    pet, sets, grown = both(store, raw), tubes(tubes_zip), {}
    for name, ((x0, y0, x1, y1), high, at, (first, last), _) in SITES.items():
        f = fetch([x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000], "open", store).fields
        r, c = np.nonzero((high is None) | ((np.abs(f["elevation"] - (high or 0)) <= 15) & (np.nan_to_num(f["site_fraction[class]"][..., 2]) > 0.05)))
        p, g = read([store] * len(r), [(f"{i}_{j}", (x0 + j) * 1000 + 500, (y1 - i) * 1000 - 500) for i, j in zip(r, c, strict=True)])
        w = terraclimate(raw, *at)
        on = (w["years"] >= first) & (w["years"] <= last)
        rec = Record.of([{k: v[on] for k, v in w.items() if isinstance(v, np.ndarray) and len(v) == len(on)}])
        n, h = len(rec.years), p.habitats.index("floodplain")
        seen = [BOXFORD[q] if name == "Boxford" else together([season(t, (SUMMER, WINTER)[q]) for t in sets[name]]) for q in (0, 1)]
        asked = {k: v[1230 - y1 + r, x0 + c] for k, v in pet.items()}
        if not np.allclose(asked["warmth"], g["pet"]):
            raise ValueError("the squares are not those of the grid")
        print(f"{name}, {len(r)} squares. measured summer {tell(seen[0])}, winter {tell(seen[1])}; asked, mm a year, warmth {asked['warmth'].sum(1).mean():.0f}, sun {asked['sun'].sum(1).mean():.0f}")
        for way, (soil, steps) in WAYS.items():
            out = {}
            for by, e_pet in asked.items():
                weather = Weather(g["tas"], g["pr"], e_pet, rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
                e = Engine(p, [soil], ["simple"], ["off"], cover="grass", bog=False, steps=STEPS | {soil: steps})
                years = [e.year(weather.year(y))["water_depth"][0, :, h] for y in range(n)][-3 if name == "Boxford" else -2 :]
                if np.abs(e.residual()).max() > 1e-7:
                    raise ValueError("the books do not balance")
                d = np.stack(years)  # years, squares, months
                out[by] = [float(np.median([np.median(d[:, k][:, [m - 1 for m in q]]) for k in range(d.shape[1])])) for q in (SUMMER, WINTER)]
            for q, what in enumerate(("summer", "winter")):
                a, b = (miss(out[by][q], seen[q]) for by in ("warmth", "sun"))
                grown[way, name, what] = b - a
                print(f"   {way:17s}{what}: {out['warmth'][q]:.2f} to {out['sun'][q]:.2f} m; miss {a:.2f} to {b:.2f}{'  GROWS BY OVER 0.05' if b - a > 0.05 else ''}")
    for way in WAYS:
        v = [x for k, x in grown.items() if k[0] == way]
        print(f"{way}: miss grows by {np.mean(v):+.3f} m in the mean of ten, most {max(v):+.2f}, least {min(v):+.2f}")


def gate(store, kinds, landis):
    from plain_gate import engine, ground, show

    g, pet = ground(store, kinds, landis), both(store, Raw.default(download=False))
    r, c = g.at.T
    out = {}
    for by, v in pet.items():
        out[by] = engine()(g.places, g.fields | {"pet": v[r, c]})
        show(g, by, out[by])
    for what, months in (("June to August", [5, 6, 7]), ("December to March", [11, 0, 1, 2])):
        d = {k: v[:, months].mean(1) for k, v in out.items()}
        for title, on in (("under 650 mm", g.rain < 650), ("650 to 800", (g.rain >= 650) & (g.rain < 800)), ("over 800", g.rain >= 800)):
            k = on & (g.km2 > 0)
            far = d["sun"][k] - d["warmth"][k]
            order = np.argsort(far)
            q = np.searchsorted(np.cumsum(g.km2[k][order]) / g.km2[k].sum(), [0.1, 0.5, 0.9])
            wet = [100 * np.average(d[by][k] < 0.5, weights=g.km2[k]) for by in d]
            print(f"  {what}, {title}: sun less warmth, m, a tenth, middle, nine tenths {np.round(far[order][q], 2)}; within 0.5 m {wet[0]:.0f} to {wet[1]:.0f} %")


def fen(store):
    from pyproj import Transformer
    from wicken import CELL, SETTLE

    raw = Raw.default(download=False)
    p, g = read([store], [("fen", *CELL)])
    s, rain = terraclimate(raw, *Transformer.from_crs(27700, 4326, always_xy=True).transform(*CELL)), haduk_rain(raw, *CELL)
    years = np.intersect1d(s["years"], rain["years"])
    rec = Record.of([{k: v[np.isin(s["years"], years)] for k, v in s.items()} | {"pr": rain["pr"][np.isin(rain["years"], years)]}])
    pet = {k: v[1229 - CELL[1] // 1000, CELL[0] // 1000][None] for k, v in both(store, raw).items()}
    n, h, at = len(years), p.habitats.index("floodplain"), int(np.flatnonzero(years == 2010)[0])
    measured = {"the wells' year": (0.48, 0.11), "the usual year, Godwin's": (0.33, 0.12)}
    for steps in (4, 1):
        got = {}
        for by, v in pet.items():
            w = Weather(g["tas"], g["pr"], v, rec, np.arange(n)[None], np.zeros(1, int), ["simple"])
            e, out = Engine(p, ["simple"], ["limited"], ["grass"], fen=True, held_floodplain=True, steps=STEPS | {"simple": steps}), []
            for q in range(-SETTLE, n):
                e.accept(np.zeros(e.seen.shape))
                out.append(e.year(w.year(max(q, q % SETTLE)))["water_depth"][0, 0, h])
            d = np.array(out[SETTLE:])
            one = np.r_[d[at, 3:], d[at + 1, :3]]  # April first
            got[by] = {"the wells' year": (one[2:5].mean(), one[8:11].mean()), "the usual year, Godwin's": (np.median(d[:, 5:8].mean(1)), np.median(d[:, [0, 1, 11]].mean(1)))}
        for what, seen in measured.items():
            for q, title in enumerate(("June to August", "December to February")):
                a, b = (abs(got[by][what][q] - seen[q]) for by in pet)
                print(f"Wicken, {steps} steps a month, {what}, {title}: measured {seen[q]:.2f}; {got['warmth'][what][q]:.2f} to {got['sun'][what][q]:.2f}; miss {a:.2f} to {b:.2f}{'  GROWS BY OVER 0.05' if b - a > 0.05 else ''}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"sites": sites, "gate": gate, "fen": fen}[sys.argv[1]](*sys.argv[2:])
