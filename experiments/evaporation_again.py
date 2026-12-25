"""The two evaporations side by side on today's rules (evaporation_again.yaml): wells, soil moisture and boxes of mapped ground.

uv run python experiments/evaporation_again.py wells STORE
uv run python experiments/evaporation_again.py moisture STORE COSMOS_FOLDER
uv run python experiments/evaporation_again.py boxes STORE LINES [BOX ...]     (each under a minute; WOLD_RAW_PATH set)"""

import csv
import json
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
from c2_4_water_table import SWING_ROCKS, score  # noqa: E402
from moisture_check import YEARS, series  # noqa: E402
from pyproj import Transformer  # noqa: E402

from wold.engine import Engine, site  # noqa: E402
from wold.exchange import Dealt, MapGround  # noqa: E402
from wold.grid import Grid  # noqa: E402
from wold.history.guard import BRITAIN  # noqa: E402
from wold.sources import Raw  # noqa: E402
from wold.sources.climate import sunny  # noqa: E402
from wold.sources.records import terraclimate  # noqa: E402
from wold.store import fetch  # noqa: E402

BOXES = {"Lakes": (327000, 507000), "Humber": (480000, 418000), "Breckland": (582000, 278000), "Fylde": (340000, 440000), "Fens": (520000, 330000), "Wicken": (550000, 265000), "Broads": (630000, 310000), "Rannoch": (253000, 749000)}
SETTLE, RUN, COVER = 5, 15, 0.9


def both(store: str, raw: Raw) -> dict[str, np.ndarray]:
    """mm a month, (1230, 660, 12); squares without the grids of sun and wind keep Thornthwaite's."""
    f = fetch(BRITAIN, "open", store).fields
    sun = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float)))
    return {"warmth": f["pet"].astype(float), "sun": np.where(np.isfinite(sun), sun, f["pet"])}


def wells(store: str) -> None:
    pet, folder = both(store, Raw.default(download=False)), ROOT / "checks/data"
    at = {r["id"]: r for r in csv.DictReader(open(folder / "wells.csv"))}
    d = dict(np.load(folder / "wells.npz"))
    r, c = np.array([(1229 - int(float(at[i]["y"]) // 1000), int(float(at[i]["x"]) // 1000)) for i in d["id"]]).T
    real = np.load
    for name, v in pet.items():
        class Data:
            part = "build"
            files = list(d)

            @staticmethod
            def file(n):
                return folder / n

        given = d | {"pet": np.where(np.isfinite(v[r, c]), v[r, c], d["pet"])}

        class Pack(dict):
            files = list(given)

        np.load = lambda *a, _g=given, **k: Pack(_g)
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                s = score(Data, False, False)
        finally:
            np.load = real
        print(f"{name:7s} {s['wells']} wells, class of summer depth right {s['right']:.1%} (always the commonest {s['commonest']:.1%}); swing over measured " + ", ".join(f"{k} {s[f'swing_{k}']:.2f}" for k in SWING_ROCKS if f"swing_{k}" in s))


def moisture(store: str, folder: str) -> None:
    raw, folder = Raw.default(download=False), Path(folder)
    pet, to = both(store, raw), Transformer.from_crs(4326, 27700, always_xy=True)
    kept = []
    for s in json.loads((folder / "sites.json").read_text()):
        v, xy = series(s["id"], folder / "vwc"), to.transform(s["lon"], s["lat"])
        r, c = 1229 - int(xy[1] // 1000), int(xy[0] // 1000)
        if np.isfinite(v).sum() < 48 or not (0 <= r < 1230 and np.isfinite(pet["warmth"][r, c]).all()):
            continue
        try:
            site.read([store], [(s["id"], *xy)])
        except ValueError as no:
            if "no land" not in str(no):
                raise
            continue
        kept.append((s, v, xy, r, c))
    p, _ = site.read([store] * len(kept), [(s["id"], *xy) for s, _, xy, _, _ in kept])
    met = [terraclimate(raw, s["lon"], s["lat"]) for s, *_ in kept]
    wood = np.array(["wood" in s["cover"].lower() or "forest" in s["cover"].lower() for s, *_ in kept])
    big, seen = p.area.argmax(1), np.array([np.nanmean(v, 0) for _, v, *_ in kept])
    for name, v in pet.items():
        e = Engine(p, ["simple"] * 2, ["off"] * 2, ["off", "grass"])
        water = []
        for y in range(YEARS[0] - 5, YEARS[-1] + 1):
            i = int(np.flatnonzero(met[0]["years"] == y)[0])
            w = {k: np.stack([m[k][i] for m in met]) for k in ("tas", "pr")}
            w["pet"] = np.stack([m["pet"][i] / np.maximum(m["pet"].mean(0), 1e-3) * v[r, c] for m, (*_, r, c) in zip(met, kept, strict=True)])
            m = e.year({k: np.broadcast_to(x, (2, *x.shape)) for k, x in w.items()}, keep=True)["months"]
            if y >= YEARS[0]:
                water.append(m["soil"][np.where(wood, 0, 1), np.arange(len(kept)), big])
        water = np.stack(water, 1)
        cycle = np.array([np.nanmean(np.where(np.isfinite(k[1]), x, np.nan), 0) for x, k in zip(water, kept, strict=True)])
        like = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(cycle, seen, strict=True)])
        gone = lambda q: (q[:, 2] - q[:, 5]) / np.ptp(q, axis=1)  # noqa: E731  March to June, of the year's range
        print(f"{name:7s} {len(kept)} stations: likeness of the cycle {np.median(like):.3f}, least quarter {np.percentile(like, 25):.3f}; of the year's range gone from March to June {np.median(gone(cycle)):.2f}, measured {np.median(gone(seen)):.2f}, "
              f"middle miss {np.median(np.abs(gone(cycle) - gone(seen))):.2f}; driest month {np.median(cycle.argmin(1)) + 1:.0f}, measured {np.median(seen.argmin(1)) + 1:.0f}")


def boxes(store: str, lines: str, *only: str) -> None:
    raw = Raw.default(download=False)
    pet = both(store, raw)
    for title, (x, y) in [(k, BOXES[k]) for k in (only or BOXES)]:
        box, got = (x, y, x + 10000, y + 10000), {}
        for name, v in pet.items():
            g = MapGround(store, box, rivers=Path(lines), shore=True)
            base = {"tas": g.fields["tas"], "pr": g.fields["pr"], "pet": v[g.squares]}
            g.weather = Dealt(raw, *g.squares, g.fields["dtr"], partial(lambda b, y: b, base), SETTLE + RUN)
            crowns = {"crown_cover": np.full((*g.grid.shape, len(g.classes)), COVER, "f4")}
            sums = np.zeros((4, *g.engine.places.area.shape))
            for q in range(SETTLE + RUN):
                f = g.forcing(range(q, q + 1), slow=False)
                g.accept(q, crowns)
                if q >= SETTLE:
                    d = g.levels[-1]
                    sums += np.stack([d[..., 5:9].mean(-1), d[..., [11, 0, 1]].mean(-1), f["wetness"][0][g.at], f["aet_pet_tm"][0][g.at]]) / RUN
            got[name] = sums, base["pet"].sum(1).mean(), base["pet"][:, 2:6].sum(1).mean()
        p, names = g.engine.places, np.array(g.engine.places.habitats)
        fen = np.zeros(p.area.shape, bool) if p.fen is None else np.broadcast_to(np.reshape(p.fen, (len(p.area), -1)), p.area.shape)
        low = np.isin(names, ("floodplain", "valley_floor"))
        clay = np.char.find(np.broadcast_to(np.reshape(p.texture, (len(p.area), -1)), p.area.shape).astype(str), "clay") >= 0
        print(f"{title}: asked, mm, year and March to June: " + "; ".join(f"{k} {a:.0f}, {b:.0f}" for k, (_, a, b) in got.items()))
        for kind, on in {"fen, low ground": fen & low, "other floodplain": ~fen & (names == "floodplain"), "clay, slopes and tops": clay & ~low & ~np.isin(names, ("riverbank", "water")), "other slopes and tops": ~clay & ~low & ~np.isin(names, ("riverbank", "water"))}.items():
            a = p.area * on
            if a.sum() < 1:
                continue
            m = {k: (s * a).sum((1, 2)) / a.sum() for k, (s, *_) in got.items()}
            print(f"  {kind:22s} {a.sum():5.1f} squares; summer {m['warmth'][0]:.2f} to {m['sun'][0]:.2f} m, winter {m['warmth'][1]:.2f} to {m['sun'][1]:.2f}, wet share {m['warmth'][2]:.3f} to {m['sun'][2]:.3f}, drought index {m['warmth'][3]:.3f} to {m['sun'][3]:.3f}")


if __name__ == "__main__":
    {"wells": wells, "moisture": moisture, "boxes": boxes}[sys.argv[1]](*sys.argv[2:])
