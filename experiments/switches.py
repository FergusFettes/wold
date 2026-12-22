"""Which water and weather switches change the trees? Runs every combination on every place and seed as one batch.

uv run --with-editable <weald> python experiments/switches.py out/e1/run --stores out/e1 [--places a,b] [--seeds 5] [--years 800]
    [--spec experiments/parts.yaml] [--trees individuals]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import weald
import yaml
from pyproj import Transformer
from weald.bench.common import SEED_RAIN, runner
from weald.core.model import RAW
from weald.ground.contract import Grid, SiteClass
from weald.ground.synthetic import MONTH_DAYS
from weald.processes import water as weald_water
from weald.taxa.library import load

from wold.engine import Engine, Record, Weather, draw
from wold.engine.site import read
from wold.sources import Raw
from wold.sources.records import terraclimate

HERE = Path(__file__).parent
SUPPLY = {"always": SEED_RAIN, "sparse": 0.02}
CELL_M = 30


@dataclass(frozen=True)
class SameDraws(Grid):
    """A column is a case, seed and patch. Cases share the random draws of their seed and patch."""

    per_case: int = 1

    def global_cells(self):
        return (np.arange(self.ny)[:, None] * self.per_case + np.arange(self.nx) % self.per_case).astype(np.uint32)


class WoldGround:
    """wold's engine as weald's ground. A row is one habitat of one place, a column one run of the engine."""

    def __init__(self, engine: Engine, weather: Weather, fields: dict, min_area: float, per_case: int, alpha_min: np.ndarray,
                 count_from: int, fixed_wetness: np.ndarray):
        self.e, self.w, self.alpha, self.count_from = engine, weather, alpha_min, count_from
        self.fixed_wetness = fixed_wetness[:, None, None]
        self.j, self.h = np.nonzero(engine.places.area >= min_area)
        self.shape = (len(self.j), engine.runs)
        self.grid = SameDraws(*self.shape, CELL_M, per_case=per_case)
        self.classes = (SiteClass("stand"),)
        c = fields["classes"]
        per = {"soil_depth": engine.places.soil_depth, "base_status": np.nan_to_num(fields["base_status[class]"], nan=0.5),
               "flood_days": np.broadcast_to([k["flood_days"] for k in c], engine.places.area.shape),
               "scour": np.broadcast_to([k["scour"] for k in c], engine.places.area.shape)}
        self.fixed = {k: self._columns(v[self.j, self.h])[..., None] for k, v in per.items()}
        self.elevation = self._columns(fields["elevation"][self.j])
        self.year, self.now, self.spent = None, None, 0.0
        self.index, self.stops, self.wet = [], np.zeros((*self.shape, len(alpha_min))), np.zeros(self.shape)

    def _columns(self, v):
        return np.repeat(np.asarray(v, float)[:, None], self.shape[1], 1)

    def static(self):
        d = self.fixed["soil_depth"][..., 0]
        return {"elevation": self.elevation, "soil_depth": d, "base_status": self.fixed["base_status"][..., 0],
                "awc": weald_water.AWC_PER_M * np.minimum(d, 1.5)}

    def forcing(self, years):
        assert len(years) == 1
        if years.start != self.year:
            t0 = time.perf_counter()
            climate = self.w.year(years.start)
            out = self.e.year(climate)
            f = {k: np.moveaxis(v[:, self.j], 0, 1) for k, v in climate.items()}
            t = f["tas"]
            f |= {"t_cold": t.min(-1), "t_warm": t.max(-1), "gdd5": (np.maximum(t - 5.0, 0) * MONTH_DAYS).sum(-1),
                  "gdd55": (np.maximum(t - weald_water.TM_DTT, 0) * MONTH_DAYS).sum(-1)}
            out["wetness"] = np.where(self.fixed_wetness, self.e.places.wetness, out["wetness"])
            stand = {k: out[k][:, self.j, self.h].T for k in ("index", "wetness")}
            f |= {"aet_pet_tm": stand["index"][..., None], "wetness": stand["wetness"][..., None], "moisture": stand["index"],
                  "site_fraction": np.ones((*self.shape, 1)), "soil_maturity": np.full(self.shape, 1000.0),
                  "canopy_loss": np.zeros(self.shape)} | self.fixed
            f["swc_top"] = f["swc_sub"] = np.zeros((*self.shape, 1, 12))
            self.index.append(stand["index"].astype("float32"))
            if years.start >= self.count_from:  # years of drought that stops growth, and waterlogging, at the end
                self.stops += stand["index"][..., None] <= self.alpha
                self.wet += stand["wetness"]
            self.year, self.now = years.start, {k: np.asarray(v)[None] for k, v in f.items()}
            self.spent += time.perf_counter() - t0
        return self.now

    def accept(self, year, fields):
        cover = np.zeros(self.e.seen.shape)
        cover[:, self.j, self.h] = np.asarray(fields["crown_cover"])[..., 0].T
        self.e.accept(cover)


def setup(spec: dict, names: list[str] | None, stores: Path, seeds: int, years: int, alpha_min):
    rows = [r for r in csv.DictReader(open(HERE / "places.csv")) if names is None or r["name"] in names]
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in rows]
    places, fields = read([stores / p[0] for p in points], points)
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    raw = Raw.default()
    record = Record.of([terraclimate(raw, *to.transform(x, y)) for _, x, y in points])
    cases = [tuple(c) for c in spec.get("cases") or itertools.product(*spec["factors"].values())]
    per = seeds * spec["patches"]
    runs = [dict(zip(spec["factors"], c, strict=True)) | {"seed": s} for c in cases for s in range(seeds) for _ in range(spec["patches"])]
    picks = np.stack([draw(s + 1, len(record.years), years, spec["block"]) for s in range(seeds)])
    weather = Weather(fields["tas"], fields["pr"], fields["pet"], record, picks,
                      np.array([r["seed"] for r in runs]), [r["weather"] for r in runs])
    engine = Engine(places, *([r[k] for r in runs] for k in ("soil", "table", "canopy")))
    return WoldGround(engine, weather, fields, spec["min_area"], per, alpha_min, years - spec["last"],
                      np.array([r.get("wetness") == "fixed" for r in runs])), cases


def grow(ground: WoldGround, lib, years: int, rain: float, trees: str) -> np.ndarray:
    """Ten-year means of basal area, m2/ha: (decades, stands, runs, taxa)."""
    run = runner(trees, ground, lib=lib, observe="stand", seed_rain=rain, chunk=1)
    out, state = [], None
    for y in range(0, years, 10):
        state, raw, area = run.run(range(y, y + 10), seed=1, state=state)
        out.append((raw[..., 0, :, RAW.index("ba")] / area[..., 0][..., None]).mean(0).astype("float32") * 1e4)
    return np.stack(out)


def outcomes(ba, ground: WoldGround, spec, cases, seeds, years, taxa) -> pd.DataFrame:
    """One row a place, case, seed and outcome. Habitats are weighted by area, patches averaged."""
    p, rows = ground.e.places, []
    shape = (len(cases), seeds, spec["patches"])
    index = np.stack(ground.index[-spec["last"]:])
    n, stops, wet = spec["last"] // 10, ground.stops / spec["last"], ground.wet / spec["last"]
    for j, name in enumerate(p.names):
        on = ground.j == j
        a = p.area[j, ground.h[on]]
        a = a / a.sum()

        def place(v, a=a, on=on):  # (..., stands, runs, *) -> (cases, seeds, *)
            v = np.tensordot(a, v[on], (0, 0))
            return v.reshape(*shape, *v.shape[1:]).mean(2)

        series = np.stack([place(d) for d in ba])  # decades, cases, seeds, taxa
        end = series[-n:].mean(0)
        total = end.sum(-1)
        share = end / np.maximum(total, 1e-9)[..., None]
        span = min(10, len(series) // 2)
        century = np.stack([series[i:i + span].sum(-1).mean(0) for i in range(len(series) - span + 1)])
        near = np.abs(century - total) <= spec["settle_band"] * np.maximum(total, 1e-9)
        settled = np.where(near.any(0), np.argmax(near, 0) * 10, years)
        halted = (place(stops * ba[-n:].mean(0)) / np.maximum(end, 1e-9) * share).sum(-1)
        table = {"basal_area": total, "species": (share >= spec["species_floor"]).sum(-1), "settle_years": settled, "growth_stops": halted,
                 "index_mean": place(index.mean(0)), "index_sd": place(index.std(0)), "wetness": place(wet)}
        table |= {f"share_{t}": share[..., k] for k, t in enumerate(taxa)}
        for what, v in table.items():
            for (c, case), s in itertools.product(enumerate(cases), range(seeds)):
                rows.append((name, *case, s, what, float(v[c, s])))
    return pd.DataFrame(rows, columns=["place", *spec["factors"], "seed", "outcome", "value"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--spec", type=Path, default=HERE / "switches.yaml")
    ap.add_argument("--stores", type=Path, required=True)
    ap.add_argument("--places", type=lambda s: s.split(","))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--years", type=int)
    ap.add_argument("--taxa", default="british15+riparian")
    ap.add_argument("--trees", choices=("bins", "individuals"), default="bins")
    a = ap.parse_args()
    spec = yaml.load(a.spec.read_text(), Loader=yaml.BaseLoader)  # keeps `off` a word
    if "extends" in spec:
        spec = yaml.load((a.spec.parent / spec.pop("extends")).read_text(), Loader=yaml.BaseLoader) | spec
    spec = {k: v if isinstance(v, (dict, list)) else float(v) if "." in v else int(v) for k, v in spec.items()}
    spec["matters"] = {k: float(v) for k, v in spec["matters"].items()}
    years = a.years or spec["years"]
    spec["last"] = min(spec["last"], years // 2)
    a.out.mkdir(parents=True, exist_ok=True)
    lib = load(a.taxa)
    alpha = 1 - np.asarray(lib.arrays(["kdrtol"])["kdrtol"])
    tables, times = [], {}
    for supply, rain in SUPPLY.items():
        t0 = time.perf_counter()
        ground, cases = setup(spec, a.places, a.stores, a.seeds, years, alpha)
        ba = grow(ground, lib, years, rain, a.trees)
        times[supply] = {"total_s": time.perf_counter() - t0, "water_s": ground.spent}
        tables.append(outcomes(ba, ground, spec, cases, a.seeds, years, lib.names).assign(supply=supply))
        np.savez_compressed(a.out / f"{supply}.npz", ba=ba, stops=ground.stops, index=np.stack(ground.index), wet=ground.wet, place=ground.j,
                            habitat=ground.h, area=ground.e.places.area, taxa=lib.names)
        worst = float(np.abs(ground.e.residual()).max())
        print(f"{supply}: {ground.shape[0]} stands x {ground.shape[1]} runs, {times[supply]['total_s']:.0f} s, of which water "
              f"{times[supply]['water_s']:.0f} s; water unaccounted for {worst:.1e} mm", flush=True)
    pd.concat(tables).to_csv(a.out / "table.csv", index=False)
    sha = lambda d: subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()  # noqa: E731
    (a.out / "run.json").write_text(json.dumps({"spec": spec, "years": years, "seeds": a.seeds, "trees": a.trees, "seconds": times, "wold": sha(HERE),
                                                "weald": sha(Path(weald.__file__).parent)}, indent=1))


if __name__ == "__main__":
    main()
