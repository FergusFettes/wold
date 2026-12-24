"""Which water and weather switches change the trees? Runs every combination on every place and seed as one batch.

uv run --with-editable <weald> python experiments/switches.py out/e1/run --stores out/e1 [--places a,b] [--seeds 5] [--years 800]
    [--spec experiments/parts.yaml] [--trees individuals] [--limits yearly]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import stream
import weald
import yaml
from pyproj import Transformer
from open_floor import open_floor as floors
from stream import REACH, beside, near
from weald.bench.common import SEED_RAIN, runner
from weald.core.model import RAW
from weald.ground.contract import Grid, SiteClass
from weald.ground.synthetic import MONTH_DAYS
from weald.processes import water as weald_water
from weald.taxa.library import load

from wold.engine import Engine, Record, Weather, draw, storm, swing
from wold.engine.flood import flood_months, river
from wold.engine.core import STEPS
from wold.engine.flood import flood_years as over_years
from wold.engine.site import PEAT_RULES, TEXTURE_RULES, nitrogen, read
from wold.grid import Grid as MapGrid
from wold.habitat import GAUGED_FLOOD_DAYS
from wold.sources import Raw
from wold.sources.climate import sunny
from wold.sources.records import haduk_rain, terraclimate

HERE = Path(__file__).parent
SUPPLY = {"always": SEED_RAIN, "sparse": 0.02}
CELL_M = 30
OPENED, STOOD = 0.5, 10.0  # a patch opens in a year when it loses more than this share of at least this much basal area, m2/ha
SIGNALS = {"drought": ("aet_pet_tm", "moisture"), "degree_days": ("gdd55", "gdd5", "tas"), "cold": ("t_cold",), "warm": ("t_warm", "tx_flower")}
MAX_COLUMNS = 100_000


@dataclass(frozen=True)
class SameDraws(Grid):
    """Random draws belong to a place, habitat, seed and patch, so cases share them, and a run gives the same
    whatever else is in its batch."""

    ids: np.ndarray | None = None

    def global_cells(self):
        return self.ids


# The share of a wooded plain under water, by the share of years with a smaller flood: the middle of 138 English gauges, by a rule not proven
# (flood_reach.yaml, floods_curve.py). In one year of three the river keeps to its bed; once out,
# it covers the 0.36 that lies under its bank.
FLOOD_REACH = ((1 / 3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98), (0.36, 0.42, 0.44, 0.46, 0.49, 0.53, 0.57, 0.59))


class WoldGround:
    """wold's engine as weald's ground. A row is one habitat of one place, a column one run of the engine."""

    yearly = True  # weald then refuses any chunk but 1: a year's water waits for the crowns of the year before

    def __init__(self, engine: Engine, weather: Weather, fields: dict, min_area: float, rows: list[int], columns: list[int],
                 alpha_min: np.ndarray, fixed_wetness: np.ndarray,
                 limits_yearly: bool = False, hold: list[tuple[str, np.ndarray, np.ndarray]] = (), only: list[str] | None = None, flows: np.ndarray | None = None, points=None, wind: str = "hill", flood_years: bool = False, dry: tuple | None = None, soak: bool = False, flood_river: bool | None = None, head: np.ndarray | None = None):
        self.head = head  # m the ground water below an open floor stands under the plain, shaped as `flows`
        self.dry = dry  # a second engine and its weather, for the drought index alone
        self.soaked = None  # days the river is over its banks, (recorded years and the average one, places, 12)
        over = None
        self.flood_river = flood_river = flood_years and flows is not None if flood_river is None else flood_river
        if soak or flood_river:
            if flows is None:
                raise ValueError("a flood by the river needs the stream beside each place: a table level of `limited`")
            over = flood_months(flows[:-1])
        if soak:
            each = GAUGED_FLOOD_DAYS * over
            self.soaked = np.concatenate([each, each.mean(0, keepdims=True)])
        self.flows = flows  # what each place's stream carries, mm: (recorded years and the average one, places, 12)
        self.hold = hold  # signal, the runs that see its average year, and the runs they take it from
        self.e, self.w, self.alpha = engine, weather, alpha_min
        self.fixed_wetness = fixed_wetness[:, None, None]
        habitats = len(engine.places.habitats)
        keep = [only is None or h in only for h in engine.places.habitats]
        self.j, self.h = np.nonzero((engine.places.area >= min_area) & keep)
        self.shape = (len(self.j), engine.runs)
        ids = (np.asarray(rows)[self.j] * habitats + self.h)[:, None] * MAX_COLUMNS + np.asarray(columns)
        self.grid = SameDraws(*self.shape, CELL_M, ids=ids.astype(np.uint32))
        self.classes = (SiteClass("stand"),)
        c = fields["classes"]
        self.covers, self.rocks = fields["cover"], fields["rock"]
        per = {"soil_depth": engine.places.soil_depth, "base_status": np.nan_to_num(fields["base_status[class]"], nan=0.5),
               "flood_days": np.broadcast_to([k["flood_days"] for k in c], engine.places.area.shape),
               "scour": np.broadcast_to([k["scour"] for k in c], engine.places.area.shape)}
        self.fixed = {k: self._columns(v[self.j, self.h])[..., None] for k, v in per.items()}
        self.gust = None
        if points is not None:  # each year's strongest gust: (stands, runs, years)
            x, y = np.array([q[1:] for q in points], float).T
            p = engine.places
            high = storm.heights(fields["elevation"], p.height, p.area)
            rare = np.stack([storm.rarity(int(s), weather.picks.shape[1]) for s in range(1, len(weather.picks) + 1)])
            if wind == "hill" and "hill_lift[class]" not in fields:
                raise ValueError("the store has no hill lift: cut it again, or ask for wind='altitude'")
            fifty = (storm.fifty_year_gust(x[:, None], y[:, None], fields["hill_lift[class]"]) if wind == "hill" else
                     storm.fifty_year_gust_by_altitude(x[:, None], y[:, None], high))[self.j, self.h]
            self.gust = storm.gust(fifty[:, None, None], rare[weather.sequence][None])
            self.fixed["gust_50"] = self._columns(fifty)[..., None]
        self.elevation = self._columns(fields["elevation"][self.j])
        t = self.w.tas[self.j][:, None]
        self.limits = self._limits(np.broadcast_to(t, (*self.shape, 12)))
        self.limits_yearly = limits_yearly  # what weald's temperature limits see: each year, or the average year most were fitted to
        self.floods = (over.sum(-1) if flood_river else floods(engine.places, weather)) if flood_years else None  # (recorded years, places)
        self.reached = None  # (recorded years, places): whether the water got to the plain's stands
        self.year, self.now, self.spent = None, None, 0.0
        self.index, self.wetness, self.stopped = [], [], []
        self.depths = deque(maxlen=10)

    def stand_at(self, place: float):
        """Puts every floodplain stand where `place` of the plain lies lower, 0 to 1. It then floods in the years when water reaches that far, for all the days
        the river is over its banks, which is the most it could have. Banks flood as before."""
        if self.floods is None:
            raise ValueError("a flood's reach needs flood days that differ by year")
        n = len(self.floods)
        drier = (self.floods.argsort(0).argsort(0) + 0.5) / n
        self.reached = np.interp(drier, *FLOOD_REACH, left=0.0) > place
        self.on_plain = np.array(self.e.places.habitats)[self.h] == "floodplain"

    def _columns(self, v):
        return np.repeat(np.asarray(v, float)[:, None], self.shape[1], 1)

    @staticmethod
    def _limits(t):
        return {"t_cold": t.min(-1), "t_warm": t.max(-1), "gdd5": (np.maximum(t - 5.0, 0) * MONTH_DAYS).sum(-1)}

    def _stream(self, year):
        w = self.w
        at = np.where([v == "off" for v in w.level], -1, w.picks[w.sequence, year])
        return {k: v[at] for k, v in (("flow", self.flows), ("flooded", self.soaked), ("head", self.head)) if v is not None}

    def static(self):
        d = self.fixed["soil_depth"][..., 0]
        return {"elevation": self.elevation, "soil_depth": d, "base_status": self.fixed["base_status"][..., 0],
                "awc": weald_water.AWC_PER_M * np.minimum(d, 1.5)}

    def forcing(self, years):
        assert len(years) == 1
        if years.start != self.year:
            t0 = time.perf_counter()
            climate = self.w.year(years.start)
            out = self.e.year(climate | self._stream(years.start))
            f = {k: np.moveaxis(v[:, self.j], 0, 1) for k, v in climate.items()}
            t = f["tas"]
            f |= self._limits(t) if self.limits_yearly else self.limits
            f |= {"gdd55": (np.maximum(t - weald_water.TM_DTT, 0) * MONTH_DAYS).sum(-1)}
            if "tmax" in f:
                f["tx_flower"] = f.pop("tmax")[..., 6:8].mean(-1)
            out["wetness"] = np.where(self.fixed_wetness, self.e.places.wetness, out["wetness"])
            if self.dry is not None:
                e, w = self.dry
                out["index"] = e.year(w.year(years.start) | self._stream(years.start))["index"]
            stand = {k: out[k][:, self.j, self.h].T for k in ("index", "wetness")}
            f |= {"aet_pet_tm": stand["index"][..., None], "wetness": stand["wetness"][..., None], "moisture": stand["index"],
                  "site_fraction": np.ones((*self.shape, 1)), "soil_maturity": np.full(self.shape, 1000.0),
                  "canopy_loss": np.zeros(self.shape)} | self.fixed
            self.depths.append(np.moveaxis(out["water_depth"][:, self.j, self.h], 0, 1))
            f["water_depth"] = np.mean(self.depths, 0)[..., None, :]  # m below the surface by month, mean of the last ten years
            if self.floods is not None:
                w = self.w
                still, picked = np.array([v == "off" for v in w.level]), w.picks[w.sequence, years.start]
                times = np.where(still, 1.0, self.floods[picked].T)[self.j]
                if self.reached is not None:
                    some = np.where(still, (self.floods * self.reached).mean(0)[:, None], (self.floods * self.reached)[picked].T)[self.j]
                    times = np.where(self.on_plain[:, None], some, times)
                f["flood_days"] = np.minimum(self.fixed["flood_days"] * times[..., None], 365.0)
            if self.gust is not None:
                f["gust"] = self.gust[..., years.start][..., None]
            f["swc_top"] = f["swc_sub"] = np.zeros((*self.shape, 1, 12))
            for signal, to, source in self.hold:
                for k in f.keys() & SIGNALS[signal]:
                    f[k] = np.array(f[k])
                    f[k][:, to] = f[k][:, source]
            self.index.append(f["moisture"].astype("float32"))
            self.wetness.append(stand["wetness"].astype("float32"))
            self.stopped.append(f["moisture"][..., None] <= self.alpha)  # where weald's drought factor is zero
            self.year, self.now = years.start, {k: np.asarray(v)[None] for k, v in f.items()}
            self.spent += time.perf_counter() - t0
        return self.now

    def accept(self, year, fields):
        cover = np.zeros(self.e.seen.shape)
        cover[:, self.j, self.h] = np.asarray(fields["crown_cover"])[..., 0].T
        self.e.accept(cover)
        if self.dry is not None:
            self.dry[0].accept(cover)


# What weald's temperature limits see. average: the average year. yearly: each year, weald taking long means where a limit
# is defined on one, and for lime's warm-summer rule. yearly_seed: that rule sees each year too, a bracket. pigott: lime's
# seed set instead follows each July and August's daily maximum.
LIMITS = {"average": {}, "yearly": {"climate": "yearly", "seed_warmth": "average"}, "yearly_seed": {"climate": "yearly", "seed_warmth": "year"},
          "pigott": {"climate": "yearly", "seed_warmth": "pigott"}}

RAIN = ("haduk", "terraclimate")
# Potential evaporation. warmth: Thornthwaite's, for soil and trees. sun: from sun, damp, wind and warmth, for both. sun_soil: that for soil, while the
# trees' drought index comes from a second engine on Thornthwaite's, which weald's limits were set against.
EVAPORATION = ("warmth", "sun", "sun_soil")


def sunny_at(raw, points, elevation) -> np.ndarray:
    """(places, 12) of `wold.sources.climate.sunny` on the square kilometre of each place."""
    corner = [(x // 1000 * 1000, y // 1000 * 1000) for _, x, y in points]
    out = np.stack([sunny(raw, MapGrid("EPSG:27700", 1000.0, x, y, x + 1000, y + 1000), np.array([[z]]))[0, 0] for (x, y), z in zip(corner, elevation, strict=True)])
    if not np.isfinite(out).all():
        raise ValueError(f"no evaporation grid at {[p[0] for p, ok in zip(points, np.isfinite(out).all(1), strict=True) if not ok]}")
    return out



def setup(spec: dict, names: list[str] | None, stores: Path, seeds: int, years: int, alpha_min, yearly: bool = False, storms: bool = False,
          fen_supply: float | None = None, flood_days: float | None = None, wind: str = "hill", flood_years: bool = False, texture_rule: str = "named", peat_rule: str = "mapped", gauged_floods: bool | None = None, held_floodplain: bool = True, rain_swing: bool = False, sea_floor: bool = True, rain: str = "haduk", rock_table: bool = False, evaporation: str = "warmth", soak: bool = False, flood_river: bool | None = None, water_steps: int = 4, open_floor: Path | None = None, sites: Path = HERE / "places.csv"):
    everywhere = list(csv.DictReader(open(sites)))
    rows = [r for r in everywhere if names is None or r["name"] in names]
    points = [(r["name"], float(r["x"]), float(r["y"])) for r in rows]
    places, fields = read([stores / p[0] for p in points], points, texture_rule=texture_rule, peat_rule=peat_rule)
    if flood_days is None if gauged_floods is None else gauged_floods:
        flood_years = True
        fields["classes"] = [c | {"flood_days": GAUGED_FLOOD_DAYS} if c["name"] == "floodplain" else c for c in fields["classes"]]
    if flood_days is not None:
        fields["classes"] = [c | {"flood_days": flood_days} if c["name"] in ("riverbank", "floodplain") else c for c in fields["classes"]]
    fen = {} if fen_supply is None else {"fen": fen_supply >= 0, "fen_supply_mm": max(fen_supply, 0.0)}
    fen |= {"held_floodplain": held_floodplain, "sea_floor": sea_floor, "rock_table": rock_table}
    if water_steps > 1:
        fen |= {"steps": STEPS | {"simple": water_steps}, "level": "mean"}
    if spec.get("areas"):  # habitat areas from another cut of the same places
        other = read([Path(spec["areas"]) / p[0] for p in points], points)[0]
        places.height = np.where(places.area > 0, places.height, other.height)  # a class the store lacks has no height of its own
        places.area = other.area
    to = Transformer.from_crs(27700, 4326, always_xy=True)
    raw = Raw.default()
    series = [terraclimate(raw, *to.transform(x, y)) for _, x, y in points]
    if rain not in RAIN:
        raise ValueError(f"unknown rain {rain!r}; choose from {RAIN}")
    if rain == "haduk":
        grid = [haduk_rain(raw, x, y) for _, x, y in points]
        both = np.intersect1d(series[0]["years"], grid[0]["years"])
        series = [{k: v[np.isin(s["years"], both)] for k, v in s.items()} | {"pr": r["pr"][np.isin(r["years"], both)]} for s, r in zip(series, grid, strict=True)]
    if evaporation not in EVAPORATION:
        raise ValueError(f"unknown evaporation {evaporation!r}; choose from {EVAPORATION}")
    record = Record.of(series)
    if rain_swing:
        if rain != "terraclimate":
            raise ValueError("--rain-swing stretches TerraClimate's rain; give --rain terraclimate with it")
        record = swing(record)
    tmax = fields["tas"] + np.stack([(s["tmax"] - s["tas"]).mean(0) for s in series])
    cases = [tuple(c) for c in spec.get("cases") or itertools.product(*spec["factors"].values())]
    runs = [dict(zip(spec["factors"], c, strict=True)) | {"seed": s, "patch": k}
            for c in cases for s in range(seeds) for k in range(spec["patches"])]
    picks = np.stack([draw(s + 1, len(record.years), years, spec["block"]) for s in range(seeds)])
    asked = {"warmth": fields["pet"]} | ({} if evaporation == "warmth" else {"sun": sunny_at(raw, points, fields["elevation"])})
    weather, old = (Weather(fields["tas"], fields["pr"], asked[k], record, picks, np.array([r["seed"] for r in runs]), [r["weather"] for r in runs], tmax=tmax)
                    for k in ("warmth" if evaporation == "warmth" else "sun", "warmth"))
    hold = held(runs)
    flows, tables = None, [r["table"] for r in runs]
    if limited := REACH.keys() & set(tables):
        distances, land, flows = zip(*(beside(raw, stores / q[0], q, record, j) for j, q in enumerate(points)), strict=True)
        flows, bare = np.stack(flows, 1), Engine(places, ["off"], ["off"], ["off"])
        share = {k: near(bare, distances, land, REACH[k])[0] for k in limited}
        places.near = np.stack([share.get(t, np.ones(len(points))) for t in tables])
    head = None
    if open_floor:
        if flows is None:
            raise ValueError("an open floor needs the stream beside each place: a table level of `limited`")
        places.through, head = floors(open_floor, points, places, fields["rock"], fields["cover"], flows)
    engine, twin = (Engine(places, [r["soil"] for r in runs], ["limited" if t in REACH else t for t in tables], [r["canopy"] for r in runs], **fen) for _ in range(2))
    return WoldGround(engine, weather, fields, spec["min_area"], [everywhere.index(r) for r in rows],
                      [r["seed"] * 100 + r["patch"] for r in runs], alpha_min,
                      np.array([r.get("wetness") == "fixed" for r in runs]), yearly, hold, spec.get("habitats"), flows, points if storms else None, wind, flood_years, (twin, old) if evaporation == "sun_soil" else None, soak, flood_river, head), cases


def floods(places, weather) -> np.ndarray:
    """Each recorded year's flood days over their mean, (years, places), from the river's October to March."""
    return over_years(river(places, weather)[..., [0, 1, 2, 9, 10, 11]].sum(-1), 0)


def held(runs: list[dict]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Runs told to hold a signal take it from the run that differs only in having the average year's weather."""
    key = lambda r, **new: tuple(sorted((r | new).items()))  # noqa: E731
    at = {key(r): i for i, r in enumerate(runs)}
    out = []
    for signal in SIGNALS:
        to = [i for i, r in enumerate(runs) if signal in r.get("hold", "none").split("+")]
        if to:
            assert all(runs[i]["canopy"] == "off" for i in to), "with canopy feedback the twin's water depends on its own trees"
            out.append((signal, np.array(to), np.array([at[key(runs[i], weather="off", hold="none")] for i in to])))
    return out


def grow(ground: WoldGround, lib, years: int, rain: float, trees: str, last: int, **config):
    """Ten-year means of basal area, m2/ha: (decades, stands, runs, taxa). And over the last years, the basal area
    that met a drought which stopped its growth, and all of it: each year's trees against that year's drought. And the
    share of those years in which the patch opened."""
    run = runner(trees, ground, lib=lib, observe="stand", seed_rain=rain, chunk=1, **config)
    out, state, before, stopped, stood, opened = [], None, 0.0, 0.0, 0.0, 0.0
    for y in range(0, years, 10):
        state, raw, area = run.run(range(y, y + 10), seed=1, state=state)
        ba = raw[..., 0, :, RAW.index("ba")] / area[..., 0][..., None] * 1e4
        start = np.concatenate([np.broadcast_to(before, ba[:1].shape), ba[:-1]])  # what stood as the year began
        before = ba[-1:]
        if y >= years - last:
            stopped, stood = stopped + (start * np.stack(ground.stopped)).sum(0), stood + start.sum(0)
            was = start.sum(-1)
            opened = opened + ((was >= STOOD) & (ba.sum(-1) < OPENED * was)).sum(0) / last
        ground.stopped.clear()
        out.append(ba.mean(0).astype("float32"))
    return np.stack(out), stopped, stood, opened


def outcomes(ba, stopped, stood, opened, ground: WoldGround, spec, cases, seeds, years, taxa) -> pd.DataFrame:
    """One row a place, case, seed and outcome. Habitats are weighted by area, patches averaged."""
    p, rows = ground.e.places, []
    shape = (len(cases), seeds, spec["patches"])
    index, wet = np.stack(ground.index[-spec["last"]:]), np.mean(ground.wetness[-spec["last"]:], 0)
    n = spec["last"] // 10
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
        settled = settling(century, total, spec["settle_band"])
        halted = place(stopped).sum(-1) / np.maximum(place(stood).sum(-1), 1e-9)
        table = {"basal_area": total, "species": (share >= spec["species_floor"]).sum(-1), "settle_years": settled, "unsettled": np.isnan(settled), "growth_stops": halted, "opened": place(opened),
                 "index_mean": place(index.mean(0)), "index_sd": place(index.std(0)), "wetness": place(wet)}
        table |= {f"share_{t}": share[..., k] for k, t in enumerate(taxa)}
        for what, v in table.items():
            for (c, case), s in itertools.product(enumerate(cases), range(seeds)):
                rows.append((name, *case, s, what, float(v[c, s])))
    return pd.DataFrame(rows, columns=["place", *spec["factors"], "seed", "outcome", "value"])


def settling(century, final, band: float):
    """Years until every later century stays within the band; nan if the last one is outside it."""
    off = np.abs(century - final) > band * final
    return np.where(off[-1], np.nan, np.where(off.any(0), (len(off) - np.argmax(off[::-1], 0)) * 10, 0))


def drift(ground: WoldGround, years: int, last: int) -> pd.DataFrame:
    """How far each seed's drawn weather strays from the average year, by place: its worst month."""
    w = ground.w
    seeds, first = np.unique(w.sequence[[v == "simple" for v in w.level]], return_index=True)
    rows = []
    for span, start in (("whole run", 0), ("last years", years - last)):
        rec = w.picks[seeds, start:years]
        for k, base, unit in (("tas", 1.0, "degC"), ("pr", w.pr, "mm"), ("pet", w.pet, "mm")):
            d = getattr(w.record, k)[rec].mean(1) - (0 if k == "tas" else 1)  # seeds, places, months
            worst = np.abs(d * base).max(-1)
            rows += [(span, ground.e.places.names[j], int(s), k, unit, float(worst[i, j])) for i, s in enumerate(seeds) for j in range(worst.shape[1])]
    return pd.DataFrame(rows, columns=["span", "place", "seed", "what", "unit", "worst_month"])


def costs(ground: WoldGround, spec: dict, years: int = 20) -> dict[str, float]:
    """Milliseconds a year for 100 runs of the engine alone: all switches down, and each one up."""
    down = {"soil": "simple", "table": "off", "canopy": "off"}
    out = {}
    climate = [{k: v[:100] for k, v in ground.w.year(y).items()} for y in range(years)]
    n = len(climate[0]["tas"])
    for name, level in [("down", {}), ("soil: fine", {"soil": "fine"}), ("soil: detailed", {"soil": "detailed"}), ("table: river", {"table": "river"}),
                        ("canopy: on", {"canopy": "on"})]:
        e = Engine(replace(ground.e.places, near=None), *([v] * n for v in (down | level).values()))
        e.year(climate[0])
        t0 = time.perf_counter()
        for c in climate:
            e.year(c)
        out[name] = round((time.perf_counter() - t0) / years * 1000 * 100 / n, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--spec", type=Path, default=HERE / "switches.yaml")
    ap.add_argument("--stores", type=Path, required=True)
    ap.add_argument("--sites", type=Path, default=HERE / "places.csv", help="the list that --places picks from")
    ap.add_argument("--places", type=lambda s: s.split(","))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--years", type=int)
    ap.add_argument("--taxa", default="british15+riparian")
    ap.add_argument("--fen-supply", type=float, help="water a fen gets, mm a month, 10 unless given; negative for no fen: its peat drains to the stream")
    ap.add_argument("--flood-days", type=float, help="days a year that bank and floodplain are under water, in place of the stores' own")
    ap.add_argument("--rain", choices=RAIN, default="haduk", help="whose rain says how one year differs from another: the Met Office's 5 km grid, or TerraClimate as before 2026-12-23")
    ap.add_argument("--evaporation", choices=EVAPORATION, default="warmth", help="what the air asks for: from warmth alone; from sun, damp, wind and warmth; or the second for soil and the first for the trees' drought index")
    ap.add_argument("--water-steps", type=int, default=4, help="steps a month of the simple soil, with the water level over a floor read as the month's mean; 1 takes the level as the month begins, the default before 2026-12-24")
    ap.add_argument("--flood-river", action=argparse.BooleanOptionalAction, help="flood days follow the winters of the river beside the place, the default where runs carry that river; --no-flood-river: the square's own runoff, as before 2026-12-24")
    ap.add_argument("--flood-soak", action="store_true", help="a river over its banks fills the soil of floodplain and riverbank, by the gauged days")
    ap.add_argument("--open-floor", type=Path, metavar="LINES", help="floodplains over chalk, limestone, sandstone or gravel trade water with the ground below, which stands with the river; LINES is the river network from python -m wold.rivers. Give --water-steps 4 with it")
    ap.add_argument("--rock-table", action="store_true", help="the water table drains and swings by the rock under it, by nine kinds of rock, and not by the soil")
    ap.add_argument("--rain-swing", action="store_true", help="rain swings from year to year as gauges do, by a stretch of its departures")
    ap.add_argument("--held-floodplain", action=argparse.BooleanOptionalAction, default=True, help="floodplain soil keeps its water, which leaves only sideways to the river")
    ap.add_argument("--sea-floor", action=argparse.BooleanOptionalAction, default=True, help="where the tide reaches, the water table falls no lower than the sea")
    ap.add_argument("--block", type=int, help="recorded years dealt together, in place of the plan's; 1 deals each year alone")
    ap.add_argument("--gauged-floods", action=argparse.BooleanOptionalAction, help="the floodplain floods 2.2 days in the mean year, as gauges show, more after wet winters; the bank keeps its days. The default, unless --flood-days is given")
    ap.add_argument("--flood-years", action="store_true", help="flood days follow each winter's flow, in place of the same every year")
    ap.add_argument("--flood-reach", type=float, metavar="PLACE", help="floodplain stands lie where this share of the plain is lower, 0 to 1, and flood only in years when the water comes so far; without it every flood covers all the plain. Not proven")
    ap.add_argument("--wind", choices=("hill", "altitude"), default="hill", help="altitude is the building code's rule, the default before 2026-12-23")
    ap.add_argument("--texture", choices=TEXTURE_RULES, default="named", help="named takes topsoil from the soil parent material map; lookup, from rock and cover, was the rule before 2026-12-23")
    ap.add_argument("--peat", choices=PEAT_RULES, default="mapped", help="hill adds peat where rain far exceeds evaporation and the ground is not steep")
    ap.add_argument("--trees", choices=("bins", "individuals"), default="bins")
    ap.add_argument("--limits", choices=list(LIMITS), default="yearly")
    ap.add_argument("--wet-depth", type=float, help="turns on weald's limits on wet ground: water within this depth, m, counts as saturated")
    ap.add_argument("--wet-spares-adults", action="store_true", help="wet ground then bars seedlings and kills no grown tree")
    ap.add_argument("--supply", choices=list(SUPPLY), help="one seed supply instead of both")
    ap.add_argument("--disturbance", default="reset", help="weald's: none, reset, or storm, which the ground's yearly gusts drive")
    ap.add_argument("--storm-adapt", type=float, help="weald's storm_adapt: how far the gust that fells trees follows the place's 50-year gust, 0 to 1")
    ap.add_argument("--without", type=lambda s: s.split(","), default=[], help="taxa left out of the library")
    ap.add_argument("--reset-years", type=float, help="mean years between clearings of a stand, in place of weald's own")
    ap.add_argument("--nitrogen", choices=("low", "middle", "high"), help="give weald nitrogen by kind of ground; needs a weald that has the rule")
    ap.add_argument("--gdd-scale", help="weald's rule for warmth, in place of its default")
    ap.add_argument("--nation", type=Path, help="the store of all Britain that streams take their seasons from")
    a = ap.parse_args()
    if a.nation:
        stream.NATION = a.nation
    a.gauged_floods = a.flood_days is None if a.gauged_floods is None else a.gauged_floods
    storms = "storm" in a.disturbance
    spec = yaml.load(a.spec.read_text(), Loader=yaml.BaseLoader)  # keeps `off` a word
    if "extends" in spec:
        spec = yaml.load((a.spec.parent / spec.pop("extends")).read_text(), Loader=yaml.BaseLoader) | spec
    spec = {k: v if isinstance(v, (dict, list)) else float(v) if "." in v else int(v) for k, v in spec.items()}
    if a.block is not None:
        spec["block"] = a.block
    spec["matters"] = {k: float(v) for k, v in spec["matters"].items()}
    years = a.years or spec["years"]
    spec["last"] = min(spec["last"], years // 2)
    a.out.mkdir(parents=True, exist_ok=True)
    lib = load(a.taxa)
    if set(a.without) - set(lib.names):
        ap.error(f"--without: not in {a.taxa}: {sorted(set(a.without) - set(lib.names))}")
    lib = lib.subset([n for n in lib.names if n not in a.without])
    alpha = 1 - np.asarray(lib.arrays(["kdrtol"])["kdrtol"])
    config = {k: v for k, v in {"gdd_scale": a.gdd_scale, "disturbance_interval": a.reset_years}.items() if v is not None}
    if a.wet_depth is not None:
        config |= {"wet_rule": "limits", "wet_depth": a.wet_depth, "wet_adults": not a.wet_spares_adults}
    tables, times = [], {}
    for supply, rain in SUPPLY.items():
        if a.supply not in (None, supply):
            continue
        t0 = time.perf_counter()
        ground, cases = setup(spec, a.places, a.stores, a.seeds, years, alpha, a.limits != "average", storms, a.fen_supply, a.flood_days, a.wind, a.flood_years, a.texture, a.peat, a.gauged_floods, a.held_floodplain, a.rain_swing, a.sea_floor, a.rain, a.rock_table, a.evaporation, a.flood_soak, a.flood_river, a.water_steps, a.open_floor, a.sites)
        if a.flood_reach is not None:
            ground.stand_at(a.flood_reach)
        if a.nitrogen:
            n = nitrogen(ground.e.places, ground.covers, ground.rocks)[..., ("low", "middle", "high").index(a.nitrogen)]
            ground.fixed["n_avail"] = ground._columns(n[ground.j, ground.h])[..., None]
        options = config | {"fertility": a.nitrogen and "forclim1994", "storm_adapt": a.storm_adapt}
        ba, stopped, stood, opened = grow(ground, lib, years, rain, a.trees, spec["last"], disturbance=a.disturbance,
                                          **{k: v for k, v in options.items() if v is not None}, **LIMITS[a.limits])
        times[supply] = {"total_s": time.perf_counter() - t0, "water_s": ground.spent}
        tables.append(outcomes(ba, stopped, stood, opened, ground, spec, cases, a.seeds, years, lib.names).assign(supply=supply))
        np.savez_compressed(a.out / f"{supply}.npz", ba=ba, stopped=stopped, stood=stood, opened=opened, index=np.stack(ground.index), place=ground.j,
                            habitat=ground.h, area=ground.e.places.area, taxa=lib.names)
        worst = float(np.abs(ground.e.residual()).max())
        print(f"{supply}: {ground.shape[0]} stands x {ground.shape[1]} runs, {times[supply]['total_s']:.0f} s, of which water "
              f"{times[supply]['water_s']:.0f} s; water unaccounted for {worst:.1e} mm", flush=True)
    drift(ground, years, spec["last"]).to_csv(a.out / "drift.csv", index=False)
    pd.concat(tables).to_csv(a.out / "table.csv", index=False)
    sha = lambda d: subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()  # noqa: E731
    (a.out / "run.json").write_text(json.dumps({"spec": spec, "years": years, "seeds": a.seeds, "trees": a.trees, "limits": a.limits, "fen_supply": a.fen_supply, "flood_days": a.flood_days, "wind": a.wind, "flood_reach": a.flood_reach, "flood_years": a.flood_years or (a.flood_days is None if a.gauged_floods is None else a.gauged_floods), "texture": a.texture, "peat": a.peat, "gauged_floods": a.gauged_floods, "held_floodplain": a.held_floodplain, "rain_swing": a.rain_swing, "rain": a.rain, "rock_table": a.rock_table, "evaporation": a.evaporation, "flood_soak": a.flood_soak, "flood_river": ground.flood_river, "water_steps": a.water_steps, "open_floor": a.open_floor and a.open_floor.name, "sea_floor": a.sea_floor, "weald_config": config, "disturbance": a.disturbance, "storm_adapt": a.storm_adapt, "gdd_scale": a.gdd_scale, "without": a.without, "reset_years": a.reset_years, "nitrogen": a.nitrogen, "seconds": times,
                                                "ms_a_year_per_100_runs": costs(ground, spec), "wold": sha(HERE),
                                                "weald": sha(Path(weald.__file__).parent)}, indent=1))


if __name__ == "__main__":
    main()
