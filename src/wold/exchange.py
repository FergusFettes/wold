"""wold's water as ground for a tree model on a true map, by the contract weald publishes (weald.ground.contract). Imports no tree model.

The trees and the water meet every `block` years: the water of those years is worked with the crowns of the block before, and handed over whole,
each year with its own weather, dryness and wetness. Only the crowns' effect on the water waits."""

import hashlib
import json
import os
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numba as nb
import numpy as np
import requests
from numpy.typing import ArrayLike

from .contract import by_name
from .engine import Engine, Places, storm
from .engine.core import FLOODED, FLUXES
from .engine.gley import GleyRanks, store_gleyed
from .engine.params import (
    CANOPY,
    COVER_TEXTURE,
    DAYS,
    DEEP,
    DEEP_CLAY,
    DEEP_ENDS,
    DEEP_SAND,
    NITROGEN,
    THIN,
    THIN_ROCKS,
    VALUE,
)
from .engine.site import read_cells
from .engine.water import DAILY_SNOW_RULES
from .engine.weather import RUN_OF_YEARS, _trend, draw
from .habitat import P as HABITAT
from .history.climate import box
from .history.coast import Coast
from .history.grown import CENTURY, Grown, lasting, some
from .history.peat import BOG_M, SOIL_M
from .history.peat import ground as peaty
from .history.start import to_channel
from .rivernet import net, square_floods
from .rivers import P as RIVER_PARAMS
from .settings import code, mark
from .sources import AGENT, Raw
from .sources.climate import DAYS as MONTHS
from .sources.climate import (
    EVAPORATION,
    USUAL,
    _heights,
    asked_by,
    penman_monteith,
    steam,
    sun_drivers,
)
from .sources.ground import (
    BEDROCK,
    DEPTH_CLASS,
    DRIFT_UNITS,
    ROCK_UNITS,
    SUPERFICIAL,
    SUPERFICIAL_BASE,
    bare_chalk,
)
from .sources.records import haduk_years
from .store import Tile, fetch, is_remote, load_manifest

CELL_M = 1000
LEVEL_YEARS = 10  # the trees meet the mean water level of this many years
RECORD = (1971, 2010)  # recorded years to deal from; every field the Met Office's grid needs for evaporation has them
OUTLIER_M = 150_000.0  # how far the outermost islands may take their good and bad years from
ROOTED_M = 1.5  # soil deeper than this holds no more water for trees
PEAT_BASE = SUPERFICIAL_BASE[SUPERFICIAL.index("peat")]  # 0 acid to 1 calcareous
NITROGEN_LEVELS = ("low", "middle", "high")
GLEY_RULES = ("mapped", "likely")
AMPLE = 1e6  # kg N/ha a year, more than any tree could want; not infinite, for means over classes are taken of it


@dataclass(frozen=True)
class Window:
    """Part of the national map: rows from the north, columns from the west. `NY`, `NX` are those of the whole map."""

    ny: int
    nx: int
    y0: int
    x0: int
    NY: int
    NX: int
    land: np.ndarray
    cell_m: float = CELL_M
    halo: int = 0

    @property
    def shape(self):
        return self.ny, self.nx

    @property
    def cell_area(self):
        return self.cell_m**2

    def global_cells(self):
        return ((np.arange(self.ny)[:, None] + self.y0) * self.NX + np.arange(self.nx) + self.x0).astype(np.uint32)

    def land_mask(self):
        return self.land


@dataclass(frozen=True)
class Kind:
    """A habitat, by the names weald gives a site class."""

    name: str
    wetness: float
    treeless: bool
    flood_days: float
    scour: float
    base_status: float | None = None
    soil_depth: float | None = None


@nb.njit(cache=True, parallel=True)
def _mean_level(depth, total, oldest, new, mean, years) -> None:
    """Put this year's `depth` to water in `new`, change the `total` over the last `years` by it and by the `oldest` that falls out, if any, and give their `mean`. No water table counts as twice the rooted depth."""
    for i in nb.prange(len(depth)):
        for h in range(depth.shape[1]):
            for m in range(depth.shape[2]):
                v = depth[i, h, m]
                new[i, h, m] = ROOTED_M * 2 if np.isnan(v) else v
                total[i, h, m] += new[i, h, m]
                if len(oldest):
                    total[i, h, m] -= oldest[i, h, m]
                mean[i, h, m] = total[i, h, m] / years


def manifest_mark(store: str | Path) -> str:
    """The `mark` of a store's manifest, the same whether the store lies here or on the web."""
    if not is_remote(store):
        return mark(Path(store) / "open" / "manifest.json")
    r = requests.get(f"{str(store).rstrip('/')}/open/manifest.json", headers=AGENT, timeout=60)
    r.raise_for_status()
    return hashlib.sha256(hashlib.sha256(r.content).digest()).hexdigest()[:16]


MEMORY = "wold-memory/1"


def write_memory(path: str | Path, settings: dict, year: int, plain: dict, arrays: dict[str, np.ndarray]) -> None:
    """One file of what a ground remembers, swapped in whole, so that a crash midway leaves the last."""
    path = Path(path)
    said = {"format": MEMORY, "year": int(year), "settings": _placeless(settings), "code": code(), **plain}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, said=np.array(json.dumps(said)), **arrays)
    os.replace(tmp, path)


def read_memory(path: str | Path, settings: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """What `write_memory` wrote, refused where the ground that asks is another."""
    with np.load(path) as z:
        said, arrays = json.loads(str(z["said"])), {k: z[k] for k in z.files if k != "said"}
    if said.get("format") != MEMORY:
        raise ValueError(f"{path}: not the memory of a ground as this wold keeps it")
    was, now = said["settings"], _placeless(settings)
    if was != now:
        raise ValueError(f"{path}: saved from another ground; not the same: {', '.join(_odd(was, now))}")
    return said, arrays


def gley_share(fields, at, fallback=None):
    """Use the square where the finer soil map has a gap. Omit wholly unknown shares."""
    if "gleyed_share" not in fields:
        return fallback
    share = fields["gleyed_share"][at]
    known = np.isfinite(share)
    if not known.any():
        return fallback
    return np.where(known, share, 0.0 if fallback is None else fallback).clip(0, 1)


def anchorage(ground, bog, peat_known):
    """Weald's gales rule applies group B to the gleyed share and creg_soil to the rest.
    Use bog as a proxy for group D (Nicoll 2006, Sitka spruce, weald rates.CREG_SOIL).
    Peat replaces the underlying mineral ground. No inference from water level or acidity.
    """
    out = {}
    if ground.gley is not None:
        out["gleyed"] = ground._lay(np.where(bog, 0.0, ground.gley[:, None]))
    if peat_known:
        factor = np.ones((*ground.grid.shape, len(ground.classes)), "f4")
        factor[ground.at] = np.where(bog, 156.7 / 162.0, 1.0)
        out["creg_soil"] = factor
    return out


def _placeless(v):
    """Settings as they come back from a file, without the places of files: the same content is the same ground wherever it lies."""
    if isinstance(v, dict):
        return {str(k): _placeless(x) for k, x in v.items() if k != "path"}
    return [_placeless(x) for x in v] if isinstance(v, (list, tuple)) else json.loads(json.dumps(v, default=lambda x: x.item()))


def _odd(a, b, name: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [n for k in sorted(a.keys() | b.keys()) for n in _odd(a.get(k), b.get(k), f"{name}.{k}".lstrip("."))]
    return [] if a == b else [name]


def _told(fields: dict, by: str | None, given: bool) -> str:
    """Which evaporation of a store's to read for a run by `by`. With its weather `given` the store's only tells mapped bog from fen, and one without the sun may do that by warmth."""
    told = by if by in EVAPORATION else USUAL
    if given and told == "sun" and "pet_sun" not in fields:
        warnings.warn("the store has no evaporation by the sun, so mapped peat is told bog from fen by warmth: `wold sun STORE --out OUT` makes one that has it", stacklevel=3)
        return "warmth"
    return told


class MapGround:
    """The ground of a window of a national store, `bounds` in metres on the National Grid. `weather(year, rows, columns)` gives a year's tas, pr and pet,
    (cells, 12), at cells of the national map; without it every year is the store's average. `block`: years between meetings, and the most `forcing` may be
    asked for at once. `grown`: peat and sea that change each century, in place of today's peat. `rivers`: the national river lines (`wold rivers`); with them low ground
    takes from its stream no more than comes down it, without them as much as it wants. `shore`, with `rivers`: the riverbank's water stands at the river's own level, and where the
    tide reaches, no water table falls below the sea; with `grown` both follow the century's sea, along the rivers that its high water reaches. If not said it is on for today's ground with
    `rivers`, and off with `grown`, where it moves little; today's ground without `rivers` cannot have it, and says so when its water is first worked. `coast`: a square turns to water in the century
    that the sea takes it, and to land when it leaves; for a store with the drowned land in it (history.drowned), and only with `grown`, which tells the age. `worked`: the years
    of each century that are worked; the rest are those again, in the same order, with the crowns they had.
    `held`: one century in so many is worked, and stands for those after it, its climate, peat and sea too. A bog covers its square but for the bank and the floodplain and keeps the
    water of open bog whatever stands on it; a fen lies on the floodplain. Under a bog that grew, trees meet the acidity of peat and, as `n_avail`, kg N/ha a year, a bog's `nitrogen`: "low", "middle"
    or "high". Elsewhere `n_avail` is AMPLE: nothing is said of it.
    On today's ground, bog classes take the acidity of peat unless `bog_soil=False` leaves the stored value in place. Today's ground supplies no `n_avail`.
    For storms the soil map supplies `gleyed` where known (zero in gaps). With `bog_soil`, mapped or grown bog replaces gley and takes deep peat anchorage (`creg_soil`).
    Without `bog_soil` trees on a bog that grew meet its water alone, and the rock's acidity: to tell what the soil does.
    With peat grown in parts of a square, bog is a class of its own, the last: it takes the share of its parts from the ground that is neither bank, floodplain nor water, each class
    in proportion, and has the peat and the open bog's water of the middle one of its wet parts, the drier of two; roots reach the slopes' own soil under thin peat. `site_fraction` then changes with the century.
    `storms`: a seed; each year then has its strongest gust (engine.storm), `gust`, by the storm climate of today, and the place's 50-year gust, `gust_50`. One storm covers
    the whole window. Kent and East Anglia past the wind map's east edge, and Shetland past its north, take the wind at the edge. `gust_rise`, `gust_shelter` and
    `gust_shake_wind` shape that 50-year gust as `rise`, `shelter` and `shake_wind` of storm.fifty_year_gust do (a frozen candidate stands in experiments/midas_gusts.yaml); without them the storm rule's own numbers.
    `river_floods`, with `rivers`: bank and floodplain stand under water for the days a year that the largest river in their square is over its natural bank, by the bare chalk, runoff
    and floodplain of its whole basin (rivers.flood_days, fitted on English gauges), in place of one number for every river. Squares whose river drains under 10 km2 keep that number.
    Also gives April to September days separately as flood_days_apr_sep, using the same winter share for every river.
    `sunshine`: also the sun on a level surface, MJ/m2/day: `rsds`, the mean of the year, and `rsds_month`, by month. Today's, the same in every year and century.
    `sweet`: a file with `sweet_share`, (ages, rows, columns) of the national map, at each `age`, years before 1950 (experiments/sweet_ground.py). Then `sweet_share`, by class: the
    share of its ground still at pH 5 or over, in that century, or today without `grown`; none of a bog, nor of water. It only tells the trees; `base_status` stays as it is.
    `deep`: on slopes whose rock lies bare of drift roots draw on the rock's water too, as measured (engine.params.DEEP), however thin the soil: chalk so far, the north's lent Hampshire's numbers. With other rocks
    not yet counted a map of many rocks shows an edge at the chalk that the rule partly made: for windows on chalk only.
    "low" or "high": clay and sand too, at either end of what was measured, with one store under crowns and a lesser under grass (engine.params.DEEP_ENDS).
    `thin`: True scales bare chalk and bare limestone slopes by the soil parent material map's class (engine.params.THIN), less with slope as ever; requires `deep`, for thin soil on chalk without the rock's water is drier than chalk is.
    "mapped" applies the same class scaling to all non-peat mineral slopes (keeping riverbanks, floodplains, water and peat as stored) and does not require `deep`, though bare chalk without `deep` goes drier than measured (experiments/thin_soils.yaml, experiments/soil_depth_panel.yaml).
    Limestone's own water is not counted, so its trees go drier by it. The store must have been cut with `depth_class`.
    `gley_rule`: "mapped" (default) passes `gleyed_share` from the store where present. "likely" computes each mineral square's likely gleyed share via `engine.gley.likely_gleyed` from the store's `part_slope` (with `slope` fallback where all parts are NaN), using `gley_ranks` if given or ranks built over the whole store; peat and unknown cells take 0 and bog classes keep 0 under `anchorage`. Changes no water in wold (experiments/gley_panel.yaml).
    `yearly_level`: `water_depth` is each year's own level by month, not the mean of its last LEVEL_YEARS; `water_depth_years` is then handed over too, by square: the years in that mean, 1.
    `every`: one square in each `every` by `every`, the middle one, is worked, and stands for them all: the grid's cells are that much wider. A cell keeps the ground, soil and
    climate of a true square, so the country's shares hold but for the luck of the draw, while a small island or lake is drawn or missed whole. `squares` has the rows and columns
    of those worked on the national map of 1 km, for `Dealt`, `aged` and `Grown.read`. For quick looks.
    `peat_evaporation`: "own" lets the bogs of `grown` keep the evaporation they were grown on where the weather has another, which must then bring it beside its own (`aged(..., peat_evaporation=...)`). Bog drinks from
    its own water table, so nothing else changes. The rest goes by the weather: soil, wood, `pet`, and the fens, which share the floodplain's water. Without it such peat is refused.
    `evaporation`: "warmth" or "sun", the store's to run on when no `weather` is given; a weather brings its own.
    `bog_water`: on where `rivers` are given, unless False is asked for. Today's mapped bog keeps the water of open bog whatever stands on it, as a grown one does; without it trees meet it as dry ground. And what a bog sheds, mapped or grown, goes to its stream
    in place of what its slopes would give without it: the rest of the square is worked on its own land alone. Mapped bog needs `rivers`, for its distance to a stream. What trees do to a bog's water is not told.
    `squares`, in place of `every`: whole numbers, (rows, columns, 2), the row and column on the national map of the square that stands for each cell of a grid, -1 where a cell is empty, which is then
    water; each cell is `square_m` wide. The grid need not lie as the land does, so its places say nothing of who is beside whom: streams go by the national map. No square may stand twice."""

    @by_name
    def __init__(self, store: str | Path, bounds: Sequence[float], *, block: int = 1, weather: Callable | None = None, water_steps: int = 4, grown: Grown | None = None, rivers: Path | None = None, coast: Coast | None = None, worked: int = 100, held: int = 1, storms: int | None = None, nitrogen: str = "middle", bog_soil: bool = True, sunshine: bool = False, every: int = 1, shore: bool | None = None, sweet: Path | None = None, deep: bool | str = False, yearly_level: bool = False, squares: np.ndarray | None = None, square_m: float = 4 * CELL_M, thin: bool | str = False, peat_evaporation: str | None = None, evaporation: str | None = None, bog_water: bool | None = None, gust_rise: float | None = None, gust_shelter: float = 0.0, gust_shake_wind: float | None = None, river_floods: bool = False, gley_rule: str = "mapped", gley_ranks: Path | None = None, **engine):
        self.dry_shore = shore is None and rivers is None and grown is None
        shore = shore if shore is not None else rivers is not None and grown is None
        bog_water = bog_water if bog_water is not None else rivers is not None
        if not (isinstance(thin, bool) or thin == "mapped"):
            raise ValueError(f"thin is False, True or 'mapped', not {thin!r}")
        if gley_rule not in GLEY_RULES:
            raise ValueError(f"unknown gley_rule {gley_rule!r}; choose from {GLEY_RULES}")
        if gley_ranks is not None and gley_rule != "likely":
            raise ValueError("`gley_ranks` is only used with gley_rule='likely'")
        if (gust_rise is not None or gust_shelter or gust_shake_wind is not None) and storms is None:
            raise ValueError("`gust_rise`, `gust_shelter` and `gust_shake_wind` shape the gusts: give `storms`")
        if gust_rise is not None and not gust_rise > 0:
            raise ValueError("`gust_rise` is a multiple of the wind map, above none")
        if not 0 <= gust_shelter <= 1:
            raise ValueError("`gust_shelter` is the shelter of hollows, a fraction between none and one")
        if river_floods and rivers is None:
            raise ValueError("`river_floods` are read off the river lines: give `rivers`")
        self._how = {"bounds": [float(v) for v in bounds], "block": block, "water_steps": water_steps, "worked": worked, "held": held, "storms": storms, "nitrogen": nitrogen, **({} if bog_soil else {"bog_soil": False}), **({"sunshine": True} if sunshine else {}), **({"every": every} if every != 1 else {}), **({"shore": True} if shore else {}), **({"deep": deep} if deep else {}), **({"yearly_level": True} if yearly_level else {}), **({"peat_evaporation": peat_evaporation} if peat_evaporation else {}), **({"thin": thin} if thin else {}), **({"evaporation": evaporation or USUAL} if weather is None and (evaporation or USUAL) != "warmth" else {}), **({"bog_water": True} if bog_water else {}), **({} if squares is None else {"square_m": float(square_m)}), **({"gust_rise": float(gust_rise)} if gust_rise is not None else {}), **({"gust_shelter": float(gust_shelter)} if gust_shelter else {}), **({"gust_shake_wind": float(gust_shake_wind)} if gust_shake_wind is not None else {}), **({"river_floods": True} if river_floods else {}), **({"gley_rule": gley_rule} if gley_rule != "mapped" else {}), **engine}
        self._given = {"store": store, "weather": weather, "grown": grown, "rivers": rivers, "coast": coast, "sweet": sweet, "squares": squares, "gley_ranks": gley_ranks}
        m = load_manifest(store, "open")
        west, south, east, north = m["bounds"]
        if isinstance(weather, _AverageYear) and weather.store_mark != mark(m):
            raise ValueError("average weather was made for another store")
        if m["res"] != CELL_M:
            raise ValueError(f"the store's cells are {m['res']} m, not {CELL_M}")
        by = (evaporation or USUAL) if weather is None else getattr(weather, "evaporation", None)
        if evaporation not in (None, by):
            raise ValueError(f"the ground is asked for evaporation by {evaporation}, and its weather has it by {by or 'a rule it does not name'}")
        f = fetch(bounds, "open", store).fields
        told = _told(f, by, weather is not None)
        self.evaporation, f = by, asked_by(f, told)
        y0, x0 = int((north - bounds[3]) // CELL_M), int((bounds[0] - west) // CELL_M)
        if every < 1 or y0 % every or x0 % every:
            raise ValueError(f"a window worked one square in {every} by {every} begins at a multiple of that from the map's north west corner, not at row {y0}, column {x0}")
        if every > 1:
            f = {k: v[every // 2 :: every, every // 2 :: every] for k, v in f.items()}
        if squares is not None:
            at_map = self._named(squares, every, (y0, x0), f["pr"].shape[:2])
            empty = at_map[0] < 0
            there = tuple(np.where(empty, 0, v - o) for v, o in zip(at_map, (y0, x0), strict=True))
            f = {k: np.where(empty.reshape(empty.shape + (1,) * (v.ndim - 2)), np.nan if v.dtype.kind == "f" else 0, v[there]).astype(v.dtype) for k, v in f.items()}
        share = np.nan_to_num(f["site_fraction[class]"])
        self.classes = tuple(Kind(c["name"], c["wetness"], c["treeless"], c["flood_days"], c["scour"]) for c in m["classes"])
        dry = [not c.treeless for c in self.classes]
        land = (share[..., dry].sum(-1) > 0) & np.isfinite(f["pr"]).all(-1)
        wide = CELL_M * every
        self.grid = Window(*land.shape, y0 // every, x0 // every, int((north - south) // wide), int((east - west) // wide), land, wide)
        self.block, self.at, self.weather = block, np.nonzero(land), weather
        self.pet_form = {"warmth": "runs", "sun": "sun"}.get(by)  # weald's name for the evaporation its drought line was fitted on; None: another, or not known
        if peat_evaporation not in (None, "own"):
            raise ValueError(f"peat_evaporation is 'own' or not given, not {peat_evaporation!r}")
        if peat_evaporation and grown is None:
            raise ValueError("peat_evaporation needs `grown`")
        peat_by = None if grown is None else grown.evaporation or "warmth"
        self.peat_pet = "pet_peat" if peat_evaporation and by != peat_by else "pet"
        if self.peat_pet == "pet_peat" and getattr(weather, "peat_evaporation", None) != peat_by:
            raise ValueError(f"the peat keeps evaporation by {peat_by}, and the weather brings none by {peat_by} beside its own: aged(..., peat_evaporation={peat_by!r})")
        if grown is not None and not peat_evaporation and by not in (None, peat_by):
            raise ValueError(f"the peat was grown on evaporation by {peat_by}, and the {'weather' if weather is not None else 'ground'} has it by {by}; peat_evaporation='own' lets each keep its own, with a weather by aged(..., peat_evaporation={peat_by!r}); evaporation={peat_by!r} has all by the one")
        near = tuple(v * every + every // 2 for v in self.at)
        if squares is not None:
            self.grid = Window(*land.shape, 0, 0, *land.shape, land, square_m)
            near = at_map[0][self.at] - y0, at_map[1][self.at] - x0
        self.squares = near[0] + y0, near[1] + x0
        p, self.fields = read_cells(store, bounds, *near, **({} if told == USUAL else {"evaporation": told}))
        thinner = np.ones(p.area.shape)
        if thin:
            if thin != "mapped" and not deep:
                raise ValueError("thin soil on chalk needs the rock's water too: give `deep`")
            if "depth_class" not in f:
                raise ValueError("the store has no depth_class: cut it again with it")
            most = HABITAT["soil_max_m"]
            level = np.array([THIN.get(k, most) for k in DEPTH_CLASS])[np.nan_to_num(f["depth_class"][self.at]).astype(int)] / most
            cover_idx = np.nan_to_num(f["superficial_class"][self.at], nan=-1)
            if thin == "mapped":
                on = cover_idx != SUPERFICIAL.index("peat")
            else:
                on = (cover_idx == SUPERFICIAL.index("none_mapped")) & np.isin(np.nan_to_num(f["bedrock_class"][self.at], nan=-1), [BEDROCK.index(k) for k in THIN_ROCKS])
            thinner = np.where(on[:, None] & ~np.isin(p.habitats, ("water", *FLOODED)), level[:, None], 1.0)
            p = replace(p, soil_depth=p.soil_depth * thinner)
        if deep:
            bare_rock = np.nan_to_num(f["superficial_class"][self.at], nan=-1) == SUPERFICIAL.index("none_mapped")
            free, store_mm = np.array([DEEP.get(r, (0.0, 0.0)) if b else (0.0, 0.0) for r, b in zip(p.rock, bare_rock, strict=True)]).reshape(-1, 2).T
            slopes = ~np.isin(p.habitats, ("water", *FLOODED))
            under = np.stack([free, store_mm] * 2)  # under crowns, then under grass; mm given in full, then held
            if deep is not True:
                if deep not in DEEP_ENDS:
                    raise ValueError(f"deep is True, for chalk alone, or one of {', '.join(DEEP_ENDS)}, not {deep!r}")
                rock, drift = (np.nan_to_num(f[k][self.at]).astype(int) for k in ("rock_unit", "drift_unit"))
                for name, (rocks, drifts) in (("clay", DEEP_CLAY), ("sand", DEEP_SAND)):
                    on = (bare_rock & (drift == 0) & np.isin(rock, [ROCK_UNITS.index(u) for u in rocks])) | np.isin(drift, [DRIFT_UNITS.index(u) for u in drifts])
                    under[:, on] = np.array(DEEP_ENDS[deep][name])[:, None]
            free, store_mm, *grass = (v[:, None] * slopes for v in under)
            p = replace(p, deep=store_mm, deep_free=free, deep_grass=None if deep is True else np.stack(grass, -1))
        how = {"steps": {"simple": water_steps, "detailed": water_steps}, "level": "start" if water_steps == 1 else "mean"}
        self.under_bog = ~np.isin(p.habitats, FLOODED) & np.array(dry)
        self.grown, self.age, self.head = grown, None, None
        if grown is not None:
            low = np.array(p.habitats) == "floodplain"
            p = replace(p, bog=np.zeros(p.area.shape, bool), fen=np.zeros(len(p.names), bool))
            self.low, self.bare = low, (p.soil_depth.copy(), p.texture.copy())
            self.parted, wet = grown.way is not None, grown.bog >= BOG_M
            self.bogs = np.flatnonzero(wet.any((0, 2)) if self.parted else wet.any(0))
            if not len(self.bogs):
                self.bogs = np.array([0])  # an engine needs a place; this one is never read
            opened = some(grown.open, self.bogs)
            # The peat archive predates snow exposure. Use the same heights and topographic lift as the mineral ground.
            if p.elevation is not None:
                opened = replace(opened, elevation=p.elevation[self.bogs])
            if p.hill_lift is not None:
                if p.hill_lift.ndim == 2:
                    of = p.area * self.under_bog
                    w_bog = of.sum(1)
                    hl_bog = np.where(w_bog > 0, (np.nan_to_num(p.hill_lift) * of).sum(1) / np.maximum(w_bog, 1e-9), np.nan_to_num(p.hill_lift).mean(1))
                    opened = replace(opened, hill_lift=hl_bog[self.bogs, None])
                else:
                    opened = replace(opened, hill_lift=p.hill_lift[self.bogs])
            if engine.get("rock_table") and p.rock is not None:
                # Grown peat stores no rock. Select the list by hand because some slices only arrays.
                opened = replace(opened, rock=[p.rock[i] for i in self.bogs])
        self.mire, self.whole, self.bog_water = None, p.area, bog_water
        if bog_water and grown is None and p.bog is not None:
            on = (p.bog if p.bog.ndim > 1 else p.bog[:, None]) & self.under_bog & (p.area > 0)
            self.bogs, self.wet = np.flatnonzero(on.any(1)), on.any(1)
            if len(self.bogs):
                if rivers is None:
                    raise ValueError("bog_water on mapped bog needs `rivers`, which tell how far it lies from a stream")
                opened, self.on_bog = self._mapped(p, on, rivers), on
        if grown is not None or bog_water and p.bog is not None and len(self.bogs):
            # Only the main engine routes rivers. The bog keeps its open cover and one free step.
            mire_options = {k: v for k, v in engine.items() if k not in ("net", "net_land", "cover", "free_steps")}
            self._mire_options = bool(mire_options)
            self.mire = Engine(opened, ["detailed"], ["simple"], ["off"], cover="grass", free_steps=1, **how, **mire_options)
            self.mire._open = np.full_like(self.mire._open, CANOPY["grass"][1])
        if shore and rivers is None:
            raise ValueError("a shore needs `rivers`, which say what comes down to it")
        self.shore, self.passes, table = shore, None, "simple"
        if shore and grown is not None and grown.sea is not None:  # the mean sea over each stream today, m; a stream behind the coast stands no lower than the sea
            under = np.minimum((p.area * p.height).sum(-1) - self.fields["elevation"] / np.maximum(self.fields["land_fraction"], 1e-3), 0.0)
            self.mean_sea = under if p.sea is None else np.where(np.isfinite(p.sea), p.sea, under)
        if rivers is not None:
            with np.load(rivers) as z:
                n = net({k: z[k] for k in ("cell", "down", "area_km2", "flow")}, *self.squares, np.nan_to_num(f["elevation"])[self.at])
            dry_land = np.maximum(share[self.at][:, dry].sum(-1), 1e-3)
            self.passes, self.comes, table = n.passes, n.enters / dry_land[:, None], "limited" if shore else "lent"
            how |= {"net": n, "net_land": dry_land}
            self.dry_land = dry_land
        self.parted = grown is not None and grown.way is not None
        if nitrogen not in NITROGEN_LEVELS:
            raise ValueError(f"nitrogen is one of {', '.join(NITROGEN_LEVELS)}, not {nitrogen!r}")
        self.bog_soil = bog_soil
        self.bog_nitrogen = NITROGEN["bog"][NITROGEN_LEVELS.index(nitrogen)]
        if not 0 < worked <= 100 or held < 1:
            raise ValueError("a century has 1 to 100 years to work, and is held for at least itself")
        self.held, self.worked, self.kept, self.kept_year, self.kept_of, self.turned = held, worked, {}, {}, None, None
        self.under = None if coast is None else (coast, tuple(slice(o + every // 2, o + n * every, every) for o, n in zip((y0, x0), land.shape, strict=True)))
        if squares is not None and coast is not None:
            self.under = coast, tuple(np.maximum(v, 0) for v in at_map)
        if coast is not None and grown is None:
            raise ValueError("a coast that moves needs `grown`, which tells the age")
        self.engine = Engine(p, ["simple"], [table], ["on"], **how, **engine)
        if rivers is not None:
            self.engine.free = self.passes.copy()
        if self.mire is not None and grown is None:
            self._give_way(on)
        water = np.zeros((*land.shape, len(self.classes)))  # open sea and squares without data are water
        water[..., dry.index(False)] = 1
        self.share = np.where(land[..., None], share / np.maximum(share.sum(-1, keepdims=True), 1e-9), water).astype("f4")
        by_class = lambda k: np.broadcast_to([getattr(c, k) for c in self.classes], self.share.shape).astype("f4")  # noqa: E731
        self.slow = {"site_fraction": self.share, "soil_depth": np.nan_to_num(f["soil_depth[class]"]).astype("f4"), "base_status": np.nan_to_num(f["base_status[class]"], nan=0.5).astype("f4"),
                     "flood_days": by_class("flood_days"), "scour": by_class("scour"), "soil_maturity": np.full(land.shape, 1000, "f4"), "canopy_loss": np.zeros(land.shape, "f4")}
        if river_floods:
            self._flood(store, m, rivers)
        self.slow["soil_depth"][self.at] *= thinner
        self.rock_base = self.slow["base_status"][self.at]
        bog = np.broadcast_to(False, p.area.shape) if p.bog is None else p.bog
        if bog.ndim == 1:
            bog = np.broadcast_to(bog[:, None], p.area.shape)
        if gley_rule == "likely":
            self.gley = self._likely_gley(store, f, told, gley_ranks)
        else:
            self.gley = gley_share(f, self.at)
        self.mapped_bog = bog & self.under_bog if grown is None and bog_soil else None
        if grown is None:
            self.slow |= anchorage(self, bog & self.under_bog & bog_soil, p.bog is not None and bog_soil)
        if self.mapped_bog is not None:
            self.slow["base_status"][self.at] = np.where(self.mapped_bog, PEAT_BASE, self.rock_base)
        self.sweet = None
        if sweet is not None:
            with np.load(sweet) as z:
                order = np.argsort(z["age"])
                self.sweet = z["age"][order].astype(float), np.nan_to_num(z["sweet_share"][order][:, self.squares[0], self.squares[1]])
            self.slow["sweet_share"] = self._sweet(0.0, bog)
        if sunshine:
            sun = f["rsds"][self.at]
            if not np.isfinite(sun).all():
                raise ValueError(f"the store has no sunshine on {(~np.isfinite(sun)).any(-1).sum()} of {len(sun)} land squares")
            self.slow |= {"rsds": self._lay(sun @ MONTHS / MONTHS.sum()), "rsds_month": self._lay(sun)}
        self.high = np.nan_to_num(f["elevation"]).astype("f4")
        self.storms, self.fifty = storms, None
        if storms is not None:
            if "hill_lift[class]" not in f:
                raise ValueError("the store has no hill lift: cut it again")
            top, right = (storm.GRID_M * (n - 1) for n in storm.WIND_MAP.shape)
            x, y = west + (self.squares[1] + 0.5) * CELL_M, north - (self.squares[0] + 0.5) * CELL_M
            self.fifty = storm.fifty_year_gust(np.minimum(x, right)[:, None], np.minimum(y, top)[:, None], np.nan_to_num(f["hill_lift[class]"][self.at]), rise=gust_rise, shelter=gust_shelter, shake_wind=gust_shake_wind)
            self.slow["gust_50"] = self._lay(self.fifty)
        self.done, self.last, self.crowns, self.levels, self.level_sum = {}, None, {}, deque(), None
        self.level_years = 1 if yearly_level else LEVEL_YEARS
        if self.parted:
            self._part_ground()
        if river_floods:
            summer = self.slow["flood_days"] * (1 - RIVER_PARAMS["flood_winter_share"])
            for k, kind in enumerate(self.classes):
                if kind.name == "water":
                    summer[..., k] = MONTHS[3:9].sum()
            self.slow["flood_days_apr_sep"] = summer

    def _likely_gley(self, store: str | Path, f: dict, told: str, gley_ranks: Path | None) -> np.ndarray:
        """Likely gleyed share on each land cell of the window from `engine.gley.likely_gleyed`, 0 on peat or unknown ground."""
        ranks = GleyRanks.from_store(store, evaporation=told) if gley_ranks is None else GleyRanks.read(gley_ranks)
        sub = {k: f[k][self.at] for k in ("drift_unit", "rock_unit", "pr", "pet", "part_slope", "slope") if k in f}
        share = store_gleyed(ranks, sub)
        return np.where(np.isfinite(share), share, 0.0).clip(0, 1)

    def _flood(self, store: str | Path, m: dict, rivers: Path) -> None:
        """Give bank and floodplain the flood days of the largest river in their square, in place of the one number of their class. Its basin may reach past the window, so the whole map is read."""
        whole = fetch(m["bounds"], "open", store, groups=("static", "habitat")).fields
        ground = {k: whole[k] for k in ("bedrock_class", "superficial_class")}
        chalk = np.where(np.isfinite(ground["bedrock_class"]), bare_chalk({k: np.nan_to_num(v).astype(int) for k, v in ground.items()}), np.nan)
        with np.load(rivers) as z:
            lines = {k: z[k] for k in ("cell", "down", "area_km2", "flow")}
        plain = [c.name for c in self.classes].index("floodplain")
        self.river_days = square_floods(lines, *self.squares, chalk, whole["site_fraction[class]"][..., plain])
        told = np.isfinite(self.river_days)
        for k in np.flatnonzero(np.isin([c.name for c in self.classes], FLOODED)):
            self.slow["flood_days"][self.at[0][told], self.at[1][told], k] = self.river_days[told]

    def _mapped(self, p, on: np.ndarray, rivers: Path):
        """Today's mapped bog, `on` by square and class, as one flat piece of open bog a square, the ground that grown bog has."""
        b, of = self.bogs, (p.area * on)[self.bogs]
        mean = lambda v: ((np.nan_to_num(v[b]) * of).sum(1) / of.sum(1))[:, None]  # noqa: E731
        one = np.ones((len(b), 1))
        lift = None if p.hill_lift is None else p.hill_lift[b] if p.hill_lift.ndim == 1 else mean(p.hill_lift)
        tan = np.tan(np.radians(np.nan_to_num(np.asarray(self.fields["slope"][b], float))))[:, None] if "slope" in self.fields else 0 * one
        return Places([p.names[i] for i in b], ["lower_slope"], one, np.maximum(mean(p.soil_depth), BOG_M), one * 5.0, one * 0, np.full(one.shape, COVER_TEXTURE["peat"]), bog=np.ones(len(b), bool),
                      to_channel=to_channel(rivers, np.stack(self.squares, 1)[b]), slope=tan, elevation=None if p.elevation is None else p.elevation[b], hill_lift=lift, rock=None if p.rock is None else [p.rock[i] for i in b])

    def _give_way(self, bog: np.ndarray) -> None:
        """Take bog's land from the main engine, for the bog's own works it: `bog` is its share of each class, (squares, classes). What is left is worked as the whole
        of its square, so its table takes the rain of that ground alone. `bog_part` turns mm over the bog to mm over the land whose stream this is."""
        gone, all_of = self.whole * bog, self.whole.sum(1)
        part = gone.sum(1) / np.maximum(all_of, 1e-9)
        left = np.where((self.whole - gone).sum(1) > 1e-9, 1 - part, 0.0)
        over = np.where(left > 0, left, 1.0)  # a square that is all bog has a stream still
        self.bog_part = part / over
        self._land(np.where(part[:, None] > 0, (self.whole - gone) * (left > 0)[:, None] / over[:, None], self.whole))
        if self.passes is not None:
            self.engine.net_land, self.beside = self.dry_land * over, over

    def _land(self, area: np.ndarray) -> None:
        """Let the main engine work `area` of its ground, (squares, classes), as part of the whole: the table, the plain and what holds water up stay those of the whole square."""
        e = self.engine
        was, now = e.stored(), e.ground.area.shape
        e.ground = replace(e.ground, area=np.broadcast_to(self.whole, now))
        e._derive()
        e.ground = replace(e.ground, area=np.broadcast_to(area, now).copy())
        e.books[..., FLUXES.index("edited")] += e.stored() - was

    def settings(self) -> dict:
        """What this ground runs by, as plain values: `how`, the options, and `given`, a mark of each thing it was handed, with the place of each file
        and the label of the peat, to be shown with the run."""
        given = {}
        for k, v in self._given.items():
            if v is None:
                continue
            if k == "store":
                given[k] = {"path": str(v), "mark": manifest_mark(v)}
            elif k == "weather":
                given[k] = v.settings() if hasattr(v, "settings") else {"mark": "not known: a function of the caller's"}
            else:
                given[k] = {"mark": mark(Path(v) if k in ("rivers", "gley_ranks") else v)} | ({"path": str(v)} if k in ("rivers", "gley_ranks") else {}) | ({"label": v.label} if k == "grown" and v.label else {})
        return {"how": self._how, "given": given}

    @classmethod
    def again(cls, settings: dict, weather: Callable | None = None, grown: Grown | None = None, coast: Coast | None = None, store: str | Path | None = None, rivers: Path | None = None, gley_ranks: Path | None = None) -> "MapGround":
        """The ground of a run whose `settings` were kept. What was handed over then must be handed over again, all but files that still lie where they did, and must be the same."""
        was = settings["given"]
        new = {"weather": weather, "grown": grown, "coast": coast, "store": store or was["store"]["path"], "rivers": rivers or was.get("rivers", {}).get("path"), "gley_ranks": gley_ranks or was.get("gley_ranks", {}).get("path")}
        if odd := [k for k, v in new.items() if (v is None) != (k not in was)]:
            raise ValueError(f"the run had {', '.join(sorted(was))}; see to {', '.join(odd)}")
        how = {"shore": False, "bog_water": False} | ({"evaporation": "warmth"} if weather is None else {}) | settings["how"]  # written down only where the shore or the bogs' water was on, and the evaporation not by warmth
        out = cls(new.pop("store"), how.pop("bounds"), **new, **how)
        now = out.settings()["given"]
        if odd := [k for k in was if {**now[k], "path": 0} != {**was[k], "path": 0}]:
            raise ValueError(f"not what the run had: {', '.join(odd)}")
        return out

    @property
    def corner(self) -> tuple[float, float, float] | None:
        """West and north edge of the window and the width of a cell, m on the National Grid; None where cells were named one by one and lie nowhere."""
        return None if self._given["squares"] is not None else (self._how["bounds"][0], self._how["bounds"][3], self.grid.cell_m)

    @property
    def yearly(self) -> bool:
        """Whether each year waits for the crowns of the year before."""
        return self.block == 1

    def _lay(self, v):
        """Land cells' values, (cells, ...), on the window."""
        out = np.zeros((*self.grid.shape, *v.shape[1:]), "f4")
        out[self.at] = v
        return out

    def static(self) -> dict[str, np.ndarray]:
        dry = np.array([not c.treeless for c in self.classes])
        by_land = self.share * dry / np.maximum((self.share * dry).sum(-1, keepdims=True), 1e-9)
        deep, base = ((self.slow[k] * by_land).sum(-1) for k in ("soil_depth", "base_status"))
        awc = VALUE["awc_mm_m"] * np.minimum(deep, ROOTED_M)
        if self.engine.awc_structure is not None:
            held = self.engine.rooted_capacity(ROOTED_M)
            if self.mire is not None and (self.grown is None or self.turned is not None):
                peat = self.mire.rooted_capacity(ROOTED_M)
                held = self._with_peat({"awc": held}, {"awc": peat[None]})["awc"]
            elif self.parted:  # before the first century the extra class has no land
                held = np.c_[held, np.zeros(len(held))]
            awc[self.at] = (held * by_land[self.at]).sum(-1)
        return {"elevation": self.high, "soil_depth": deep, "base_status": base, "awc": awc}

    @staticmethod
    def _named(squares, every: int, corner: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
        """The rows and the columns that `squares` names, (2, rows, columns), if they can be worked."""
        at = np.asarray(squares)
        if at.ndim != 3 or at.shape[-1] != 2 or at.dtype.kind not in "iu" or every != 1:
            raise ValueError("`squares` are whole numbers, (rows, columns, 2), in place of `every`")
        at = np.moveaxis(at.astype(int), -1, 0)
        empty = (at < 0).any(0)
        at = np.where(empty, -1, at)
        named = at[:, ~empty].T
        if len(np.unique(named, axis=0)) < len(named):
            raise ValueError("a square may stand for one cell only")
        if len(named) and ((named < corner).any() or (named >= np.add(corner, shape)).any()):
            raise ValueError("a square lies outside the bounds")
        return at

    def _part_ground(self) -> None:
        """Give bog a class of its own, with no ground yet."""
        self.classes += (Kind("bog", 1.0, False, 0.0, 0.0),)
        self.bog_parts = lasting(self.grown.bog, BOG_M)
        self.land_share, self.area = self.share, self.whole
        self.share = np.concatenate([self.share, np.zeros((*self.share.shape[:-1], 1), "f4")], -1)
        of = self.area * self.under_bog
        self.slopes = of.sum(1)
        of = of / np.maximum(self.slopes, 1e-9)[:, None]
        self.rock_base = np.c_[self.rock_base, np.full(len(self.rock_base), PEAT_BASE)]
        for k in ("flood_days", "scour"):
            self.slow[k] = np.concatenate([self.slow[k], np.zeros((*self.grid.shape, 1), "f4")], -1)
        self.slope_soil = np.where(self.slopes > 0, (self.bare[0] * of).sum(1), SOIL_M)
        for k, v in (("soil_depth", self.slope_soil), ("base_status", np.full(len(self.slopes), PEAT_BASE))):
            self.slow[k] = np.concatenate([self.slow[k], self._lay(v[:, None])], -1)
        self.slow["site_fraction"] = self.share
        if self.fifty is not None:
            self.fifty = np.c_[self.fifty, np.where(self.slopes > 0, (self.fifty * of).sum(1), self.fifty.mean(1))]
            self.slow["gust_50"] = self._lay(self.fifty)

    def _parts(self, age: int) -> np.ndarray:
        """Turn bog's class to the century that begins at `age`; its peat, m."""
        k = np.flatnonzero(self.grown.age >= age)
        n, parts = len(self.slopes), self.grown.bog.shape[2]
        wet = self.bog_parts[k[-1]] if len(k) else np.zeros((n, parts), bool)
        many = wet.sum(1)
        i = np.argmax(wet.cumsum(1) == (many // 2 + 1)[:, None], 1)  # the middle wet part, the drier of two
        peat = np.where(many > 0, self.grown.bog[k[-1]][np.arange(n), i], 0.0) if len(k) else np.zeros(n)
        of = many / parts
        self.wet, self.bog_share = many > 0, of
        self.areas = np.c_[self.area * np.where(self.under_bog, 1 - of[:, None], 1.0), self.slopes * of]
        gone = np.zeros(self.grid.shape, "f4")
        gone[self.at] = of
        left = self.land_share * np.where(self.under_bog, 1 - gone[..., None], 1.0)
        self.share = np.concatenate([left, (self.land_share * self.under_bog).sum(-1, keepdims=True) * gone[..., None]], -1).astype("f4")
        self.slow = self.slow | {"site_fraction": self.share}
        b = self.bogs
        self.mire.places = replace(self.mire.places, slope=self.grown.tan[b, i[b]][:, None])
        self.mire.reshape(to_channel=self.grown.way[b, i[b]])
        return peat

    def _sweet(self, age: float, bog: np.ndarray) -> np.ndarray:
        """The share of sweet ground at `age`, by class; none where `bog`, (squares, classes), nor in water."""
        ages, share = self.sweet
        i = int(np.clip(np.searchsorted(ages, age) - 1, 0, len(ages) - 2))
        w = np.clip((age - ages[i]) / (ages[i + 1] - ages[i]), 0, 1)
        dry = np.array([not c.treeless for c in self.classes])
        return self._lay(((1 - w) * share[i] + w * share[i + 1])[:, None] * (dry & ~bog))

    def _turn(self, year: int) -> None:
        """Bring peat and sea to the century of `year`."""
        age = self.grown.century(year)
        if age == self.age:
            return
        self.age, self.turned = age, year
        bog, fen, over = self.grown.at(age)
        if self.parted:
            bog = np.where(peat := self._parts(age), np.maximum(peat, BOG_M), 0.0)  # what is left of a bog that wastes is one still
        else:
            self.wet = bog >= BOG_M
        on = (fen >= BOG_M)[:, None] & self.low
        depth, texture = np.where(on, np.maximum(fen[:, None], self.bare[0]), self.bare[0]), np.where(on, COVER_TEXTURE["peat"], self.bare[1])
        if over is not None:
            self.drowned = over < 0
            self.head = np.repeat(np.maximum(over, 0)[None, :, None], 12, 2)
            sea = {"sea": np.where(np.isfinite(over), self.mean_sea + self.grown.sea.rise(age), np.nan)} if self.shore else {}
            self.engine.places = replace(self.engine.places, both_ways=np.isfinite(over), **sea)
            if self.passes is not None:
                self.engine.free = self.passes | np.isfinite(over)
        if self.bog_water:
            self._land(self.whole)
        self.engine.reshape(soil_depth=depth, texture=texture)
        peat = bog[self.bogs]
        self.mire.reshape(bog=(peat >= BOG_M)[:, None], **peaty(peat, SOIL_M, self.grown.open.texture[self.bogs]))
        mire = self.wet[:, None] & self.under_bog
        if self.bog_water:
            self._give_way(self.under_bog * (self.bog_share[:, None] if self.parted else self.wet[:, None]))
        if self.parted:
            mire, depth = np.zeros((len(bog), len(self.classes)), bool), np.c_[depth, np.maximum(bog, self.slope_soil)]
            mire[:, -1] = True
        soil = anchorage(self, mire & self.bog_soil, self.bog_soil)
        self.slow = self.slow | soil | {"soil_depth": self._lay(np.where(mire, np.maximum(bog[:, None], depth), depth)), "base_status": self._lay(np.where(mire & self.bog_soil, PEAT_BASE, self.rock_base)),
                                 "n_avail": self._lay(np.where(mire & self.bog_soil, self.bog_nitrogen, AMPLE))}
        if self.sweet is not None:
            self.slow["sweet_share"] = self._sweet(age, mire)
        if self.under is not None:
            coast, window = self.under
            sea = np.zeros(len(self.classes), "f4")
            sea[[c.treeless for c in self.classes].index(True)] = 1
            self.slow["site_fraction"] = np.where(coast.sea(age)[window][..., None], sea, self.share)

    def _bog_year(self, w: dict) -> dict:
        """The year of the open bogs."""
        mire = self.mire.year({k: np.asarray(v, float)[None, self.bogs] for k, v in w.items()})
        if self.mire.snow in DAILY_SNOW_RULES:
            mire["snow_days"] = self.mire.snow_days
            mire["snow_bare"] = self.mire.snow_bare
        return mire

    def _stream(self) -> dict[str, np.ndarray]:
        """What comes down to each square's stream, mm over the land that the main engine works: from upstream of the window and, with `bog_water`, from its own bog."""
        if self.passes is None:
            return {}
        comes = self.comes
        if self.bog_water and self.mire is not None:
            comes, here = comes / self.beside[:, None], self.wet[self.bogs]
            at = self.bogs[here]
            comes[at] += self.mire.sent[0][here] * self.bog_part[at, None]
        return {"flow": comes[None]}

    def _with_peat(self, out: dict, mire: dict) -> dict:
        """The water of open bog in place of the wood's where a bog lies, and the river's own where it stands over the floodplain."""
        if self.parted:
            out |= {k: np.concatenate([v, v[:, -1:]], 1) for k, v in out.items()}
        here = self.wet[self.bogs]
        cells = self.bogs[here]
        if self.grown is None:
            row, kind = np.nonzero(self.on_bog)
            for k, v in out.items():
                v[row, kind] = mire[k][0][np.searchsorted(self.bogs, row), 0]
            return out
        for k, v in out.items():
            v[np.ix_(cells, [-1] if self.parted else np.flatnonzero(self.under_bog))] = mire[k][0][here]
        if self.parted and self.bog_water:  # a class whose whole ground is bog has none of its own to tell of
            row, kind = np.nonzero((self.bog_share[:, None] >= 1) & self.under_bog)
            for v in out.values():
                v[row, kind] = v[row, -1]
        if self.head is not None and "water_depth" in out:
            j = np.flatnonzero(self.drowned)
            h = int(np.flatnonzero(self.low)[0])
            out["water_depth"][j, h], out["wetness"][j, h] = 0.0, 1.0
        return out

    def _again(self, year: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """The fields of `year`: worked, or those of the year that stands for it."""
        if self.worked == 100 and self.held == 1:
            return self._year(year)
        span, y = divmod(year, 100 * self.held)
        if span != self.kept_of:
            self.kept, self.kept_year, self.kept_of = {}, {}, span
        if (k := y % 100 % self.worked) not in self.kept:
            fields, slow = self._year(year)
            self.kept[k] = {n: v[self.at] for n, v in fields.items()}, slow
            self.kept_year[k] = year
            return fields, slow
        cells, slow = self.kept[k]
        return {n: self._lay(v) for n, v in cells.items()}, slow

    def _year(self, year: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        f = self.fields
        if self.grown is not None:
            self._turn(year)
        w = {k: f[k] for k in ("tas", "pr", "pet")} if self.weather is None else self.weather(year, *self.squares)
        of_peat, w = w[self.peat_pet], {k: v for k, v in w.items() if k != "pet_peat"}
        mire = None if self.mire is None else self._bog_year(w | {"pet": of_peat})
        out = {k: v[0] for k, v in self.engine.year({k: np.asarray(v, float)[None] for k, v in w.items()} | ({} if self.head is None else {"head": self.head})
                                                  | self._stream() | ({"stage": np.repeat(np.maximum(np.nan_to_num(self.engine.places.sea), 0)[None, :, None], 12, 2)} if self.shore and self.engine.places.sea is not None else {})).items()}
        if self.engine.snow in DAILY_SNOW_RULES:
            out["snow_days"] = self.engine.snow_days[0]
            out["snow_bare"] = self.engine.snow_bare[0]
        if mire is not None:
            out = self._with_peat(out, mire)
        t, area = w["tas"], self.areas if self.parted else self.whole
        if self.level_sum is None:
            self.level_sum = np.zeros(out["water_depth"].shape)
        new, mean = (np.empty(self.level_sum.shape, "f4") for _ in range(2))
        full = len(self.levels) == self.level_years
        _mean_level(out["water_depth"], self.level_sum, self.levels.popleft() if full else np.zeros((0, *new.shape[1:]), "f4"), new, mean, len(self.levels) + 1)
        self.levels.append(new)
        cells = {"t_cold": t.min(-1), "t_warm": t.max(-1), "gdd5": (np.maximum(t - 5, 0) * DAYS).sum(-1), "gdd55": (np.maximum(t - 5.5, 0) * DAYS).sum(-1), **w,
                 "aet_pet_tm": out["index"], "wetness": out["wetness"], "moisture": (out["index"] * area).sum(-1), "water_depth": mean}
        if self.engine.snow in DAILY_SNOW_RULES:
            cells |= {"snow_days": out["snow_days"], "snow_bare": out["snow_bare"]}
        if self.level_years == 1:
            cells["water_depth_years"] = np.ones(len(t))
        return {k: self._lay(v) for k, v in cells.items()}, self.slow

    def _blown(self, year: int) -> dict[str, np.ndarray]:
        """The year's strongest gust. Its own in every year, whichever year's water stands for it."""
        return {} if self.storms is None else {"gust": self._lay(storm.gust(self.fifty, storm.rarity(self.storms, year + 1)[year]))}

    def forcing(self, years: range, part: tuple = (...,), slow: bool = True) -> dict[str, np.ndarray]:
        """Fields of each year, years first. Years are worked once, in order; a new block takes up the crowns handed back since the last.
        `part`: only these rows and columns of the window. Without `slow`, only what a year's weather changes; `ground` has the rest."""
        if len(years) > self.block:
            raise ValueError(f"asked for {len(years)} years at once; the trees and the water meet every {self.block}")
        if self.last is not None and years.start != self.last + 1 and years.start not in self.done:  # after `load` no year is at hand
            raise ValueError(f"year {years.start} asked for after {self.last}: years must follow each other")
        if self.dry_shore:
            warnings.warn("today's ground without `rivers`: nothing holds water up to the river's level or the sea's, and riverbanks and tidal ground come out too dry. Give `rivers`, or say `shore=False`", stacklevel=2)
            self.dry_shore = False
        self.done = {y: v for y, v in self.done.items() if y >= years.start}
        if self.crowns and not self.done:
            seen = np.mean(list(self.crowns.values()), 0)[self.at]
            if np.isnan(seen).any():
                raise ValueError(f"crowns were handed back for {np.isfinite(seen).all(-1).sum()} of {len(seen)} land cells")
            self.engine.accept(seen[None, :, : len(self.under_bog)] if self.parted else seen[None])
            self.crowns = {}
        for y in years:
            if y not in self.done:
                self.done[y], self.last = self._again(y), y
        rows = [self.done[y][0] | self._blown(y) | (self.done[y][1] if slow else {}) for y in years]
        return {k: np.stack([f[k][part] for f in rows]) for k in rows[0]}

    def save(self, path: str | Path, year: int) -> None:
        """Keep in one file what the water needs to go on at `year`, the first year not yet worked; every year before it must be worked and its crowns handed back. Goes beside the trees' own state."""
        write_memory(path, self.settings(), year, *self._remembered(year))

    def load(self, path: str | Path) -> int:
        """Take up what `save` kept, on a ground made in the same way, and return the year to go on from. From there each year is the same to the bit as in the unbroken run. Refused on another
        store, box, weather, peat or option. What this ground has worked itself is forgotten."""
        said, arrays = read_memory(path, self.settings())
        self._recall(said, arrays)
        return said["year"]

    def _remembered(self, year: int) -> tuple[dict, dict[str, np.ndarray]]:
        if self.last != year - 1:
            raise ValueError(f"the water stands at the end of year {self.last}, not at the start of {year}")
        out = {f"{n}.{k}": v for n, e in self._engines() for k, v in (e.state | {"books": e.books, "seen": e.seen}).items()}
        for name, e in self._engines():
            if e.snow in DAILY_SNOW_RULES:
                # Held years may reuse forcing without running another snow year.
                out[f"{name}.snow_days"] = e.snow_days
                out[f"{name}.snow_bare"] = e.snow_bare
                if e._snow_liquid is not None:
                    out[f"{name}.snow_liquid"] = e._snow_liquid
                out[f"{name}.snow_excess"] = e._snow_excess
                out[f"{name}.snow_month"] = np.asarray(e._snow_month)
                out[f"{name}.snow_ar"] = np.asarray(e._snow_ar)
        out |= {f"level.{i}": v for i, v in enumerate(self.levels)} | {"level_sum": self.level_sum}
        out |= {f"crowns.{y}": v for y, v in self.crowns.items()} | {f"kept.{k}.{n}": v for k, (cells, _) in self.kept.items() for n, v in cells.items()}
        plain = {"turned": self.turned, "kept_of": self.kept_of, "kept_year": {str(k): y for k, y in self.kept_year.items()}, "levels": len(self.levels)}
        if self.weather is not None:
            plain["weather"] = mark(self.weather(year - 1, *self.squares))
        if self.grown is not None and self._mire_options:
            plain["mire_options"] = True
        return plain, out

    def _recall(self, said: dict, arrays: dict[str, np.ndarray]) -> None:
        if self.grown is not None and self._mire_options and not said.get("mire_options"):
            warnings.warn("older runs ignored engine options on grown bogs. Start fresh to apply them from the first year.", stacklevel=3)
        for name, e in self._engines():
            if e._snow_liquid is not None and f"{name}.snow_liquid" not in arrays:
                raise ValueError("saved run lacks retained meltwater")
            if e.snow in DAILY_SNOW_RULES and any(f"{name}.{k}" not in arrays for k in ("snow_excess", "snow_month", "snow_ar", "snow_days", "snow_bare")):
                raise ValueError("saved run lacks daily snow memory. Start fresh to restore the weather stream and drifts.")
        year = said["year"]
        if self.weather is not None and mark(self.weather(year - 1, *self.squares)) != said["weather"]:
            raise ValueError(f"the weather of year {year - 1} is not what the saved run had")
        self.age, self.kept, self.kept_year = None, {}, {int(k): y for k, y in said["kept_year"].items()}
        for k, y in sorted(self.kept_year.items(), key=lambda v: v[1]):
            if self.grown is not None:
                self._turn(y)
            self.kept[k] = {n.split(".", 2)[2]: v for n, v in arrays.items() if n.startswith(f"kept.{k}.")}, self.slow
        if said["turned"] is not None:
            self._turn(said["turned"])
        self.kept_of = said["kept_of"]
        for name, e in self._engines():
            if e.snow in DAILY_SNOW_RULES:
                e.snow_days = arrays[f"{name}.snow_days"]
                e.snow_bare = arrays[f"{name}.snow_bare"]
                if e._snow_liquid is not None:
                    e._snow_liquid = arrays[f"{name}.snow_liquid"]
                e._snow_excess = arrays[f"{name}.snow_excess"]
                e._snow_month = arrays[f"{name}.snow_month"].item()
                e._snow_ar = arrays[f"{name}.snow_ar"].item()
            e.seen = arrays[f"{name}.seen"]
            if self.bog_water and self.mire is not None and e is self.engine:
                self._land(e.ground.area)
            else:
                e._derive()  # what roots reach may go with the crowns
            e.state, e.books = {k: arrays[f"{name}.{k}"] for k in e.state}, arrays[f"{name}.books"]
        self.levels, self.level_sum = deque(arrays[f"level.{i}"] for i in range(said["levels"])), arrays["level_sum"]
        self.crowns = {int(k.split(".")[1]): v for k, v in arrays.items() if k.startswith("crowns.")}
        self.done, self.last = {}, year - 1

    def _engines(self) -> list[tuple[str, Engine]]:
        return [("water", self.engine)] + ([] if self.mire is None else [("mire", self.mire)])

    def ground(self, year: int, part: tuple = (...,)) -> dict[str, np.ndarray]:
        """The fields that hold for the whole century of `year`, one of the years at hand, without years."""
        return {k: v[part] for k, v in self.done[year][1].items()}

    def accept(self, year: int, fields: dict[str, np.ndarray], part: tuple = (...,)) -> None:
        """What the trees hand back at the end of a year: crown cover, (rows, columns, classes), of the whole window or of a `part`; the parts must cover its land."""
        if year not in self.crowns:
            self.crowns[year] = np.full_like(self.share, np.nan)
        self.crowns[year][part] = fields["crown_cover"]


def aged(store: str | Path, bounds: Sequence[float], at: tuple[np.ndarray, np.ndarray], start: int, raw: Raw | None = None, model: str = "hadcm3", evaporation: str = USUAL, peat_evaporation: str | None = None) -> Callable:
    """`base` for `Dealt`: the average climate of each century at the land cells `at` of a window, where year 0 of the run is `start` years before 1950,
    by the climate named `model` (history.climate.MODELS), with potential evaporation from "warmth" or from "sun", damp, wind and warmth. `start` 0 is today.
    `peat_evaporation`: bring this one too, as `pet_peat`, for `MapGround(..., peat_evaporation="own")`."""
    climate = box(store, bounds, raw, model, evaporation)
    beside = None if peat_evaporation in (None, evaporation) else box(store, bounds, raw, model, peat_evaporation)

    @lru_cache(2)
    def of(age):
        return {k: v[at] for k, v in climate(age).items()} | ({} if beside is None else {"pet_peat": beside(age)["pet"][at]})

    def base(year: int) -> dict[str, np.ndarray]:
        return of(max(start - year // CENTURY * CENTURY, 0))

    base.evaporation, base.peat_evaporation = evaporation, peat_evaporation
    return base


@dataclass(frozen=True)
class _AverageYear:
    fields: dict[str, np.ndarray]
    store_mark: str
    origin: tuple[int, int]
    degrees: float
    rain: float
    humidity: str
    evaporation = "sun"

    def settings(self) -> dict:
        return {"degrees": self.degrees, "rain": self.rain, "humidity": self.humidity,
                "evaporation": self.evaporation, "average": mark([self.store_mark, self.origin, self.fields])}

    def __call__(self, year: int, rows, columns) -> dict[str, np.ndarray]:
        i, j = rows - self.origin[0], columns - self.origin[1]
        height, width = self.fields["tas"].shape[:2]
        if ((i < 0) | (i >= height) | (j < 0) | (j >= width)).any():
            raise ValueError("requested cells outside the average weather tile")
        return {k: v[i, j] for k, v in self.fields.items()}


@dataclass(frozen=True)
class Warmed:
    """Weather for MapGround. Read monthly drivers at (year, rows, columns) and
    raise mean, minimum and maximum temperatures together by degrees Celsius.
    Keep relative humidity at the monthly mean temperature fixed by default.
    With humidity="vapour_pressure" keep the amount of vapour fixed instead.
    See docs/public.md for the fields and units.
    """

    drivers: Callable
    degrees: float
    humidity: str = "relative"
    evaporation = "sun"

    def __post_init__(self):
        self._check(self.degrees, self.humidity)

    @staticmethod
    def _check(degrees, humidity):
        if humidity not in ("relative", "vapour_pressure") or not np.isfinite(degrees):
            raise ValueError("give finite degrees and humidity 'relative' or 'vapour_pressure'")

    @classmethod
    def average(cls, tile: Tile, raw: Raw, degrees: float, *, rain: float = 1.0, humidity: str = "relative") -> _AverageYear:
        """Repeat the checked monthly climate for MapGround on this tile or a smaller window."""
        if tile.grid.res != CELL_M:
            raise ValueError("average weather needs a 1 km tile")
        bounds = tuple(tile.manifest["bounds"])
        origin = round((bounds[3] - tile.grid.ymax) / CELL_M), round((tile.grid.xmin - bounds[0]) / CELL_M)
        fields = cls.monthly(tile, raw, degrees, rain=rain, humidity=humidity)
        return _AverageYear(fields, mark(tile.manifest), origin, degrees, rain, humidity)

    @classmethod
    def monthly(cls, tile: Tile, raw: Raw, degrees: float, *, rain: float = 1.0, humidity: str = "relative") -> dict[str, np.ndarray]:
        """Average-year tas, pr and pet for a British tile, in store shape.
        Check the original FAO-56 calculation before changing the climate.
        Keep the store's temperature and rain sources, including gap fills.
        """
        cls._check(degrees, humidity)
        if not np.isfinite(rain) or rain < 0:
            raise ValueError("give a finite, non-negative rain multiplier")
        f = asked_by(tile.fields, "sun")
        land = f["land_fraction"] > 0
        high = np.nan_to_num(f["elevation"].astype(float))
        v = sun_drivers(raw, tile.grid, high)
        control = penman_monteith(**v)
        missing = land & ~np.isfinite(control).all(-1)
        if missing.any():
            v = sun_drivers(raw, tile.grid, high, _heights(raw), missing)
            control = penman_monteith(**v)
        if not np.isfinite(control[land]).all() or not np.allclose(control[land], f["pet"][land], rtol=1e-6, atol=1e-6):
            raise ValueError("monthly drivers do not reproduce the store's pet_sun on land")
        pet = cls._demand(degrees, humidity, **v) if degrees else f["pet"]
        return {"tas": f["tas"].astype(float) + degrees, "pr": f["pr"].astype(float) * rain, "pet": pet.astype(float)}

    def settings(self) -> dict:
        source = self.drivers
        return {"degrees": self.degrees, "humidity": self.humidity, "evaporation": self.evaporation,
                "drivers": source.settings() if hasattr(source, "settings") else {"mark": "not known: a function of the caller's"}}

    def __call__(self, year: int, rows, columns) -> dict[str, np.ndarray]:
        v = self.drivers(year, rows, columns)
        tas = np.asarray(v["tas"], float)
        pet = self._demand(self.degrees, self.humidity, tas, v["dtr"], v["sun"], v["damp"], v["wind"], v["lat"], v["elevation"])
        return {"tas": tas + self.degrees, "pr": v["pr"], "pet": pet}

    @staticmethod
    def _demand(degrees, humidity, tas, dtr, sun, damp, wind, lat_deg, elevation):
        after = tas + degrees
        if humidity == "relative":
            damp = damp * (steam(after) / steam(tas))
        return penman_monteith(after, dtr, sun, damp, wind, lat_deg, elevation)


class Dealt:
    """Weather for `MapGround`: recorded years, whole for all Britain, so that a drought lies where it lay. They are dealt in runs of RUN_OF_YEARS from `seed`
    and laid on the average climate `base(year)`, a dict of (cells, 12), at the cells `rows` and `columns` of the national map. `dtr` is the average daily range there, K."""

    def __init__(self, raw: Raw, rows: ArrayLike, columns: ArrayLike, dtr: ArrayLike, base: Callable, years: int, seed: int = 0, north: int = 1230):
        self.cells, self.base = (np.asarray(rows), np.asarray(columns)), base
        self.at, v = haduk_years(raw, (self.cells[1] + 0.5) * CELL_M, (north - self.cells[0] - 0.5) * CELL_M, dtr, *RECORD, OUTLIER_M)
        ratio = {k: v[k] / np.maximum(_trend(v[k]), 1e-3) for k in ("pr", "pet")}
        self.swing = {"tas": v["tas"] - _trend(v["tas"])} | {k: r / r.mean(0) for k, r in ratio.items()}
        self.evaporation, self.peat_evaporation = (getattr(base, k, None) for k in ("evaporation", "peat_evaporation"))  # not known of a caller's own
        self.how = {"years": years, "seed": seed, "north": north}
        self.years = draw(seed, RECORD[1] - RECORD[0] + 1, years, RUN_OF_YEARS)

    def settings(self) -> dict:
        """How the years were dealt, and a mark of the record and of the climate of the first year they are laid on."""
        return self.how | {"mark": mark([self.at, self.swing, self.years, self.base(0)])}

    def __call__(self, year: int, rows, columns) -> dict[str, np.ndarray]:
        if not (np.array_equal(rows, self.cells[0]) and np.array_equal(columns, self.cells[1])):
            raise ValueError("this weather was made for other cells")
        now, k = self.base(year), self.years[year]
        out = {"tas": now["tas"] + self.swing["tas"][k][self.at], "pr": now["pr"] * self.swing["pr"][k][self.at], "pet": now["pet"] * self.swing["pet"][k][self.at]}
        return out | {"pet_peat": now["pet_peat"] * self.swing["pet"][k][self.at]} if "pet_peat" in now else out
