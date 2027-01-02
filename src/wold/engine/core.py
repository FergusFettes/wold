"""State, fluxes and the stepper. Arrays are (run, place, habitat); every run may use other levels.

Levels of each process, `off` being a stated stand-in:
  soil    off: a fixed index per habitat; simple: one store stepped by the month, as ForClim does; fine: the
          same store in short steps; detailed: two layers, in short steps
  table   off: fixed wetness per habitat; simple: one level per place that feeds roots within reach; river: the
          same, but water under the riverbank stands at the river's level (`stage`, 0 if not given), drawn from and
          drained to the river;
          limited: as river, but the stream lends at most what it carries that month (`flow`), and only the share of
          the place `near` it is fed;
          lent: as simple, but the stream lends at most what it carries
  canopy  off: the fixed canopy named by `cover`; on: crown cover as last given to `accept`, with grass
          between crowns; grass: the same; bare: the same with bare ground between them, `on` before 2026-12-23
Weather comes in from outside (`weather.py`).

Between steps `edit` changes a store and books the water moved; `supply` and `scale` replace or
multiply what goes into a process.

`Places` says what the ground is at the start. The ground itself is `Engine.ground`, part of the run: `reshape` changes it.
"""

from __future__ import annotations

import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields, replace
from functools import cache
from typing import NamedTuple

import numba as nb
import numpy as np

from ..rivernet import Net, feeders, pieces
from . import storage
from . import water as eq
from .params import (
    CANOPY,
    DAYS,
    FIXED_INDEX,
    ROCK_WATER,
    ROCK_WATER_SLOPED,
    SQUARE_M,
    TEXTURES,
    VALUE,
)

_COMPILED_WITH = "e70f9e8a7bad"  # scripts/compiled_with.py

SOIL = ("off", "simple", "fine", "detailed")
TABLE = ("off", "simple", "river", "limited", "lent")
TABLE_SHAPES = ("flat", "sloped")
BANK = "riverbank"
DOWNHILL = ("floodplain", "valley_floor", "lower_slope", "mid_slope", "upper_slope", "steep")  # from the foot up; parts of a kind, as `lower_slope, bog`, stand side by side
FOOT = 2  # places in DOWNHILL up to which ground water comes out: the floodplain, valley floor and lower slope
FLOODED = (BANK, "floodplain")  # ground a river in flood reaches
FEN_GROUND = ("floodplain", "valley_floor")
FEEDBACK = {"off": None, "on": "grass", "grass": "grass", "bare": "bare"}  # what lies between crowns
SHED_MM = 5.0  # the longest single move of water out of loose peat; experiments/peat_speed.yaml
_LOOSE_YIELD, _LOOSE_M, _LOOSE_FLOW, _LOOSE_FADE, _MOSS_DRY_M, _MOSS_DRY = (VALUE[k] for k in ("loose_yield", "loose_m", "loose_flow", "loose_fade", "moss_dry_m", "moss_dry"))
DRY_GROUND = {"fen": False, "held_floodplain": False, "sea_floor": False}  # options of `Engine`: the default before 2026-12-23, to go with canopy `bare`
STEPS = {"off": 1, "simple": 4, "fine": 20, "detailed": 20}  # steps a month
STORES = ("soil", "subsoil", "snow", "table")
INPUTS = ("tas", "pr", "pet", "cover", "wetness", "index")
PIECES, ALONE = 8, 64  # pieces of work a thread, so that none waits long for the last; places that one thread does as fast by itself


@cache
def _pool(threads: int, process: int) -> ThreadPoolExecutor:  # threads do not live on in a forked process
    return ThreadPoolExecutor(threads)


EMPTY_MM = 1e-6  # less water than this over a floor is none: rounding must not decide whether roots meet it
_PARTS, _MOST_PARTS = 16, 96  # of a step over a floor whose soil takes water back: so many for each time that what moves would fill it, and no more than
FLUXES = ("rain", "intercepted", "evaporated", "stream", "edited")  # mm over the place's land


@dataclass
class Places:
    """Places as they stand at the start: (places, habitats) unless noted. `area` sums to 1 over the land habitats."""

    names: list[str]
    habitats: list[str]
    area: np.ndarray
    soil_depth: np.ndarray
    height: np.ndarray  # over the stream, m
    wetness: np.ndarray  # the fixed value
    texture: np.ndarray  # names
    near: np.ndarray | None = None  # (places,) or (runs, places), share of the land that water from the stream reaches; all of it if not given
    base: np.ndarray | None = None  # (places, habitats), depth (m) of a floor that holds water up; 0 for none
    held_yield: np.ndarray | None = None  # specific yield of the ground over that floor
    seep_days: np.ndarray | None = None  # storage time of the water held there, draining sideways to the stream's ground
    loose: np.ndarray | None = None  # (places, habitats), mean distance (m) to a channel through loose peat. Zero without loose peat. Needs a floor
    slope: np.ndarray | None = None  # (places, habitats), rise over run of the ground; drains loose peat. Flat if not given
    tight: np.ndarray | None = None  # (places, habitats), true on ground that drains too slowly for its rain: what lies under the soil cannot carry it away, so that water stands on it. Needs `to_channel`
    perch: np.ndarray | None = None  # (places, habitats), depth (m) of a layer in the subsoil that lets little water down; 0 for none. Needs `to_channel`
    perch_leak: np.ndarray | None = None  # (places, habitats), mm a day it lets down to the water table
    slab_k: np.ndarray | None = field(default=None, metadata={"new": True})  # (places, habitats), sideways conductivity (m a day) of mineral soil over a tight or perched floor; None or NaN takes the texture's own
    moss: np.ndarray | None = None  # (places, habitats), true where the cover is bog moss, which evaporates less over a deep table. Needs a floor
    bog: np.ndarray | None = None  # (places,) or (places, habitats), true on bog peat. `Engine` gives it a floor, loose peat and moss where no trees stand
    to_channel: np.ndarray | None = None  # (places,), mean distance of the land to a channel, m; bogs need it
    fen: np.ndarray | None = None  # (places,) or (places, habitats), true on fen peat. `Engine` gives its low ground a tight floor and water from the stream
    feed: np.ndarray | None = None  # (places, habitats), most water (mm a month) the stream gives to what a floor holds, while there is room
    through: np.ndarray | None = None  # (places, habitats), mm a day that wet soil lets up or down through a floor with permeable ground below; 0 for shut
    both_ways: np.ndarray | None = None  # (places,), true where the held floodplain trades water with its river, towards the river's level that `head` gives, in place of draining to it
    plain_m: np.ndarray | None = None  # (places,), width of the floodplain along its stream, m. Its share of SQUARE_M if not given, which is right only for cells of that size
    sea: np.ndarray | None = None  # (places,), height of the sea over the stream, m, where the tide reaches; nan elsewhere
    rock: list[str] | None = None  # (places,), names of the bedrock. `Engine` takes the water table's yield and memory from it if asked
    deep: np.ndarray | None = field(default=None, metadata={"new": True})  # (places, habitats), mm that soil and rock together hold for roots; 0 where the soil's own water is all. Not under a floor. For the soil level "simple"
    deep_free: np.ndarray | None = field(default=None, metadata={"new": True})  # (places, habitats), mm of it given in full before use slows
    deep_grass: np.ndarray | None = field(default=None, metadata={"new": True})  # (places, habitats, 2), the same two, free first, where no crowns stand; `deep` is then under closed crowns, and between them it goes with cover. For one run
    slab_length: np.ndarray | None = field(default=None, metadata={"new": True})  # (places, habitats), full drainage length in m over tight or perched floors. NaN uses twice to_channel
    slope_length: np.ndarray | None = field(default=None, metadata={"new": True})  # (places, habitats), downhill term alone, m. NaN follows slab_length
    elevation: np.ndarray | None = field(default=None, metadata={"new": True})  # (places,), elevation over sea level, m, for snow wind exposure
    hill_lift: np.ndarray | None = field(default=None, metadata={"new": True})  # (places,) or (places, habitats), topographic wind lift (engine.storm.lift); negative in sheltered valleys, positive on ridges. None counts as flat ground (0)
    latitude: np.ndarray | None = field(default=None, metadata={"new": True})  # degrees north per place, for daylight thaw
    gleyed: np.ndarray | None = field(default=None, metadata={"new": True})  # (places,), share 0 to 1 of mineral ground likely gleyed; nan on peat or unknown ground


@dataclass
class Ground:
    """The ground as it now is: (places, habitats), one for all runs, or (runs, places, habitats). As in `Places`."""

    area: np.ndarray
    soil_depth: np.ndarray
    height: np.ndarray
    texture: np.ndarray
    to_channel: np.ndarray | None = None  # (places,) or (runs, places)
    bog: np.ndarray | None = None


GROUND = tuple(f.name for f in fields(Ground))


def _fixed(habitats: list[str]) -> list[float]:
    """The fixed index of each habitat; tight ground has that of the ground it is part of."""
    return [FIXED_INDEX[h.split(", ")[0]] for h in habitats]


def _slab_field(p: Places, name: str) -> np.ndarray:
    local = np.asarray(getattr(p, name), float)
    # Ground can gain a leading run axis on reshape. Drainage stays one value per place and habitat.
    if local.shape != p.area.shape[-2:] or np.any(~np.isnan(local) & ((local <= 0) | ~np.isfinite(local))):
        raise ValueError(f"`{name}` needs a positive finite value or NaN per place and habitat")
    return local


def _look(texture: np.ndarray, columns) -> np.ndarray:
    """Properties of each named texture: the shape of `texture`, and one more axis for `columns`."""
    kinds, at = np.unique(texture, return_inverse=True)
    return np.array([[TEXTURES[t][i] for i in columns] for t in kinds], float)[at.reshape(np.shape(texture))]


@nb.njit(cache=True)
def _full(base, sy, loose):
    """Water (mm) held over a floor when the ground is full."""
    zl = min(_LOOSE_M, base) if loose > 0 else 0.0
    return 1000 * (sy * base + (_LOOSE_YIELD - sy) * (zl - zl * zl / (2 * _LOOSE_M)))


@nb.njit(cache=True)
def _sloped(level, sea, mound):
    """The water table (m over the stream) where the ground stands `mound` times the place's mean height, from its `level` were it flat. What stands
    over the stream, or over the `sea` (m; none, minus infinity) where that is higher, rises with the ground; what lies below stays flat."""
    if mound == 1.0:
        return level
    floor = max(sea, 0.0)
    return floor + (level - floor) * mound if level > floor else level


@nb.njit(cache=True)
def _depth(held, base, sy, loose):
    """Depth (m) to the water that `held` mm makes over a floor. Yield falls in a line through the loose peat, then stays."""
    if loose <= 0:
        return base - held / (1000 * sy)
    return _under(max(_full(base, sy, loose) - held, 0.0) / 1000, base, sy)


@nb.njit(cache=True)
def _under(short, base, sy):
    """Depth (m) to water in loose peat that is `short` (m) of full."""
    fall = (_LOOSE_YIELD - sy) / (2 * _LOOSE_M)
    top = _LOOSE_YIELD * _LOOSE_M - fall * _LOOSE_M**2
    if short >= top:
        return min(_LOOSE_M + (short - top) / sy, base)
    return min((_LOOSE_YIELD - math.sqrt(max(_LOOSE_YIELD**2 - 4 * fall * short, 0.0))) / (2 * fall), base)


@nb.njit(cache=True)
def _log1p(x):
    """ln(1 + x) for x of 0 or more, by a short series while it is within 1 in 2,000."""
    return x * (6 + x) / (6 + 4 * x) if x < 0.4 else math.log1p(x)


@nb.njit(cache=True)
def _shed(held, days, base, sy, loose, fall):
    """Water (mm) that runs sideways through loose peat in `days`, off the mound it stands in and down a slope that drops `fall` for each metre squared.
    Flow falls away by a power of depth, so each move of up to `SHED_MM` is summed along that curve, with the peat's yield half way down the move."""
    start, full = held, _full(base, sy, loose)
    slope, fade = (_LOOSE_YIELD - sy) / _LOOSE_M, _LOOSE_FADE * math.log(10)
    most = 1000 * 10**_LOOSE_FLOW
    while days > 0 and held > 0:
        z = _under(max(full - held, 0.0) / 1000, base, sy)
        flow = most * math.exp(-fade * z)
        mound = flow * math.pi**2 / (4 * (2 * loose)**2)
        a_day = (base - z) * mound + max(fall, 0.0) * flow
        if a_day <= 0:
            break
        store = 1000 * (_LOOSE_YIELD - slope * z if z < _LOOSE_M else sy)  # mm for each metre the water falls
        curve = (fade + mound / a_day) / store
        move = min(_log1p(curve * a_day * days) / curve, SHED_MM, held)
        if z < _LOOSE_M:
            curve = (fade + mound / a_day) / max(store - 500 * slope * move / store, 1000 * sy)
        move = _log1p(curve * a_day * days) / curve
        if move <= SHED_MM:
            held -= min(move, held)
            break
        move = min(SHED_MM, held)
        held -= move
        days -= math.expm1(curve * move) / (curve * a_day)
    return start - held


@nb.njit(cache=True)
def _shed_last(x, days, base, sy, loose, fall):
    """As `_shed` for `x` mm that may be more than the peat holds: what is over full keeps the peat full while it lasts. What is still over then spills."""
    over = x - _full(base, sy, loose)
    if over <= 0:
        return _shed(x, days, base, sy, loose, fall)
    flow = 1000 * 10**_LOOSE_FLOW
    a_day = base * flow * math.pi**2 / (4 * (2 * loose)**2) + max(fall, 0.0) * flow
    if over >= a_day * days:
        return a_day * days
    return over + _shed(x - over, days - over / a_day, base, sy, loose, fall)


@nb.njit(cache=True)
def _drained(was, came, full, leak, steeper, side):
    """A step of the water over a floor, mm: `was` there, `came` evenly through it. It loses `leak`, `steeper` + `side` times what stands there, and what will not
    fit under `full`: dh/dt = came - leak - (steeper + side) h, exactly. Returns what is left, what spilled, leaked and went sideways, and the step's mean."""
    spilt = max(was - full, 0.0)
    h = was - spilt
    k, net = steeper + side, came - leak
    speed = net - k * h
    t, end = 1.0, h + speed * (-math.expm1(-k) / k if k > 0 else 1.0)
    if end > full or end < 0:
        end = full if end > full else 0.0
        t = (end - h) / speed
        if k > 0:
            t = min(-math.log1p(-min(k * t, 1 - 1e-16)) / k, 1.0)
    mean = (net * t - (end - h)) / k if k > 1e-6 else (h + end) / 2 * t
    if t < 1 and end > 0:
        mean += full * (1 - t)
        spilt += max(net - k * full, 0.0) * (1 - t)
    gone = max(was + came - spilt - end, 0.0)
    aside = min(side * mean, gone) if leak > 0 else gone
    return end, spilt, gone - aside, aside, mean


@nb.njit(cache=True)
def _need(h, line):
    """What soil must hold, mm, with `h` mm of water over the floor. `line` is how fast that grows with h, the h where the water reaches this soil, and the most, that of the soil under water when the ground is full."""
    return min(max(line[0] * (h - line[1]), 0.0), line[2])


@nb.njit(cache=True)
def _evened(h, holds, line):
    """What soil that holds `holds` takes of `h` mm over a floor, so that it is as full as the water it leaves asks: the level falls as it gives."""
    return min(max((line[0] * (h - line[1]) - holds) / (1 + line[0]), 0.0), max(line[2] - holds, 0.0), h)


@nb.njit(cache=True)
def _drained_back(was, came, full, leak, steeper, side, top0, top1, top_line, top_room, low0, low1, low_line, low_room):
    """As `_drained`, with soil under the water that goes evenly from `top0` to `top1` mm in the step, and one under it from `low0` to `low1`, each taking from the water what it lacks (`_need`),
    up to its `room`. Where neither lacks and water stands throughout, it is `_drained`; else small parts of the step one after the other.
    Returns what is left, what spilled, leaked and went sideways, the sum of the water over the step, the share of the step that it stood, and what each soil took."""
    high = min(was + came, full)
    if _need(high, top_line) <= min(top0, top1) and _need(high, low_line) <= min(low0, low1):
        end, spilt, gone, aside, mean = _drained(was, came, full, leak, steeper, side)
        if end > 0 or was + came <= 0:
            return end, spilt, gone, aside, mean, 1.0 if end > 0 else 0.0, 0.0, 0.0
    k, moves = steeper + side, came + leak + (steeper + side) * full + max(top0 - top1, 0.0) + max(low0 - low1, 0.0)
    n = int(min(max(math.ceil(_PARTS * moves / full), 8), _MOST_PARTS))
    keep, tau = math.exp(-k / n), 1.0 / n
    adds = (came - leak) * (-math.expm1(-k / n) / k if k > 0 else tau)
    h, top, low = was, top0, low0
    spilt = leaked = aside = mean = stood = up_top = up_low = 0.0
    for i in range(n + 1):  # first what the soil lacks as the step begins
        if i > 0:
            end = h * keep + adds
            on = 1.0 if end >= 0 else h / (h - end)
            end = max(end, 0.0)
            sums = (h + min(end, full)) / 2 * on * tau
            gone = max(h + came * tau - end, 0.0)
            off = min(side * sums, gone) if leak > 0 else gone
            leaked, aside, mean, h = leaked + gone - off, aside + off, mean + sums, end
            stood += on * tau if h > 0 or sums > 0 else 0.0
            top, low = top + (top1 - top0) * tau, low + (low1 - low0) * tau
        u = max(min(_evened(h, top, top_line), top_room - top1 - up_top), 0.0)
        h, top, up_top = h - u, top + u, up_top + u
        u = max(min(_evened(h, low, low_line), low_room - low1 - up_low), 0.0)
        h, low, up_low = h - u, low + u, up_low + u
        spilt, h = spilt + max(h - full, 0.0), min(h, full)  # what the soil lacks goes before what spills
    return h, spilt, leaked, aside, mean, min(stood, 1.0), up_top, up_low


@nb.njit(cache=True)
def _filled_first(was, came, drain, full, leak, steeper, side, top0, top1, top_line, top_room, low0, low1, low_line, low_room):
    """`_drained_back` where `drain` mm of what `came` is what soil had no room for: none of it comes until the soil has filled. For ground where no water stands as the step begins."""
    drain, fills = min(drain, came), max(top1 - top0 + low1 - low0, 0.0)
    dry = fills / (fills + drain) if drain > 0 else 0.0
    if dry <= 0:
        return _drained_back(was, came, full, leak, steeper, side, top0, top1, top_line, top_room, low0, low1, low_line, low_room)
    other, wet = came - drain, 1 - dry
    h, spilt, down, aside, mean, on, up, more = _drained_back(was, other * dry, full, leak * dry, steeper * dry, side * dry, top0, top1, top_line, top_room, low0, low1, low_line, low_room)
    top, low = top1 + up, low1 + more
    h, a, b, c, d, e, f, g = _drained_back(h, other * wet + drain, full, leak * wet, steeper * wet, side * wet, top, top, top_line, top_room, low, low, low_line, low_room)
    return h, spilt + a, down + b, aside + c, mean * dry + d * wet, on * dry + e * wet, up + f, more + g


@nb.njit(cache=True)
def _step_mean(start, end, stood, on, table, base, sy, beta):
    """Share of the roots under water, and depth to it (m), as a step's mean: over a floor for the share `on` of it, and down at the `table` for the rest."""
    if on <= 0 or stood <= EMPTY_MM * on:
        return beta ** (100 * table), table
    mean = stood / on
    deep = lambda mm: min(max(_depth(mm, base, sy, 0.0), 0.0), table)  # noqa: E731
    roots = beta ** (100 * deep(mean))
    if abs(start - end) > EMPTY_MM:
        part = (mean - end) / (start - end)
        if 0 <= part <= 1:
            roots = part * beta ** (100 * deep(start)) + (1 - part) * beta ** (100 * deep(end))
    return on * roots + (1 - on) * beta ** (100 * table), on * deep(mean) + (1 - on) * table


@nb.njit(cache=True, inline="always")
def _taken_back(room, wetted, holds, there):
    """What soil that can hold `room` and holds `holds` takes of the water `there` once the share `wetted` of it stands under water: what that share lacks, all mm."""
    return min(max(room * min(wetted, 1.0) - holds, 0.0), max(there, 0.0))


@nb.njit(cache=True, inline="always")
def _weight_of_start(gone):
    """Of a level that falls by e for each 1 of `gone` within a step, how much of the step's mean is the level it starts from; the rest is where it ends."""
    return 0.5 if gone < 1e-3 else 1 / gone + math.exp(-gone) / math.expm1(-gone)


@nb.njit(cache=True, inline="always")
def _weight_of_wetted(fallen):
    """The same for loose peat, whose water sheds the faster the higher it stands: `fallen` is how far it fell, in e-folds of that speed."""
    return 0.5 if fallen < 1e-3 else 1 / fallen - 1 / math.expm1(fallen)


class Stores(NamedTuple):
    """Water in each habitat, mm, and in the table and slow bog store under a place."""

    soil: np.ndarray
    sub: np.ndarray
    snow: np.ndarray
    held: np.ndarray
    table: np.ndarray
    bog_slow: np.ndarray


class Under(NamedTuple):
    """The ground by habitat, one for all runs or one each, and by place."""

    area: np.ndarray
    by_river: np.ndarray  # (habitats,)
    rank: np.ndarray  # (habitats,), place in DOWNHILL; -1 where none gives to it, or for all if no slope feeds the ground below
    height: np.ndarray
    cap: np.ndarray
    cap_top: np.ndarray
    depth: np.ndarray
    hyd: np.ndarray
    top_roots: np.ndarray
    base: np.ndarray
    held_yield: np.ndarray
    seep: np.ndarray
    loose: np.ndarray
    fall: np.ndarray
    moss: np.ndarray
    feed: np.ndarray
    sink: np.ndarray
    through: np.ndarray
    free: np.ndarray
    mound: np.ndarray
    split: np.ndarray  # true where a layer parts the soil: `soil` over it, `sub` below
    sy: np.ndarray  # from here by place
    top_table: np.ndarray
    recession: np.ndarray
    near: np.ndarray
    sea: np.ndarray


ROOTS_FIRST = ("never", "free ground", "everywhere")


class How(NamedTuple):
    """Which rules, by run, and how finely."""

    soil_level: np.ndarray
    table_level: np.ndarray
    steps: np.ndarray
    beta: float
    days: float
    mean: bool
    power: float  # of the soil's fullness, for the share of the rain left over that passes it; 0 for none until it is full
    pressure: bool
    upward: bool  # true: water enters through an open floor when the ground drops below `head`, and never drains down through it
    bypass_perch: bool
    spill_last: bool
    within_step: bool
    limit: float  # share of roots with water at which one layer of soil no longer makes up in full for the other; 0 for the layer below making up for all
    share_climb: bool
    side_passes: bool  # true: what leaves a shut floor sideways goes to the ground below or the stream, not to the table
    bog_baseflow: float  # with side_passes: share (0 to 1) of exiting bog runoff (over + leak) routed to slow baseflow
    bog_baseflow_days: float  # >0: time constant (days) of a dedicated slow bog store; 0: route bog_baseflow into the square's table
    roots_first: int  # 0 never, 1 where no floor holds water up, 2 everywhere


class Months(NamedTuple):
    """What comes in, months last; and what the crowns make of it."""

    pr: np.ndarray
    pet: np.ndarray
    white: np.ndarray
    thaw: np.ndarray
    purse: np.ndarray
    stage: np.ndarray
    head: np.ndarray
    grows: np.ndarray
    catch: np.ndarray
    demand: np.ndarray
    index: np.ndarray


class Done(NamedTuple):
    """What the months did, filled in by them."""

    wet: np.ndarray
    deep: np.ndarray
    evap: np.ndarray
    want: np.ndarray
    risen: np.ndarray
    recharge: np.ndarray
    caught: np.ndarray
    passed: np.ndarray
    drawn_top: np.ndarray
    flux: np.ndarray
    drawn: np.ndarray
    wanted: np.ndarray
    wetted: np.ndarray
    water: np.ndarray
    gave: np.ndarray


class Joined(NamedTuple):
    """Which places' streams run into which."""

    feeds: np.ndarray
    starts: np.ndarray
    free: np.ndarray
    land: np.ndarray


@nb.njit(cache=True, nogil=True)
def _months(stores, under, rules, months, done, joined, r, squares):
    """The months of `pr` one after the other, each place alone. What a month did is left in `wet` to `drawn_top`, as of the last; `drawn`, `wanted` and `wetted`
    add up the months that `grows` marks, and `water` keeps the depth of each. `gave` is what each gave its stream less what it
    took, mm a month. Only run `r`, and its places `squares`, one after the other: what the
    streams of the places `feeds` that feed one hold at a month's end comes to its `purse`, so they must have been worked. `free` places take what they want."""
    soil, sub, snow, held, table, bog_slow = stores
    area, by_river, rank, height, cap, cap_top, depth, hyd, top_roots, base, held_yield, seep, loose, fall, moss, feed, sink, through, free_mm, mound, split, sy, top_table, recession, near, sea = under
    soil_level, table_level, steps, beta, days, mean, power, pressure, upward, bypass_perch, spill_last, within_step, limit, share_climb, side_passes, bog_baseflow, bog_baseflow_days, roots_first = rules
    pr, pet, white, thaw, purse, stage, head, grows, catch, demand, index = months
    wet, deep, evap, want, risen, recharge, caught, passed, drawn_top, flux, drawn, wanted, wetted, water, gave = done
    feeds, starts, free, land = joined
    R, L, H = soil.shape
    for j in squares:
        n, how = steps[r, j], soil_level[r]
        g = np.int64(r) if area.shape[0] > 1 else 0  # one ground for all runs, or one each
        dt = 1.0 / n
        downhill = rank.max() >= 0
        order = np.argsort(-rank, kind="mergesort") if downhill else np.arange(H)  # from the top down
        wide, comes = np.zeros(len(DOWNHILL)), np.zeros(len(DOWNHILL))  # land of each rank, and mm over the place on its way to it
        if downhill:
            for h in range(H):
                if rank[h] >= 0:
                    wide[rank[h]] += max(area[g, j, h], 0.0)
        fills, shut, enters = np.zeros(H), np.zeros(H), np.zeros(H)  # over each floor: water when full, and the shares that leave sideways and come through in a step
        for h in range(H):
            if base[g, j, h] > 0:
                fills[h] = _full(base[g, j, h], held_yield[g, j, h], loose[g, j, h])
                shut[h] = 1 - math.exp(-days * dt / seep[g, j, h])
                enters[h] = 1 - math.exp(-through[g, j, h] * days * dt / fills[h]) if through[g, j, h] > 0 else 0.0
        for m in range(pr.shape[2]):
            for u in feeds[starts[j] : starts[j + 1]]:
                purse[r, j, m] += max(purse[r, u, m] + gave[r, u, m], 0.0) * land[u] / land[j]
            left, limited, sent = np.inf if free[j] else purse[r, j, m], table_level[r] >= 3, flux[r, j, 3]
            tidal = 2 <= table_level[r] <= 3  # the sea stands under the table only at these levels
            for h in range(H):
                wet[r, j, h] = 0.0
                deep[r, j, h] = 0.0 if table_level[r] > 0 and area[g, j, h] > 0 else np.nan
                evap[r, j, h] = want[r, j, h] = risen[r, j, h] = recharge[r, j, h] = 0.0
                caught[r, j, h] = 0.0
                passed[r, j, h] = drawn_top[r, j, h] = 0.0 if how == 3 else np.nan  # only two layers can tell
            for _ in range(n):
                gain, straight, bog_gain = 0.0, 0.0, 0.0
                comes[:] = 0.0
                for h in order:
                    a = area[g, j, h]
                    if a <= 0:
                        continue
                    below_it = -1  # the next kind of ground down that this place has; the stream if none
                    arrives = 0.0
                    if downhill and rank[h] >= 0:
                        arrives = comes[rank[h]] / wide[rank[h]]
                        for q_ in range(rank[h] - 1, -1, -1):
                            if wide[q_] > 0:
                                below_it = q_
                                break
                    p, e0 = pr[r, j, m] * dt, pet[r, j, m] * dt
                    reach, below = 0.0, 0.0
                    river = tidal and by_river[h]
                    if table_level[r] > 0:
                        if river:
                            level = stage[r, j, m]
                        else:
                            level = _sloped(table[r, j] / (1000 * sy[g, j]), sea[g, j] / (1000 * sy[g, j]) if tidal else -np.inf, mound[g, j, h])
                        below = max(height[g, j, h] - level, 0.0)
                        perched = base[g, j, h] > 0 and not river and held[r, j, h] > EMPTY_MM
                        if perched:
                            below = min(below, _depth(held[r, j, h], base[g, j, h], held_yield[g, j, h], loose[g, j, h]))
                        k, hb, lam = hyd[g, j, h]
                        reach = eq.rise_max(below - depth[g, j, h], k, hb, lam) * days * dt
                        if perched:
                            reach = min(reach, held[r, j, h])
                        if river and limited:
                            reach = min(reach, max(left, 0.0) / a)
                        if not (mean and base[g, j, h] > 0 and not river):
                            wet[r, j, h] += beta ** (100 * below) * dt
                            deep[r, j, h] += below * dt
                    most = reach
                    if share_climb and how == 3:
                        reach = 0.0  # the soil gives first; `eq.climb` below
                    first = roots_first == 2 or (roots_first == 1 and base[g, j, h] <= 0)
                    c, q = catch[r, j, h], demand[r, j, h]
                    soil_was, sub_was = soil[r, j, h], sub[r, j, h]
                    if moss[g, j, h] and base[g, j, h] > 0 and table_level[r] > 0 and not river and below > _MOSS_DRY_M:
                        q *= _MOSS_DRY
                    if how == 0:
                        pi = c * p
                        d = q * max(e0 - pi, 0.0)
                        e = min(index[r, j, h] * d, p - pi)
                        rise, drain = 0.0, p - pi - e
                    elif split[g, j, h]:
                        soil[r, j, h], sub[r, j, h], snow[r, j, h], pi, e, d, rise, drain, top = eq.over_layer(
                            soil[r, j, h], sub[r, j, h], snow[r, j, h], p, e0, white[r, j, h, m], thaw[r, j, h, m], c, q, cap[g, j, h], cap_top[g, j, h],
                            top_roots[g, j, h], reach, dt, how == 3, power, limit, first)
                        drawn_top[r, j, h] += top
                    elif how < 3:
                        soil[r, j, h], _z, snow[r, j, h], pi, e, d, rise, drain = eq.simple(
                            soil[r, j, h], snow[r, j, h], p, e0, white[r, j, h, m], thaw[r, j, h, m], c, q, cap[g, j, h], reach, dt, free_mm[g, j, h], power)
                    else:
                        soil[r, j, h], sub[r, j, h], snow[r, j, h], pi, e, d, rise, drain, spill, top = eq.detailed(
                            soil[r, j, h], sub[r, j, h], snow[r, j, h], p, e0, white[r, j, h, m], thaw[r, j, h, m], c, q, cap[g, j, h], cap_top[g, j, h],
                            top_roots[g, j, h], reach, dt, power, limit, first)
                        passed[r, j, h] += spill
                        drawn_top[r, j, h] += top
                    if share_climb and how == 3 and most > 0:
                        rise = min(most, eq.climb(below, depth[g, j, h], k, hb, lam, beta, 1 - top_roots[g, j, h], d, top, e - top, days * dt), d - e)
                        e += rise
                    if table_level[r] > 0 and base[g, j, h] > 0 and not river:
                        # The floor takes the soil's drainage; what the soil under this water lacks, it takes back.
                        x = held[r, j, h] + drain - rise if perched else held[r, j, h] + drain
                        x += arrives
                        came = drain + arrives
                        out_of_table = 0.0 if perched else rise
                        full = fills[h]
                        bot = min(base[g, j, h], depth[g, j, h])  # soil below the floor is not submerged by water held on it
                        parts = split[g, j, h] and how > 0
                        room, thick = (cap_top[g, j, h], bot) if parts else (cap[g, j, h], depth[g, j, h])  # of the store that this water stands in
                        evenly = within_step and loose[g, j, h] <= 0  # the soil takes back through the step, along with the leak and the spill
                        lacks = 0.0
                        if evenly:
                            a_mm = 1 / (max(thick, 1e-9) * 1000 * held_yield[g, j, h])  # share of the soil that a mm of water stands in
                            hid = 1000 * held_yield[g, j, h] * (base[g, j, h] - bot)  # water that lies under the soil's foot
                            top_line, top_room, low_line, low_room = (room * a_mm, hid, room * bot / max(thick, 1e-9)), room, (0.0, 0.0, 0.0), 0.0
                            if how == 0:
                                top_line, top_room = low_line, 0.0
                            elif how == 3 and not parts:
                                raw_low = depth[g, j, h] * (1 - cap_top[g, j, h] / max(cap[g, j, h], 1e-9))
                                sub_above = max(raw_low - (depth[g, j, h] - bot), 0.0)
                                a_mm, top_m = 1 / (1000 * held_yield[g, j, h]), max(depth[g, j, h] - raw_low, 1e-9)
                                low_room, top_room = cap[g, j, h] - cap_top[g, j, h], cap_top[g, j, h]
                                low_line = (low_room / max(raw_low, 1e-9) * a_mm, hid, low_room * min(sub_above / max(raw_low, 1e-9), 1.0))
                                top_line = (top_room / top_m * a_mm, hid + sub_above / a_mm, top_room * min((bot - sub_above) / top_m, 1.0))
                            lacks = max(_need(full, top_line) - soil[r, j, h], 0.0) + max(_need(full, low_line) - sub[r, j, h], 0.0)
                        elif mean and 0 < how < 3:  # the soil takes back what it lacks before water leaves or comes
                            top_w = max(_depth(max(x, 0.0), base[g, j, h], held_yield[g, j, h], loose[g, j, h]), 0.0)
                            under = max(bot - top_w, 0.0)
                            up = _taken_back(room, under / max(thick, 1e-9), soil[r, j, h], x)
                            soil[r, j, h] += up
                            x -= up
                        if feed[g, j, h] > 0:
                            given = min(feed[g, j, h] * dt, max(full + lacks - x, 0.0))
                            if limited:
                                given = min(given, max(left, 0.0) / a)
                                left -= a * given
                            x += given
                            came += given
                            straight -= a * given
                        move = 0.0
                        if through[g, j, h] > 0 and head[r, j, m] < np.inf:
                            # towards the level of the ground water below; from under the floor it pulls no harder than its own depth again
                            move = (full * (1 - min(head[r, j, m] / base[g, j, h], 2.0)) - x) * enters[h]
                            move = max(move, 0.0) if upward else max(move, -x)
                            if limited and move > 0:
                                move = min(move, max(left, 0.0) / a)
                                left -= a * move
                            x += move
                            came += max(move, 0.0)
                            straight -= a * move
                        top_w = max(_depth(max(x, 0.0), base[g, j, h], held_yield[g, j, h], loose[g, j, h]), 0.0)
                        under = max(bot - top_w, 0.0)
                        if evenly:
                            pass
                        elif how == 3 and not parts:
                            raw_low = depth[g, j, h] * (1 - cap_top[g, j, h] / max(cap[g, j, h], 1e-9))  # the share of the depth below the top layer
                            sub_above = max(raw_low - (depth[g, j, h] - bot), 0.0)
                            low = max(raw_low, 1e-9)
                            up = _taken_back(cap[g, j, h] - cap_top[g, j, h], min(under, sub_above) / low, sub[r, j, h], x)
                            sub[r, j, h] += up
                            x -= up
                            more = _taken_back(cap_top[g, j, h], max(under - sub_above, 0.0) / max(depth[g, j, h] - raw_low, 1e-9), soil[r, j, h], x)
                            soil[r, j, h] += more
                            x -= more
                        elif how > 0:
                            up = _taken_back(room, under / max(thick, 1e-9), soil[r, j, h], x)
                            soil[r, j, h] += up
                            x -= up
                        over = max(x - full, 0.0)  # at the surface; it runs off
                        rate, stood = sink[g, j, h], -1.0
                        if spill_last and loose[g, j, h] <= 0:
                            came = min(came, x)
                            was = x - came
                            steeper = rate * days * dt / full if pressure else 0.0
                            if evenly:
                                held[r, j, h], over, down, leak, stood, on, up, more = _filled_first(
                                    was, came, 0.0 if perched or power > 0 else drain, full, rate * days * dt, steeper, days * dt / seep[g, j, h], soil_was, soil[r, j, h], top_line, top_room, sub_was, sub[r, j, h], low_line, low_room)
                                soil[r, j, h] += up
                                sub[r, j, h] += more
                            else:
                                held[r, j, h], over, down, leak, stood = _drained(was, came, full, rate * days * dt, steeper, days * dt / seep[g, j, h])
                        else:
                            if pressure and rate > 0:
                                water_depth = _depth(x - over, base[g, j, h], held_yield[g, j, h], loose[g, j, h])
                                rate *= 1.0 + max(0.0, base[g, j, h] - water_depth) / base[g, j, h]
                            down = min(rate * days * dt, x - over)
                            leak = (x - over - down) * shut[h]
                            if loose[g, j, h] > 0:
                                full_to = _depth(x - over - down - leak, base[g, j, h], held_yield[g, j, h], loose[g, j, h])
                                if spill_last:
                                    leak += _shed_last(x - down - leak, days * dt, base[g, j, h], held_yield[g, j, h], loose[g, j, h], fall[g, j, h])
                                    over = max(x - down - leak - full, 0.0)
                                else:
                                    leak += _shed(x - over - down - leak, days * dt, base[g, j, h], held_yield[g, j, h], loose[g, j, h], fall[g, j, h])
                            held[r, j, h] = x - over - leak - down
                        if mean:
                            ends = max(height[g, j, h] - _sloped(table[r, j] / (1000 * sy[g, j]), sea[g, j] / (1000 * sy[g, j]) if tidal else -np.inf, mound[g, j, h]), 0.0)
                            if evenly:  # the mean while water stands, and the table for the rest of the step
                                share, below = _step_mean(min(was, full), held[r, j, h], stood, on, ends, base[g, j, h], held_yield[g, j, h], beta)
                                wet[r, j, h] += share * dt
                                deep[r, j, h] += below * dt
                            elif held[r, j, h] > EMPTY_MM:
                                ends = min(ends, _depth(held[r, j, h], base[g, j, h], held_yield[g, j, h], loose[g, j, h]))
                            if not evenly:
                                gone = days * dt * ((through[g, j, h] / full if head[r, j, m] < np.inf and (not upward or move > 0.0) else 0.0) + 1 / seep[g, j, h] + rate / full)
                                start = _weight_of_start(gone)
                                if stood >= 0 and abs(was - held[r, j, h]) > EMPTY_MM:
                                    start = min(max((stood - held[r, j, h]) / (was - held[r, j, h]), 0.0), 1.0)
                                if loose[g, j, h] > 0:  # from the level just wetted down to the one just shed, along the curve that it sheds by
                                    below, start = min(full_to, ends), _weight_of_wetted(_LOOSE_FADE * math.log(10) * max(ends - full_to, 0.0))
                                roots_end, roots_start = beta ** (100 * ends), beta ** (100 * below)  # share of the roots under water
                                wet[r, j, h] += (roots_end * (1 - start) + roots_start * start) * dt
                                deep[r, j, h] += (ends + (below - ends) * start) * dt
                        bog_split = side_passes and sink[g, j, h] <= 0 and below_it < 0 and loose[g, j, h] > 0 and bog_baseflow > 0.0
                        if not bog_split:
                            if below_it >= 0:
                                comes[below_it] += a * over
                            else:
                                flux[r, j, 3] += a * over
                        if sink[g, j, h] > 0:  # a layer over a dry rock: what goes sideways meets the ground below or the stream, not the table
                            if below_it >= 0:
                                comes[below_it] += a * leak
                            else:
                                straight += a * leak
                            if parts:  # what leaks wets the soil below first
                                wets = min(down, max(cap[g, j, h] - cap_top[g, j, h] - sub[r, j, h], 0.0))
                                sub[r, j, h] += wets
                                passed[r, j, h] += wets
                                down -= wets
                            gain += a * (down - out_of_table)
                        elif bog_split:
                            total_out = over + leak
                            slow = total_out * bog_baseflow
                            straight += a * (total_out - slow)
                            if bog_baseflow_days > 0.0:
                                bog_gain += a * slow
                                gain -= a * out_of_table
                            else:
                                gain += a * (slow - out_of_table)
                        elif side_passes:
                            if below_it >= 0:
                                comes[below_it] += a * leak
                            else:
                                straight += a * leak
                            gain -= a * out_of_table
                        else:
                            gain += a * (leak - out_of_table)
                    elif river:
                        straight += a * (drain - rise + arrives)
                        if limited:
                            left -= a * rise
                    else:
                        gain += a * (drain - rise + arrives)
                    caught[r, j, h] += pi
                    evap[r, j, h] += e
                    want[r, j, h] += d
                    risen[r, j, h] += rise
                    recharge[r, j, h] += drain
                    flux[r, j, 0] += a * p
                    flux[r, j, 1] += a * pi
                    flux[r, j, 2] += a * e
                if table_level[r] > 0:
                    was = table[r, j] + gain
                    table[r, j], out = eq.table(table[r, j], gain, top_table[g, j], days * dt, recession[g, j])
                    if limited and out < 0:
                        out = max(near[r, j] * out, -max(left, 0.0))
                        table[r, j], left = was - out, left + out
                    if tidal and table[r, j] < sea[g, j]:
                        out -= sea[g, j] - table[r, j]
                        table[r, j] = sea[g, j]
                    if downhill and out > 0:  # ground water comes out over the foot of the slope, evenly; what no floor there has room for goes on to the stream
                        foot = wide[: FOOT + 1].sum()
                        spread, out_now = out / foot if foot > 0 else 0.0, out
                        for h in range(H):
                            if 0 <= rank[h] <= FOOT and area[g, j, h] > 0 and base[g, j, h] > 0 and loose[g, j, h] <= 0:
                                if bypass_perch and sink[g, j, h] > 0:
                                    continue  # this share stays in out_now and reaches the stream
                                taken = min(spread, max(fills[h] - held[r, j, h], 0.0))
                                held[r, j, h] += taken
                                out_now -= area[g, j, h] * taken
                        out = out_now
                else:
                    out = gain
                bog_out = 0.0
                if bog_baseflow_days > 0.0:
                    bog_slow[r, j], bog_out = eq.table(bog_slow[r, j], bog_gain, np.inf, days * dt, bog_baseflow_days)
                flux[r, j, 3] += out + straight + bog_out
            gave[r, j, m] = flux[r, j, 3] - sent
            for h in range(H):
                water[r, j, h, m] = deep[r, j, h]
                if grows[r, j, m]:
                    drawn[r, j, h] += evap[r, j, h]
                    wanted[r, j, h] += want[r, j, h]
                    wetted[r, j, h] += wet[r, j, h]


@dataclass
class Engine:
    places: Places
    soil: np.ndarray | list[str]
    table: np.ndarray | list[str]
    canopy: np.ndarray | list[str]
    cover: str = "forest"
    steps: dict = field(default_factory=lambda: dict(STEPS))
    top_m: float = VALUE["top_m"]  # the top of two layers
    bog: bool = True  # open bog holds its water up; False treats its peat as silt loam with nothing under it
    fen: bool = True  # true: fen peat does too, under any cover, and is fed; false: it is silt loam that drains to the stream
    fen_supply_mm: float = VALUE["fen_supply_mm"]
    held_floodplain: bool = True  # true: floodplain soil keeps its water, which leaves only sideways to the river; false: it drains to the table
    sea_floor: bool = True  # true: where the tide reaches, the table falls no lower than the sea, for levels with a stream
    melt: str = "degree_days"  # or "forclim", the rule before 2026-12-23
    snow: str = "month_mean"  # or "drawn_days", "drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined"
    snow_seed: int = 0  # random stream for daily snow rules ("drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined")
    snow_relief: float = eq.SNOW_RELIEF_MM  # maximum drift depth excess over exposed ground, mm water
    level: str = "mean"  # the water level over a floor that a month's roots meet: the month's mean, or "start", as the month begins
    free_steps: int | None = None  # steps a month where no floor holds water up; None for the same as elsewhere
    passes: float = 0.0  # over 0: the share of the rain that evaporation leaves which passes a soil not yet full, its fullness to this power; 0: none passes until it is full
    downhill: bool = False  # true: what one kind of ground sheds runs on to the next below it, and ground water comes out at the slope's foot; false: both go to the stream
    rock_table: bool = False  # true: the water table drains rock, by ROCK_WATER (or ROCK_WATER_SLOPED when table_shape="sloped"); false: soil, in one time everywhere
    table_shape: str = "flat"  # "flat": one level over the whole place; "sloped": pinned at the stream, rising with height over it so area-weighted mean stays S / (1000 Sy)
    net: Net | None = None  # which place's stream each place's runs into; needs the level "limited" or "lent". `flow` is then what comes from elsewhere, none if not told
    net_land: np.ndarray | None = None  # (places,), how much land each has, in any unit; None for all alike

    double_slope: bool = False  # uniform recharge travels half the strip on average (docs/mound.md)
    upward_floor: bool = False  # true: an open floor (`through`) feeds the ground when it drops below `head`, and never drains down through it
    # Pressure uses the head at the start of drainage. Check finer steps at high leak rates.
    pressure_leak: bool = False  # perched water adds its head to the downward gradient across a layer as thick as the soil above
    bypass_perch: bool = False  # downhill: deep discharge bypasses tight layers at the foot, sideways flow still reaches them
    spill_last: bool = False  # true: over a floor, rain comes evenly through a step and what leaks and seeps goes before the rest spills; false: it all lands first, and what is over full spills
    within_step: bool = False  # true, with spill_last: over a floor, a step's rain fills the soil before any drains, and soil under water takes back what roots draw as they draw it, less as the level falls; false: rain drains evenly through the step, and the soil takes back all it lacks as the step begins
    roots: str = "forest"  # how roots thin out with depth. "forest": as a broadleaf forest's under any cover; "cover": as a grassland's where the engine stands under grass and is told no crowns
    share_draw: float = 0.0  # of two layers of soil. 0: the layer below is asked for all that the top cannot give, however few roots it has; over 0: each gives by its share of roots, and makes up for the other until this share of all roots has water; 1: neither makes up
    share_climb: bool = False  # with share_draw 1: water climbing from the table is drunk only by the roots it reaches, out of their own share (`water.climb`). False: it meets all that is wanting
    side_passes: bool = False  # true: what leaves sideways over a shut floor (bog, fen, floodplain, tight ground) goes to the next ground down, with `downhill`, or to the stream; false: it joins the place's water table and waits there again
    bog_baseflow: float = 0.0  # with side_passes: share of exiting bog runoff (over + leak, 0 to 1) routed to slow baseflow (e.g. VALUE["bog_bfi"] = 0.226, Boorman et al. 1995 table 3.8)
    bog_baseflow_days: float | None = None  # with bog_baseflow > 0: recession time (days) of a dedicated slow bog baseflow store (e.g. rivers.RECORDED_DAYS = 122); None routes bog_baseflow into the square's water table
    roots_first: str = "never"  # of two layers of soil: where roots draw before what the soil cannot hold spills, which makes a whole month nearly exact in one step. "never", "free ground" (no floor under it) or "everywhere"
    split_soil: bool = False  # true: soil over a `perch` layer fills, and drains onto it, apart from the soil below, which only the leak wets; roots draw on both. Two layers then part there, not at `top_m`. false: water stands on the layer once all the soil is full
    snow_transfer: float = eq.SNOW_TRANSFER  # fraction of fresh snow moved at full exposure
    snow_taper: bool = False  # reduce drifting above freezing to zero at the rain threshold
    snow_retention: float = 0.0  # liquid capacity per mm of solid snow water
    snow_drift_melt: float = 1.0  # melt multiplier in hollows until the patches are level
    snow_spare_thaw: bool = False  # share unused open-ground melt with hollows
    snow_rain_heat: bool = False  # sensible heat of liquid rain on each patch
    snow_daylight: bool = False  # scale daily thaw by daylight hours / 12

    awc_structure: str | None = None  # None keeps uniform mineral storage. Otherwise use JP069 by texture and subsoil structure.

    snow_excess_wind: bool = False  # terrain scales only wind above the threshold for drifting

    def __post_init__(self):
        if self.awc_structure is not None and self.awc_structure not in storage.STRUCTURE:
            raise ValueError(f"unknown awc_structure {self.awc_structure!r}, choose from {storage.STRUCTURE}")
        self.runs, p = len(self.soil), self.places
        if self.bypass_perch and not self.downhill:
            raise ValueError("bypass_perch needs downhill")
        if self.within_step and not self.spill_last:
            raise ValueError("within_step needs spill_last")
        if not 0 <= self.share_draw <= 1:
            raise ValueError(f"share_draw is a share, 0 to 1, not {self.share_draw}")
        if self.share_draw and "detailed" not in self.soil:
            raise ValueError("share_draw is for two layers of soil, `detailed`")
        if self.roots_first not in ROOTS_FIRST:
            raise ValueError(f"roots_first is one of {', '.join(ROOTS_FIRST)}, not {self.roots_first!r}")
        if self.roots_first != "never" and "detailed" not in self.soil:
            raise ValueError("roots_first is for two layers of soil, `detailed`")
        if self.share_climb and self.share_draw != 1:
            raise ValueError("share_climb goes with share_draw=1")
        if not 0.0 <= self.bog_baseflow <= 1.0:
            raise ValueError(f"bog_baseflow is a share, 0 to 1, not {self.bog_baseflow}")
        if self.bog_baseflow > 0.0 and not self.side_passes:
            raise ValueError("bog_baseflow needs side_passes=True")
        if self.bog_baseflow_days is not None:
            if not (0.0 < self.bog_baseflow_days < np.inf):
                raise ValueError(f"bog_baseflow_days must be finite and over 0, not {self.bog_baseflow_days}")
            if self.bog_baseflow <= 0.0:
                raise ValueError("bog_baseflow_days needs bog_baseflow > 0")
        if self.roots not in ("forest", "cover"):
            raise ValueError(f"no roots {self.roots!r}: forest or cover")
        if self.roots == "cover" and self.cover == "grass" and 0 < sum(c == "off" for c in self.canopy) < self.runs:
            raise ValueError("roots by cover: some runs are told their crowns and some are not. Give each kind its own engine")
        self.beta = VALUE["root_beta_grass" if self.roots == "cover" and self.cover == "grass" and all(c == "off" for c in self.canopy) else "root_beta"]
        if self.level not in ("start", "mean"):
            raise ValueError(f"no water level {self.level!r}: start or mean")
        if self.table_shape not in TABLE_SHAPES:
            raise ValueError(f"no table shape {self.table_shape!r}: {', '.join(TABLE_SHAPES)}")
        self._thaw_scale = None
        if self.snow_excess_wind and (self.snow not in eq.DAILY_SNOW_RULES or p.hill_lift is None):
            raise ValueError("snow_excess_wind requires daily snow and hill_lift")
        if self.snow_rain_heat and self.snow not in eq.DAILY_SNOW_RULES:
            raise ValueError("snow_rain_heat requires daily snow")
        if self.snow_daylight:
            from ..sources.climate import day_length

            if self.snow not in eq.DAILY_SNOW_RULES or np.shape(p.latitude) != (len(p.names),):
                raise ValueError("snow_daylight requires daily snow and one latitude per place")
            if not np.all(np.abs(p.latitude) <= 90):
                raise ValueError("snow_daylight needs latitudes in [-90, 90]")
            self._thaw_scale = day_length(p.latitude) / 12
        if self.snow_spare_thaw and (self.snow not in eq.DAILY_SNOW_RULES or self.snow_drift_melt != 1):
            raise ValueError("snow_spare_thaw requires daily snow and ordinary drift melt")
        if not 1 <= self.snow_drift_melt < np.inf or (self.snow_drift_melt != 1 and self.snow not in eq.DAILY_SNOW_RULES):
            raise ValueError("snow_drift_melt requires daily snow and a finite multiplier of at least one")
        if not 0 <= self.snow_retention <= 1 or (self.snow_retention and self.snow not in eq.DAILY_SNOW_RULES):
            raise ValueError("snow_retention requires daily snow and a fraction between 0 and 1")
        if not 0.0 <= self.snow_transfer <= 1.0:
            raise ValueError("snow_transfer must be between 0 and 1")
        if self.snow not in eq.SNOW_RULES + eq.DAILY_SNOW_RULES:
            raise ValueError(f"unknown snow rule {self.snow!r}; choose from {eq.SNOW_RULES + eq.DAILY_SNOW_RULES}")
        if self.snow in eq.DAILY_SNOW_RULES and self.melt != "degree_days":
            raise ValueError(f"snow={self.snow!r} requires melt='degree_days', got {self.melt!r}")
        if self.snow in eq.DAILY_SNOW_RULES:
            if p.elevation is None or np.shape(p.elevation) != (len(p.names),) or not np.isfinite(p.elevation).all():
                raise ValueError(f"snow={self.snow!r} requires a finite elevation for each place")
            if p.hill_lift is not None:
                hl = np.asarray(p.hill_lift, float)
                if hl.shape not in ((len(p.names),), p.area.shape):
                    raise ValueError(f"snow={self.snow!r} requires hill_lift of shape {(len(p.names),)} or {p.area.shape}, got {hl.shape}")
                bad = ~np.isfinite(hl) if hl.ndim == 1 else (~np.isfinite(hl) & (p.area > 0))
                if np.any(bad):
                    raise ValueError(f"snow={self.snow!r} requires finite hill_lift on active ground")
        self.ground = Ground(*(getattr(p, k) for k in GROUND))
        self._soil, self._table = (np.array([names.index(x) for x in v]) for names, v in ((SOIL, self.soil), (TABLE, self.table)))
        self._fed = np.array([x != "off" for x in self.canopy])
        self._open = np.array([CANOPY[FEEDBACK[x] or "bare"][1] for x in self.canopy])[:, None, None]
        self._two = self._soil == SOIL.index("detailed")
        shape = (self.runs, *p.area.shape)
        self.seen = np.zeros(shape)  # no crowns until `accept` says otherwise
        self._derive()
        self.state = {
            "soil": np.where(self._soil[:, None, None] > 0, self._holds("soil"), 0.0), "subsoil": self._holds("subsoil"),
            "snow": np.zeros(shape), "held": np.zeros(shape), "table": np.zeros(shape[:2]),
            **({"bog_slow": np.zeros(shape[:2])} if self.bog_baseflow_days is not None else {}),
        }
        self.state = {k: np.ascontiguousarray(v, float).copy() for k, v in self.state.items()}
        self._no_bog_slow = np.zeros(shape[:2], float)
        self.supply: dict[str, np.ndarray] = {}
        self.scale: dict[str, np.ndarray] = {}
        self.log: list[tuple] = []
        self.books = np.zeros((*shape[:2], len(FLUXES)))
        self.start = self.stored()
        self.last = {}
        self.sent = np.zeros((*shape[:2], 0))  # what each place gave its stream less what it took, mm over its land in each month last run
        self._snow_excess = np.zeros(shape)
        self._snow_liquid = np.zeros((2, *shape)) if self.snow_retention else None
        self._snow_month = 0
        self._snow_ar = 0.0
        self.snow_days = np.zeros((*shape, 0))
        self.snow_bare = np.zeros((*shape, 0))
        self._cut = None
        self.free = np.zeros(shape[1], bool)  # places whose stream has no limit, for the sea or a greater river stands in it
        if self.net_land is None:
            self.net_land = np.ones(shape[1])

    def settings(self) -> dict:
        """The levels and options this engine runs by, as plain values: `Engine(places, **settings)` is the same engine. A `net` is ground, not a setting, and is left out."""
        return {f.name: (dict if isinstance(v, dict) else list if isinstance(v, (list, tuple)) else lambda x: x)(v) for f in fields(self) if f.name not in ("places", "net", "net_land") for v in [getattr(self, f.name)]}

    def _mineral_capacity(self, capacity, depth):
        """Replace the uniform allowance only where bog and fen rules have not taken over."""
        mineral = ~(self.boggy | self.fenny)
        for texture in np.unique(self.ground.texture):
            use = mineral & (self.ground.texture == texture)
            capacity[use] = sum(storage.available_water(texture, depth[use], self.awc_structure))

    def rooted_capacity(self, metres: float) -> np.ndarray:
        """Water in reach of roots in the soil, excluding any separate deep rock supply."""
        depth = np.minimum(self.ground.soil_depth, metres)
        capacity = VALUE["awc_mm_m"] * depth
        if self.awc_structure is not None:
            self._mineral_capacity(capacity, depth)
        capacity[self.boggy | self.fenny] = 1000 * VALUE["bog_held"] * depth[self.boggy | self.fenny]
        return capacity

    def _derive(self) -> None:
        """What follows from the ground: what the soil holds, how water moves in it, and the floors under bog, fen and floodplain."""
        p = replace(self.places, **{k: getattr(self.ground, k) for k in GROUND})
        if self.double_slope and p.slope is not None:
            p = replace(p, slope=2 * p.slope)  # only the driving slope, never the mound length
        self.boggy, p = self._boggy(p)
        self.fenny, p = self._fenny(p)
        self.silty, p = self._silty(p)
        p = self._full_below(p)
        self._sink, p = self._perching(p)
        self.cap = VALUE["awc_mm_m"] * p.soil_depth
        self.cap_top = VALUE["awc_mm_m"] * np.minimum(p.soil_depth, self.top_m)
        for peat in (self.boggy, self.fenny):
            self.cap[peat] *= 1000 * VALUE["bog_held"] / VALUE["awc_mm_m"]
            self.cap_top[peat] *= 1000 * VALUE["bog_held"] / VALUE["awc_mm_m"]
        top = np.minimum(p.soil_depth, self.top_m)
        self._split = np.zeros(np.shape(self.cap), bool)
        if self.split_soil and p.base is not None:
            self._split = (self._sink > 0) & (p.base < p.soil_depth - 1e-9)
            top = np.where(self._split, p.base, top)
            self.cap_top = np.where(self._split, VALUE["awc_mm_m"] * top, self.cap_top)
        if self.awc_structure is not None:
            self._mineral_capacity(self.cap, p.soil_depth)
            self._mineral_capacity(self.cap_top, top)
        self._part_m = top
        beta = self.beta
        self.top_roots = (1 - beta ** (100 * top)) / (1 - beta ** (100 * np.maximum(p.soil_depth, 1e-6)))
        hyd = _look(p.texture, range(4))
        self._hyd = np.ascontiguousarray(hyd[..., [2, 0, 1]])
        self._hyd[self.boggy, 0] = VALUE["bog_k"]
        self._yield = (hyd[..., 3] * p.area).sum(-1)
        self._recession = np.full(self._yield.shape, VALUE["recession_days"])
        if self.rock_table:
            if p.rock is None:
                raise ValueError("a water table by rock needs `rock` in the places")
            rock_water = ROCK_WATER_SLOPED if self.table_shape == "sloped" else ROCK_WATER
            for j, rock in enumerate(p.rock):
                if rock in rock_water:
                    self._recession[..., j], self._yield[..., j] = rock_water[rock]
        mean_h = (p.area * p.height).sum(-1)
        self._top = 1000 * self._yield * mean_h  # the whole place saturated
        if self.table_shape == "sloped":
            den = mean_h[..., None]
            self._mound = np.where(den > 0, np.maximum(p.height, 0.0) / np.where(den > 0, den, 1.0), 1.0)
        else:
            self._mound = np.ones(p.area.shape)
        none = np.zeros(p.area.shape)
        self._base, self._held_yield, self._seep = (none + fill if v is None else np.ascontiguousarray(v, float)
                                                    for v, fill in ((p.base, 0.0), (p.held_yield, 1.0), (p.seep_days, 1.0)))
        self._free = none.copy()
        self._root()
        self._loose = none.copy() if p.loose is None else np.ascontiguousarray(p.loose, float)
        self._fall = none.copy()  # slope over its length, which is twice the mean distance to a channel
        if p.slope is not None:
            self._fall = np.where(self._loose > 0, np.broadcast_to(p.slope, none.shape) / np.where(self._loose > 0, 2 * self._loose, 1.0), 0.0)
        self._sea = np.full(self._yield.shape, -np.inf)
        if self.sea_floor and p.sea is not None:  # mm in the table; the sea stands no higher than the ground
            self._sea = np.where(np.isfinite(p.sea), np.minimum(1000 * self._yield * np.nan_to_num(p.sea), self._top), -np.inf)
        self._feed = none.copy() if p.feed is None else np.ascontiguousarray(p.feed, float)
        self._through = none.copy() if p.through is None else np.where(self._base > 0, p.through, 0.0)
        if (self._through[self._loose > 0] > 0).any():
            raise ValueError("a floor that lets water through cannot lie under loose peat")
        self._moss = np.zeros(none.shape, bool) if p.moss is None else np.ascontiguousarray(p.moss, bool)
        if ((self._loose > 0) | self._moss)[(self._base <= 0) & (p.area > 0)].any():
            raise ValueError("loose peat and bog moss need a floor that holds water up")
        self._steps = np.broadcast_to(np.array([self.steps[x] for x in self.soil])[:, None], (self.runs, len(p.names))).copy()
        if self.free_steps is not None:
            self._steps = np.where(((self._base > 0) & (p.area > 0)).any(-1), self._steps, np.minimum(self.free_steps, self._steps))

    def _parted(self) -> np.ndarray:
        """Where the soil is two stores, (runs, places, habitats)."""
        return self._two[:, None, None] | (self._split & (self._soil > 0)[:, None, None])

    def _holds(self, store: str) -> np.ndarray:
        """The most that `soil` or `subsoil` holds, mm, (runs, places, habitats)."""
        return np.where(self._parted(), *((self.cap_top, self.cap) if store == "soil" else (self.cap - self.cap_top, 0.0)))

    def reshape(self, **ground) -> None:
        """Change the ground between steps, by the names of `Ground`; an array with runs first gives every run its own. Each habitat keeps its
        water. What the new ground cannot hold runs off to the stream; where areas change, the change in water is booked as edited."""
        if unknown := set(ground) - set(GROUND):
            raise ValueError(f"unknown ground {sorted(unknown)}; choose from {GROUND}")
        new = {k: getattr(self.ground, k) for k in GROUND} | ground
        flat = {k: self.places.area.shape[: 1 if k == "to_channel" else 2] for k in GROUND}
        new = {k: v if v is None else np.asarray(v) for k, v in new.items()}
        if new["bog"] is not None and new["bog"].ndim == 1:
            new["bog"] = np.broadcast_to(new["bog"][:, None], flat["bog"])
        if any(v is not None and v.ndim > len(flat[k]) for k, v in new.items()):
            new = {k: v if v is None else np.broadcast_to(v, (self.runs, *flat[k])) for k, v in new.items()}
        was, parted, line, foot = self.stored(), self._parted(), self._part_m, self.ground.soil_depth
        self.ground = Ground(**new)
        self._derive()
        if self.split_soil:  # one store that a layer comes to part shares its water out by room; two that it no longer parts are one again
            both, now = self.state["soil"] + self.state["subsoil"], self._parted()
            over = np.where(now & ~parted, both * self.cap_top / np.maximum(self.cap, 1e-9), np.where(parted & ~now, both, self.state["soil"]))
            moved = self._part_m - line  # and where the line between two stores moves, what lies between goes with it
            over = over + np.where(now & parted, np.where(moved < 0, self.state["soil"] * moved / np.maximum(line, 1e-9), self.state["subsoil"] * np.clip(moved / np.maximum(foot - line, 1e-9), 0, 1)), 0.0)
            self.state["soil"], self.state["subsoil"] = (np.ascontiguousarray(v) for v in (over, both - over))
        kept = self.stored()
        full = {"soil": self._holds("soil"), "subsoil": self._holds("subsoil"), "table": self._top,
                "held": np.where(self._base > 0, np.vectorize(_full)(self._base, self._held_yield, self._loose), 0.0)}
        for k, most in full.items():
            self.state[k] = np.ascontiguousarray(np.minimum(self.state[k], most))
        self.books[..., FLUXES.index("edited")] += kept - was
        self.books[..., FLUXES.index("stream")] += kept - self.stored()

    def _boggy(self, p: Places) -> tuple[np.ndarray, Places]:
        """Which ground is treated as open bog, (places, habitats), and the places with what holds their water up. None under trees, without a
        water table in every run, or where the caller describes a floor."""
        none = np.zeros(p.area.shape, bool)
        treeless = self.cover == "grass" and all(c == "off" for c in self.canopy)
        if not self.bog or p.bog is None or p.base is not None or not treeless or any(t == "off" for t in self.table):
            return none, p
        on = np.asarray(p.bog, bool)
        on = np.broadcast_to(on if on.ndim > 1 else on[:, None], none.shape).copy()
        places = on.any(-1)
        if not on.any():
            return none, p
        far = np.full(places.shape, np.nan) if p.to_channel is None else np.asarray(p.to_channel, float)
        if not np.all(np.broadcast_to(far, places.shape)[places] > 0):
            raise ValueError("open bog needs `to_channel`, its mean distance to a channel; or pass bog=False")
        far = np.where(places, far, 1.0)[..., None]
        base = np.where(on & (p.area > 0) & (np.array(p.habitats) != BANK), p.soil_depth, 0.0)
        deep = 4 * VALUE["bog_yield"] * (2 * far)**2 / (math.pi**2 * VALUE["bog_k"] / 1000 * np.where(p.soil_depth > 0, p.soil_depth, 1.0))
        return on, replace(p, base=base, held_yield=np.full(p.area.shape, VALUE["bog_yield"]), seep_days=deep, loose=np.where(base > 0, far, 0.0), moss=base > 0)

    def _fenny(self, p: Places) -> tuple[np.ndarray, Places]:
        """Which ground is treated as fen, (places, habitats), and the places with its floor and its water. Low ground on fen peat, but
        not the bank; none without a water table in every run."""
        none = np.zeros(p.area.shape, bool)
        if not self.fen or p.fen is None or any(t == "off" for t in self.table):
            return none, p
        on = np.asarray(p.fen, bool)
        on = (on if on.ndim > 1 else on[:, None]) & np.isin([h.split(", ")[0] for h in p.habitats], FEN_GROUND) & (p.area > 0)
        if not on.any():
            return none, p
        was = {k: np.full(on.shape, fill) if v is None else v for k, v, fill in (("base", p.base, 0.0), ("held_yield", p.held_yield, 1.0), ("seep_days", p.seep_days, 1.0), ("feed", p.feed, 0.0))}
        on = on & (was["base"] <= 0)  # else the caller, or the bog rule, has described this floor
        new = {"base": p.soil_depth, "held_yield": VALUE["fen_yield"], "seep_days": np.inf, "feed": self.fen_supply_mm if p.through is None else np.where(p.through > 0, 0.0, self.fen_supply_mm)}
        return on, replace(p, **{k: np.where(on, new[k], was[k]) for k in new})

    def _silty(self, p: Places) -> tuple[np.ndarray, Places]:
        """Floodplain soil that holds its water, (places, habitats), and the places with its floor. Bog, fen and floors the caller gives come
        first. The floodplain lies half on each side of its stream and is `plain_m` wide."""
        none = np.zeros(p.area.shape, bool)
        if not self.held_floodplain or any(t == "off" for t in self.table):
            return none, p
        was = {k: np.full(none.shape, fill) if v is None else v for k, v, fill in (("base", p.base, 0.0), ("held_yield", p.held_yield, 1.0), ("seep_days", p.seep_days, 1.0))}
        on = (np.array(p.habitats) == "floodplain") & (p.area > 0) & (was["base"] <= 0)
        k, sy = np.moveaxis(_look(p.texture, (2, 3)), -1, 0)
        wide = SQUARE_M * p.area if p.plain_m is None else np.asarray(p.plain_m, float)[:, None]
        days = 4 * sy * (wide / 2) ** 2 / (math.pi**2 * k / 1000 * np.maximum(p.soil_depth, 1e-6))
        new = {"base": p.soil_depth, "held_yield": sy, "seep_days": np.maximum(days, 1e-3)}
        if p.both_ways is not None:
            both = on & np.asarray(p.both_ways, bool)[:, None]
            if self.upward_floor and both.any():
                raise ValueError("both_ways needs downward drainage and cannot use upward_floor")
            was["through"] = np.zeros(none.shape) if p.through is None else p.through
            new["through"] = np.where(both, 1000 * sy * p.soil_depth / new["seep_days"], was["through"])
            new["seep_days"] = np.where(both, np.inf, new["seep_days"])
        return on, replace(p, **{k: np.where(on, new[k], was[k]) for k in new})

    def _full_below(self, p: Places) -> Places:
        """Mineral soil over ground too full to take its water, where nothing else holds water up: a floor at its foot. Water leaves through the soil,
        as from a mound between two streams and down the slope."""
        if p.tight is None or any(t == "off" for t in self.table):
            return p
        none = np.zeros(p.area.shape)
        was = {k: none + fill if v is None else v for k, v, fill in (("base", p.base, 0.0), ("held_yield", p.held_yield, 1.0), ("seep_days", p.seep_days, 1.0))}
        on = np.asarray(p.tight, bool) & (p.area > 0) & (was["base"] <= 0)
        far = np.asarray(p.to_channel, float)[..., None]
        if not (np.broadcast_to(far, none.shape)[on] > 0).all():
            raise ValueError("tight ground needs `to_channel`, its mean distance to a channel")
        new = {"base": p.soil_depth} | self._slab(p, p.soil_depth)
        return replace(p, **{k: np.where(on, new[k], was[k]) for k in new})

    def _perching(self, p: Places) -> tuple[np.ndarray, Places]:
        """Mineral soil over a tight layer, (places, habitats) of mm a day that sink through it, and the places with that floor. Floors already there
        come first. Water leaves sideways through the soil over the layer, as from a slab between two streams and down the slope."""
        none = np.zeros(p.area.shape)
        if p.perch is None or any(t == "off" for t in self.table):
            return none, p
        was = {k: none + fill if v is None else v for k, v, fill in (("base", p.base, 0.0), ("held_yield", p.held_yield, 1.0), ("seep_days", p.seep_days, 1.0))}
        on = (np.asarray(p.perch) > 0) & (p.area > 0) & (was["base"] <= 0) & (np.array(p.habitats) != BANK)
        if not on.any():
            return none, p
        if p.perch_leak is None or p.to_channel is None or not (np.broadcast_to(np.asarray(p.to_channel, float)[..., None], none.shape)[on] > 0).all():
            raise ValueError("a tight layer needs `perch_leak` and `to_channel`")
        leak = np.broadcast_to(np.asarray(p.perch_leak, float), none.shape)  # the ground may stand by the run, the layer does not
        if not (leak[on] > 0).all():
            raise ValueError("`perch_leak` must be over 0 on every tight layer")
        deep, new = np.minimum(p.perch, p.soil_depth), self._slab(p, np.minimum(p.perch, p.soil_depth))
        return np.where(on, leak, 0.0), replace(p, base=np.where(on, deep, was["base"]), **{k: np.where(on, new[k], was[k]) for k in new})

    @staticmethod
    def _slab(p: Places, deep: np.ndarray) -> dict[str, np.ndarray]:
        """Yield and storage time of water standing in soil `deep` m thick, that leaves through the soil to a channel."""
        k, sy = np.moveaxis(_look(p.texture, (2, 3)), -1, 0)
        if p.slab_k is not None:
            slab = _slab_field(p, "slab_k")
            k = np.where(np.isfinite(slab), 1000 * slab, k)
        length = 2 * np.where(np.asarray(p.to_channel, float) > 0, p.to_channel, 1.0)[..., None]
        if p.slab_length is not None:
            local = _slab_field(p, "slab_length")
            length = np.where(np.isnan(local), length, local)
        downhill = length
        if p.slope_length is not None:
            local = _slab_field(p, "slope_length")
            downhill = np.where(np.isnan(local), length, local)
        a_day = k / 1000 * (math.pi**2 * np.maximum(deep, 1e-6) / (4 * length**2) + (0.0 if p.slope is None else p.slope) / downhill) / sy
        return {"held_yield": sy, "seep_days": 1 / a_day}

    # ---- from outside ----------------------------------------------------------------------------

    def _root(self) -> None:
        """What roots reach under the soil, where the places say so and no floor holds water up."""
        p = self.places
        if p.deep is None:
            return
        if "detailed" in self.soil:
            raise ValueError("water from under the soil is for one store, not two layers")
        holds, free = p.deep, p.deep_free
        if p.deep_grass is not None:
            if self.runs > 1:
                raise ValueError("a store that goes with the crowns is for one run")
            c = self.seen[0]
            free, holds = (p.deep_grass[..., i] * (1 - c) + v * c for i, v in enumerate((free, holds)))
        deep = (p.deep > 0) & (self._base == 0)
        self.cap = np.where(deep, holds, self.cap)
        self._free = np.where(deep, free, 0.0)

    def accept(self, cover: np.ndarray) -> None:
        """Crown cover (0-1) of each run, place and habitat, for runs whose canopy feeds back."""
        self.seen = np.clip(np.broadcast_to(cover, self.seen.shape), 0.0, 1.0).astype(float)
        if self.places.deep_grass is not None:  # roots reach further down, or less far: what is missing from the store stays the same
            was, soil = self.cap, self.state["soil"]
            self._root()
            new = np.clip(soil + self.cap - was, 0.0, np.maximum(self.cap, 0.0))
            self.books[..., FLUXES.index("edited")] += ((new - soil) * self.ground.area).sum(-1)
            self.state["soil"] = np.ascontiguousarray(new)

    def edit(self, store: str, change, why: str) -> np.ndarray:
        """Add water (mm; negative takes it) to a store: `soil`, `subsoil` and `snow` by habitat, `table` by
        place. No store goes below empty, nor a soil above full. Returns, books and logs what moved."""
        if store not in STORES:
            raise ValueError(f"unknown store {store!r}; choose from {STORES}")
        s = self.state[store]
        new = s + change
        if store != "table":
            on = self._parted() if store == "subsoil" else (self._soil > 0)[:, None, None]
            full = np.inf if store == "snow" else self._holds(store)
            new = np.where(on & (self.ground.area > 0), np.clip(new, 0.0, np.maximum(full, s)), s)
        else:
            new = np.where((self._table > 0)[:, None], np.minimum(new, np.maximum(self._top, s)), s)
        moved = new - s
        self.state[store] = np.ascontiguousarray(new)
        if store == "snow":
            if self._snow_liquid is not None:
                # Remove liquid and solid proportionately when snow is edited down.
                scale = np.divide(new, s, out=np.zeros_like(s), where=s > 0).clip(0, 1)
                self._snow_liquid *= scale
                self._snow_excess *= scale
            else:
                self._snow_excess = np.minimum(self._snow_excess, np.maximum(new, 0.0) / eq.SNOW_SHELTER)
        self.books[..., FLUXES.index("edited")] += moved if store == "table" else (moved * self.ground.area).sum(-1)
        self.log.append((store, why, moved))
        return moved

    def _in(self, name: str, value):
        if name in self.supply:
            value = np.broadcast_to(self.supply[name], np.shape(value))
        return value * self.scale[name] if name in self.scale else value

    # ---- steps -----------------------------------------------------------------------------------

    def _canopy(self):
        """Share of rain caught, and demand over a closed forest's. Cover from outside counts as crown cover."""
        cover, demand = CANOPY[self.cover]
        fed = self._fed[:, None, None]
        c = np.clip(self._in("cover", np.where(fed, self.seen, cover)), 0.0, 1.0)
        d = np.where(fed | ("cover" in self.supply) | ("cover" in self.scale), self._open + (1.0 - self._open) * c, demand)
        return VALUE["interception"] * c, d

    def soak(self, days) -> np.ndarray:
        """A river over its banks for `days` (runs, places) fills the soil of `FLOODED` ground from the top, no faster than wet soil takes water in, then the
        water held over its floor. Returns what went in, mm by habitat, and books it as taken from the river."""
        s, on = self.state, np.isin(self.places.habitats, FLOODED) & (self.ground.area > 0) & (self._soil > 0)[:, None, None]
        enters = np.where(on, np.broadcast_to(days, self.seen.shape[:2])[..., None] * self._hyd[..., 0], 0.0)
        gone, below = np.zeros(self.seen.shape), np.where(self._split, 0.0, self._holds("subsoil"))  # none gets under a layer
        held = np.where(self._base > 0, np.vectorize(_full)(self._base, self._held_yield, self._loose), 0.0)
        for k, full in (("soil", self._holds("soil")), ("subsoil", below), ("held", np.where(self._table[:, None, None] > 0, held, 0.0))):
            x = np.minimum(np.maximum(full - s[k], 0.0), enters - gone)
            s[k] = np.ascontiguousarray(s[k] + x)
            gone += x
        self.books[..., FLUXES.index("stream")] -= (gone * self.ground.area).sum(-1)
        return gone

    def month(self, tas, pr, pet, flow=np.inf, stage=0.0, flooded=None, head=np.inf) -> dict[str, np.ndarray]:
        """One month from (runs, places) climate, what the stream carries (mm over the place's
        land), how high the river under a bank stands over its mean (m) the days it is over its banks, for `soak`, and how far under the plain the ground water below an open floor (`through`) stands (m). Returns what each habitat drew, wanted, took from the water
        table and drained (mm), what its leaves caught, what passed and was drawn from the top layer (nan unless the
        soil has two), the share of its roots under water, and how deep the water lies (m; nan without a water table)."""
        if flooded is not None:
            self.soak(flooded)
        one = lambda v: np.asarray(v)[..., None]  # noqa: E731
        f = self._run(one(self._in("tas", np.asarray(tas, float))), one(self._in("pr", np.asarray(pr, float))), one(self._in("pet", np.asarray(pet, float))), one(flow), one(stage), one(head))[0]
        f["wet"] = np.where((self._table > 0)[:, None, None], f["wet"], self.places.wetness)
        return f

    def _run(self, tas, pr, pet, flow=np.inf, stage=0.0, head=np.inf):
        """The months on the last axis, booked. What the last did, the sums over months of 5.5 degC or more of water drawn, water wanted and the share of
        roots under water, those months, and each month's depth to water."""
        shape = self.seen.shape
        s, p, g = self.state, self.places, self.ground
        by_habitat, by_place = (lambda v: np.ascontiguousarray(v).reshape(-1, *self.places.area.shape, *np.shape(v)[np.ndim(g.area):])), lambda v: np.ascontiguousarray(v).reshape(-1, shape[1])
        f = {k: np.zeros(shape) for k in ("wet", "deep", "evap", "want", "risen", "recharge", "caught", "passed", "drawn_top")}
        sums, water, flux = [np.zeros(shape) for _ in range(3)], np.empty((*shape, tas.shape[-1])), np.zeros((*shape[:2], 4))
        monthly = lambda v: np.ascontiguousarray(np.broadcast_to(v, tas.shape), float)  # noqa: E731
        catch, demand = (np.ascontiguousarray(np.broadcast_to(v, shape)) for v in self._canopy())
        trees = catch / VALUE["interception"]
        pr_m = monthly(pr)
        if self.snow in eq.DAILY_SNOW_RULES:
            M = tas.shape[-1]
            weather, self._snow_ar = eq.drift_weather(
                self.snow, M, self.snow_seed, self._snow_month, self._snow_ar
            )
            scale = self._thaw_scale
            if scale is not None and self._snow_month % 12:
                scale = np.roll(scale, -self._snow_month % 12, axis=1)
            self._snow_month += M
            lift = None if p.hill_lift is None else np.where(np.isfinite(p.hill_lift), p.hill_lift, 0.0)
            exposure = eq.snow_exposure(p.elevation, lift, excess_wind=self.snow_excess_wind)
            if exposure.ndim == 1:
                exposure = exposure[:, None]
            transfer = np.ascontiguousarray(self.snow_transfer * exposure[None, :, :] * (1.0 - trees), float)
            melt_rate = np.ascontiguousarray(VALUE["melt_open"] - VALUE["melt_shade"] * trees, float)
            p_net = np.ascontiguousarray(pr_m[:, :, None, :] * (1.0 - catch[..., None]), float)
            solid = s["snow"]
            if self._snow_liquid is not None:
                exposed, sheltered = self._snow_liquid
                solid = np.maximum(0.0, solid - ((1 - eq.SNOW_SHELTER) * exposed + eq.SNOW_SHELTER * sheltered))
            excess = np.minimum(self._snow_excess, np.maximum(solid, 0.0) / eq.SNOW_SHELTER)
            bare = np.ascontiguousarray(solid - eq.SNOW_SHELTER * excess, float)
            drift = np.ascontiguousarray(solid + (1.0 - eq.SNOW_SHELTER) * excess, float)
            cover, liquid, bare_depth = eq.snow_step(np.ascontiguousarray(tas, float), p_net, melt_rate, transfer, float(self.snow_relief), bare, drift, self._soil > 0, weather, self.snow_taper, self.snow_retention, self._snow_liquid, self.snow_drift_melt, self.snow_spare_thaw, scale, self.snow_rain_heat)
            self._snow_excess = np.where((self._soil > 0)[:, None, None], np.maximum(drift - bare, 0.0), 0.0)
            self.snow_days, self.snow_bare = cover, bare_depth
            delta = p_net - liquid
            white = np.ascontiguousarray(np.where(delta > 0, np.divide(delta, p_net, out=np.zeros_like(delta), where=p_net > 0), 0.0), float)
            thaw = np.ascontiguousarray(np.where(delta < 0, -delta, 0.0), float)
        else:
            white = np.ascontiguousarray(np.broadcast_to(eq.snow_share(tas, self.snow)[:, :, None, :], water.shape), float)
            thaw = np.ascontiguousarray(np.broadcast_to(eq.thaw(tas[:, :, None], trees[..., None], self.melt), water.shape))
        index = self._in("index", np.broadcast_to(_fixed(p.habitats), shape))
        grows = tas >= VALUE["grow_t"]
        gave, flow = np.empty(tas.shape), np.array(np.broadcast_to(0.0 if self.net is not None and np.ndim(flow) == 0 and np.isinf(flow) else flow, tas.shape), float)
        near = np.ascontiguousarray(np.broadcast_to(1.0 if p.near is None else p.near, shape[:2]), float)
        rounds, streams = self._rounds()
        given = (
            Stores(s["soil"], s["subsoil"], s["snow"], s["held"], s["table"], s.get("bog_slow", self._no_bog_slow)),
            Under(by_habitat(g.area), np.array([h == BANK for h in p.habitats]), self._ranks(), *(by_habitat(v) for v in (
                g.height, self.cap, self.cap_top, g.soil_depth, self._hyd, self.top_roots, self._base, self._held_yield, self._seep, self._loose, self._fall, self._moss, self._feed, self._sink, self._through, self._free, self._mound, self._split)),
                *(by_place(v) for v in (self._yield, self._top, self._recession)), near, by_place(self._sea)),
            How(self._soil, self._table, self._steps, self.beta, DAYS, self.level == "mean", float(self.passes), self.pressure_leak, self.upward_floor, self.bypass_perch, self.spill_last, self.within_step, float(self.share_draw), self.share_climb, self.side_passes, float(self.bog_baseflow), float(self.bog_baseflow_days or 0.0), ROOTS_FIRST.index(self.roots_first)),
            Months(pr_m, monthly(pet), white, thaw, flow, monthly(stage), monthly(head), np.ascontiguousarray(grows), catch, demand, np.ascontiguousarray(index)),
            Done(*f.values(), flux, *sums, water, gave),
            Joined(*streams, self.free, np.asarray(self.net_land, float)),
        )  # fmt: skip
        for work in rounds:
            if len(work) == 1:
                _months(*given, *work[0])
            else:
                deque(_pool(nb.get_num_threads(), os.getpid()).map(lambda w: _months(*given, *w), work), 0)
        self.sent = gave
        self.books[..., :4] += flux
        return f, sums, grows, water

    def _ranks(self) -> np.ndarray:
        """Each habitat's place in DOWNHILL, by the name before any comma; -1 for the rest, and for all without `downhill`."""
        kinds = [h.split(",")[0] for h in self.places.habitats]
        return np.array([DOWNHILL.index(k) if self.downhill and k in DOWNHILL else -1 for k in kinds])

    def _rounds(self) -> tuple[list, tuple]:
        """The rounds of work for `_months`, each a list of (run, places) that go side by side, and the places that feed each place's stream."""
        runs, n = self.seen.shape[:2]
        cut = PIECES * nb.get_num_threads() if runs * n > ALONE else 1
        if self._cut is None or self._cut[0] != cut:
            rounds = [np.array_split(np.arange(n), min(cut, n) or 1)] if self.net is None else pieces(self.net, cut)
            streams = (np.zeros(0, int), np.zeros(n + 1, int)) if self.net is None else feeders(self.net)
            self._cut = cut, [[(r, p) for p in part for r in range(runs)] for part in rounds if part], streams
        return self._cut[1:]

    def year(self, climate: dict[str, np.ndarray], keep: bool = False) -> dict[str, np.ndarray]:
        """Twelve months from (runs, places, 12) climate, with `flow`, `stage`, `flooded` and `head` as `month` takes them. Returns, by habitat, `index` (water drawn over
        water wanted) and `wetness`, both over months of 5.5 degC or more; and `water_depth`, m below the surface in each of the
        twelve months, the mean over the month: 0 at the surface, nan without a water table or without ground."""
        shape = self.seen.shape
        months = []
        if keep or "flooded" in climate:
            e, d, w, n = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros((*shape[:2], 1))
            deep = np.empty((*shape, 12))
            sd_list, sb_list = [], []
            for m in range(12):
                t = self._in("tas", climate["tas"][..., m])
                f = self.month(climate["tas"][..., m], climate["pr"][..., m], climate["pet"][..., m], *(climate[k][..., m] if k in climate else v for k, v in (("flow", np.inf), ("stage", 0.0), ("flooded", None), ("head", np.inf))))
                on = (t >= VALUE["grow_t"])[..., None]
                e, d, w, n = e + f["evap"] * on, d + f["want"] * on, w + f["wet"] * on, n + on
                deep[..., m] = f["deep"]
                if self.snow in eq.DAILY_SNOW_RULES:
                    sd_list.append(self.snow_days)
                    sb_list.append(self.snow_bare)
                if keep:
                    months.append(f | {k: v.copy() for k, v in self.state.items()})
            if sd_list:
                self.snow_days = np.concatenate(sd_list, -1)
                self.snow_bare = np.concatenate(sb_list, -1)
        else:
            given = [np.stack([self._in(k, np.asarray(climate[k][..., m], float)) for m in range(12)], -1) if k in self.supply or k in self.scale else np.asarray(climate[k], float)
                     for k in ("tas", "pr", "pet")]
            _, (e, d, w), grows, deep = self._run(*given, **{k: climate[k] for k in ("flow", "stage", "head") if k in climate})
            n = grows.sum(-1, keepdims=True).astype(float)
        fixed = np.broadcast_to(_fixed(self.places.habitats), shape)
        index = np.where(d > 0, np.minimum(e / np.maximum(d, 1e-9), 1.0), 1.0)
        index = np.where((self._soil == 0)[:, None, None], self._in("index", fixed), index)
        wet = np.where((self._table > 0)[:, None, None], w / np.maximum(n, 1), self.places.wetness)
        out = {"index": index, "wetness": np.clip(self._in("wetness", wet), 0.0, 1.0), "water_depth": deep}
        if keep:
            out["months"] = {k: np.stack([f[k] for f in months], -1) for k in months[0]}
        return out

    def water_depth(self, held: np.ndarray) -> np.ndarray:
        """Depth (m) to water held over the floors: `held` is mm, (places, habitats) or, where each run has its own ground, with runs first."""
        return np.vectorize(_depth)(held, self._base, self._held_yield, self._loose)

    def table_level(self, height: np.ndarray, table: np.ndarray | None = None, run: int = 0) -> np.ndarray:
        """Height (m) of the water table over the stream, under ground `height` m over it: (places,) or with more axes behind, as habitats. Worked from
        the store now, it gives runs first, and `height` has them first too where each run has its own ground. Or it is worked from `table` (mm; places first, then any axes, as years and months), held by ground and water level of run `run`."""
        sy, mean, sea = self._yield, (self.ground.area * self.ground.height).sum(-1), self._sea
        tidal, height = np.isin(self._table, [TABLE.index("river"), TABLE.index("limited")]), np.asarray(height, float)
        if table is None:
            s, tidal = self.state["table"], tidal[:, None]
            runs = s.ndim - sy.ndim  # one axis more than the ground has, unless every run has its own
        else:
            s, tidal, runs = np.asarray(table, float), tidal[run], 0
            sy, mean, sea = (v[run] if v.ndim > 1 else v for v in (sy, mean, sea))
        n = max(height.ndim, s.ndim - runs)
        wide = lambda v, axes: np.reshape(v, np.shape(v) + (1,) * (axes - np.ndim(v)))  # noqa: E731
        s, tidal, sy, mean, sea, height = wide(s, n + runs), wide(tidal, n + runs), *(wide(v, n) for v in (sy, mean, sea)), wide(height, n if table is not None else height.ndim)
        mound = np.where(mean > 0, np.maximum(height, 0.0) / np.where(mean > 0, mean, 1.0), 1.0) if self.table_shape == "sloped" else np.ones(height.shape)
        return np.vectorize(_sloped, otypes=[float])(s / (1000 * sy), np.where(tidal, sea / (1000 * sy), -np.inf), mound)

    # ---- books -----------------------------------------------------------------------------------

    def stored(self) -> np.ndarray:
        """Water held (mm over the place's land), (runs, places)."""
        s = self.state
        return ((s["soil"] + s["subsoil"] + s["snow"] + s["held"]) * self.ground.area).sum(-1) + s["table"] + s.get("bog_slow", 0.0)

    def residual(self) -> np.ndarray:
        """Water unaccounted for since the start, mm: zero but for rounding."""
        rain, caught, evap, stream, edited = np.moveaxis(self.books, -1, 0)
        return rain + edited - caught - evap - stream - (self.stored() - self.start)
