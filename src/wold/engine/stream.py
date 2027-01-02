"""What the streams of a square can lend to the ground beside them, for the table level `limited`, read off the national river lines.

The lines (wold.rivers) hold every channel of Great Britain at 50 m with its flow, so nothing is routed here. They follow today's mapped
channels; those people dug are left out. A stream is counted by the square kilometre, as in the runs on single places: the ground of one
square kilometre may draw on the largest stream beside it, and what one square takes is not missed by the next downstream."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage

from ..grid import YEAR_S, Grid
from ..habitat import P as BED
from ..rivers import P as RIVER
from ..rivers import map_soil
from ..sources import Raw
from ..sources.climate import USUAL, asked_by
from ..store import fetch, load_manifest
from .core import Engine
from .params import DAYS, SQUARE_M, TEXTURES, VALUE
from .site import Places
from .weather import Record, Weather

DEEP_M, SEASON_D = 5.0, 183.0  # prior: ground the water spreads through, and for how long
PIXEL_M, FAR_M = 50, 5000  # the lines' pixels; prior: streams further off are not looked for
WEST, NORTH, ACROSS = 0, 1_230_000, 13_200  # the lines' grid (rivers.BRITAIN)
BARE_CHALK_BANKFULL = (7.7, 1.95)  # measured: bankfull over mean flow at <5% and >=40% bare chalk, build gauges (experiments/bare_chalk_floor.yaml)

OPEN_ROCK = ("chalk", "limestone", "sandstone", "conglomerate_breccia", "unconsolidated_tertiary")  # assumed: rock that feeds and drains a plain over it (experiments/gravel_floor.yaml)
OPEN_COVER = ("glaciofluvial_sand_gravel", "river_terrace")  # assumed: loose deposits that do


@dataclass
class Streams:
    near: np.ndarray  # (cells,), share of each cell's land behind the bank that its stream feeds
    flow: np.ndarray  # (recorded years and the average one, streams, 12), mm over a square kilometre
    index: np.ndarray  # (cells,), which stream is each cell's


def reach(places: Places) -> np.ndarray:
    """How far (m) water spreads from a stream into each place's ground in a season: sqrt(K D t / yield)."""
    e = Engine(places, ["off"], ["off"], ["off"])
    k = (e._hyd[..., 0] * places.area).sum(-1) / 1000
    return np.sqrt(k * DEEP_M * SEASON_D / e._yield)


def flow_swing(tas, pr, pet, record: Record) -> np.ndarray:
    """Runoff of some cells together, (years + 1, 12), over that of their mean year. The last row is the average year's. `record` has one place."""
    n, years = len(tas), len(record.years)
    same = Record(record.years, *(np.repeat(getattr(record, k)[:, :1], n, 1) for k in ("tas", "pr", "pet")))
    w = Weather(tas, pr, pet, same, np.arange(years)[None], np.zeros(2, int), ["simple", "off"])
    e = Engine(map_soil(n), ["fine"] * 2, ["simple"] * 2, ["off"] * 2, cover="grass")
    out = np.zeros((2, years, 12))
    for y in range(-3, years):  # three years to settle
        year = w.year(max(y, 0))
        for month in range(12):
            before = e.books[..., 3].copy()
            e.month(*(year[k][..., month] for k in ("tas", "pr", "pet")))
            if y >= 0:
                out[:, y, month] = (e.books[..., 3] - before).mean(1)
    return np.concatenate([out[0], out[1, -1:]]) / out[0].sum(1).mean()


def some(ok: np.ndarray, most: int = 100) -> np.ndarray:
    """(n, 2) rows and columns of up to `most` of the cells marked `ok`, spread evenly."""
    land = np.argwhere(ok)
    return land[np.unique(np.linspace(0, len(land) - 1, most).round().astype(int))]


def beside(lines: Path, raw, bounds) -> tuple[np.ndarray, np.ndarray]:
    """For the 50 m pixels of a box, north first: distance (m) to the nearest natural channel, and that channel's mean flow (m3/s).
    Where none lies within FAR_M: infinity and 0. `raw` finds OS Open Rivers, which says what was dug."""
    from ..sources.ground import _links, _rasterize

    x0, y0, x1, y1 = (round(v / PIXEL_M) for v in bounds)
    pad = FAR_M // PIXEL_M
    top, left = NORTH // PIXEL_M - y1 - pad, x0 - WEST // PIXEL_M - pad
    shape = y1 - y0 + 2 * pad, x1 - x0 + 2 * pad
    with np.load(lines) as z:
        r, c = np.divmod(z["cell"], ACROSS)
        on = (r >= top) & (r < top + shape[0]) & (c >= left) & (c < left + shape[1])
        flow = np.zeros(shape)
        flow[r[on] - top, c[on] - left] = z["flow"][on].mean(1)
    grid = Grid("EPSG:27700", PIXEL_M, *(PIXEL_M * v for v in (x0 - pad, y0 - pad, x1 + pad, y1 + pad)))
    line, dug = _links(raw, grid.bounds)
    drawn = lambda which: _rasterize([(v, 1) for v in line[which]], grid, all_touched=True) > 0 if which.any() else np.zeros(shape, bool)  # noqa: E731
    flow[drawn(dug) & ~drawn(~dug)] = 0
    inner = slice(pad, -pad), slice(pad, -pad)
    if not flow.any():
        return np.full(shape, np.inf, "float32")[inner], np.zeros(shape, "float32")[inner]
    d, at = ndimage.distance_transform_edt(flow == 0, return_indices=True)
    d, q = PIXEL_M * d[inner], flow[tuple(at)][inner]
    return np.where(d <= FAR_M, d, np.inf).astype("float32"), np.where(d <= FAR_M, q, 0).astype("float32")


def limits(places: Places, bounds: Sequence[float], res: float, rows: ArrayLike, columns: ArrayLike, record: Record, lines: Path, nation: Path, raw: Raw, cache: Path | None = None, evaporation: str = USUAL) -> Streams:
    """The streams of many cells of one box. `places` is what `read_cells` gave for `rows` and `columns`, which count cells of `res` metres from
    the north-west corner of `bounds`; `record` has one place, so all streams have their dry years together. `lines` is the file of
    python -m wold.rivers. How the flow swings is that of `nation`, a national store, under the record's weather. Its own
    land would leave a stream of the dry east with 0.02 of its mean flow in the driest month of twenty, where gauges have 0.19 and the
    whole country gives 0.20 (experiments/dry_months.py). With `cache`, a folder, what is read off the lines is kept there.

    `evaporation`: the national store's that the flow swings by. For an Engine: places.near = s.near, and each month flow = s.flow[year][s.index]."""
    if res % PIXEL_M or SQUARE_M % res:
        raise ValueError(f"cells must be a whole number of {PIXEL_M} m pixels and fit in {SQUARE_M} m, not {res}")
    if any(v % SQUARE_M for v in bounds):
        out = [math.floor(v / SQUARE_M) * SQUARE_M for v in bounds[:2]] + [math.ceil(v / SQUARE_M) * SQUARE_M for v in bounds[2:]]
    else:
        out = list(bounds)
    lines = Path(lines)
    if not lines.exists():
        raise FileNotFoundError(f"{lines}: the national river lines, python -m wold.rivers")
    says = [out, lines.stat().st_size, lines.stat().st_mtime_ns, FAR_M]
    saved = Path(cache) / f"streams-{hashlib.sha256(json.dumps([float(v) for v in says[0]] + says[1:]).encode()).hexdigest()[:12]}.npz" if cache else None
    if saved and saved.exists():
        with np.load(saved) as z:
            d, q = z["d"], z["q"]
    else:
        d, q = beside(lines, raw, out)
        if saved:
            saved.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=saved.parent, suffix=".npz", delete=False) as f:
                np.savez_compressed(f, d=d, q=q)
            os.replace(f.name, saved)
    f, k = round(res / PIXEL_M), SQUARE_M // PIXEL_M
    r = np.asarray(rows) * f + round((out[3] - bounds[3]) / PIXEL_M)
    c = np.asarray(columns) * f + round((bounds[0] - out[0]) / PIXEL_M)
    far = reach(places)
    at = np.arange(f)
    here = d[r[:, None, None] + at[:, None], c[:, None, None] + at]  # (cells, f, f)
    share = np.exp(-here / np.maximum(far, 1e-6)[:, None, None]).mean((1, 2))
    bank = places.area[:, [h == "riverbank" for h in places.habitats]].sum(1)  # watered by itself, and the nearest ground of all
    share = np.maximum(share - bank, 0) / np.maximum(1 - bank, 1e-6)
    most = q.reshape(q.shape[0] // k, k, q.shape[1] // k, k).max((1, 3))
    square, index = np.unique(r // k * most.shape[1] + c // k, return_inverse=True)
    t = asked_by(fetch(load_manifest(nation, "open")["bounds"], "open", nation).fields, evaporation)
    pick = some(np.isfinite(t["pr"]).all(-1) & np.isfinite(t["pet"]).all(-1) & (t["land_fraction"] > 0.5))
    months = flow_swing(*(t[v][pick[:, 0], pick[:, 1]].astype(float) for v in ("tas", "pr", "pet")), record)
    mm = most.ravel()[square] * YEAR_S / 1000  # m3/s, as mm a year over a square kilometre
    return Streams(share, mm[:, None] * months[:, None, :], index)


def chalk_floor(places: Places, *, cover: Sequence[str] | None = None, tight_mm: float | None = None, open_share: float | Sequence[float] | None = None) -> np.ndarray:
    """Build Places.through (mm/day) for a chalk spring trial with Engine(upward_floor=True).

    Only occupied floodplains over local chalk can draw on the supplied head.
    By default even chalk under till can supply water. Give superficial
    cover names and tight_mm together to limit conductivity under tight
    cover to tight_mm mm/day (zero closes it). With open_share (one fraction
    or one per place), that fraction of each tight floor still conducts
    at the soil rate. Both paths see the same head. The actual flux also
    depends on head. Basin chalk sets river stage separately.
    """
    if places.rock is None or len(places.rock) != len(places.names):
        raise ValueError("chalk_floor needs bedrock for each place")
    on = (np.asarray(places.rock)[:, None] == "chalk") & (np.asarray(places.habitats) == "floodplain") & (places.area > 0)
    through = np.zeros(places.area.shape)
    through[on] = [TEXTURES[k][2] for k in places.texture[on]]
    if cover is not None or tight_mm is not None or open_share is not None:
        from ..sources.ground import SUPERFICIAL, TIGHT_COVER

        if tight_mm is None or not np.isfinite(tight_mm) or tight_mm < 0:
            raise ValueError("need finite non-negative tight_mm with cover")
        if np.shape(cover) != (len(places.names),) or not np.isin(cover, SUPERFICIAL).all():
            raise ValueError("need one mapped cover name per place")
        tight = np.isin(cover, [SUPERFICIAL[i] for i in TIGHT_COVER])
        share = np.asarray(0.0 if open_share is None else open_share, float)
        if share.shape not in ((), (len(places.names),)) or not np.all((0 <= share) & (share <= 1)):
            raise ValueError("need open_share between zero and one, scalar or one per place")
        fraction = np.broadcast_to(share, tight.shape)[tight, None]
        limited = np.minimum(through[tight], tight_mm)
        through[tight] = limited + fraction * (through[tight] - limited)
    return through


def gravel_floor(places: Places, cover: Sequence[str]) -> np.ndarray:
    """Places.through (mm a day) for plains that trade water with the ground below, up and down: occupied floodplains where the map shows
    open rock (OPEN_ROCK) or an open loose deposit (OPEN_COVER), at their soil's own rate. Other plains stay shut. Give `Engine` the
    level from `mounded` as `head`, and leave `upward_floor` off. Gravel under mapped alluvium is not on the map, so it is missed."""
    from ..sources.ground import SUPERFICIAL

    if places.rock is None or len(places.rock) != len(places.names):
        raise ValueError("gravel_floor needs bedrock for each place")
    if np.shape(cover) != (len(places.names),) or not np.isin(cover, SUPERFICIAL).all():
        raise ValueError("need one mapped cover name per place")
    under = np.isin(places.rock, OPEN_ROCK) | np.isin(cover, OPEN_COVER)
    on = under[:, None] & (np.asarray(places.habitats) == "floodplain") & (places.area > 0)
    through = np.zeros(places.area.shape)
    through[on] = [TEXTURES[k][2] for k in places.texture[on]]
    return through


def mound(rain, hill, half_m, transmits: float, at_m=None) -> np.ndarray:
    """How far (m) ground water in a strip of gravel stands over its river, steady: `rain` that reaches it from above, mm a day, and `hill` coming in at the back, m2 a day for a
    metre of river. The strip is `half_m` wide from river to hill. The mean over the strip, or the height `at_m` from the river."""
    b, a = np.asarray(half_m, float), np.asarray(rain, float) / 1000
    if at_m is None:
        return (a * b**2 / 3 + np.asarray(hill) * b / 2) / transmits
    x = np.asarray(at_m, float)
    return (a * (b * x - x**2 / 2) + np.asarray(hill) * x) / transmits


def mounded(under, rain, hill, half_m, transmits: float = VALUE["mound_transmits"]) -> np.ndarray:
    """`under_plain`'s depth, (years, places, 12), less the mound that the plain's own rain and the hill's water make in the gravel. `rain`, mm a day, and `hill`, m2 a day for
    a metre of river, have the same shape; `half_m` is (places,). The mound follows its steady height by `lag`, carried from month to month and year to year, and starts
    at the first year's mean. What would stand over the ground seeps out. Where `under` is infinite, no river, it stays so."""
    under, rain, hill, half = (np.asarray(v, float) for v in (under, rain, hill, half_m))
    if not (under.shape == rain.shape == hill.shape) or half.shape != under.shape[1:2] or not transmits > 0:
        raise ValueError("need under, rain and hill of one shape, a half width for each place and transmits over zero")
    over = mound(rain, hill, half[:, None], transmits)
    keep, level = np.exp(-DAYS / np.maximum(lag(half, transmits=transmits), 1e-6)), over[0].mean(-1)
    for y in range(len(over)):
        for m in range(12):
            level = over[y, :, m] + (level - over[y, :, m]) * keep
            over[y, :, m] = level
    return np.maximum(under - np.where(np.isfinite(under), over, 0), 0)


def bankfull_ratio(chalk, ends=BARE_CHALK_BANKFULL, area_ratio=1.0, slope_ratio=1.0, powers=(0.0, 0.0), geometric: bool = False):
    """Bankfull flow divided by mean flow for use in under_plain.

    Interpolate the two ratios for no chalk and all chalk by basin share (linearly, or geometrically when
    `geometric` is true). Scale the excess above mean flow by basin area and channel slope relative
    to the reference basin. Zero powers recover the chalk rule.
    """
    share = np.asarray(chalk, float)
    area, slope = np.asarray(area_ratio, float), np.asarray(slope_ratio, float)
    if not (np.all((0 <= share) & (share <= 1)) and np.all(area > 0) and np.all(slope > 0) and min(ends) >= 1):
        raise ValueError("need a chalk fraction, positive area and slope ratios and bankfull at least mean flow")
    base = ends[0] * (ends[1] / ends[0]) ** share if geometric else ends[0] + (ends[1] - ends[0]) * share
    return 1 + (base - 1) * area ** powers[0] * slope ** powers[1]


def under_plain(flow, deep, lag_days, bankfull=BED["bankfull_x_mean"], *, monthly_mean: bool = False, roughness=1.0) -> np.ndarray:
    """How far (m) ground water under a floodplain stands below it, (years, places, 12), from the river's `flow` by month, the same shape, and its
    depth `deep` (places,) at mean flow, m. The river fills its bed to the plain at `bankfull` times its mean flow (a number, or one a place) and is deep as its flow to a power; the
    ground water follows it with a delay of `lag_days`. With monthly_mean, return the mean during each month
    under constant river stage. Otherwise return the level at month end. Optional `roughness` (scalar, (12,),
    (places, 12) or flow's shape; positive, default 1) multiplies Manning's n relative to the bare winter channel
    so depth scales as (roughness * flow)^b."""
    f = np.asarray(flow, float)
    f = np.maximum(f, 0.0) / np.maximum(f.mean((0, 2), keepdims=True), 1e-9)
    r = np.asarray(roughness, float)
    if r.shape not in ((), (12,), f.shape[1:], f.shape) or not np.all(np.isfinite(r) & (r > 0)):
        raise ValueError("need finite positive roughness as a scalar, (12,), (places, 12) or flow's shape")
    power = RIVER["station_depth_exp"]
    river = np.maximum(np.asarray(deep, float)[None, :, None] * (np.asarray(bankfull, float).reshape(-1, 1) ** power - (r * f) ** power), 0.0)
    series, keep = river.transpose(0, 2, 1).reshape(-1, f.shape[1]), np.exp(-DAYS / np.maximum(np.asarray(lag_days, float), 1e-6))
    out, level = np.empty_like(series), series[:12].mean(0)
    if monthly_mean:
        # Integrate exp(-t / lag) over the month. Zero lag follows the river instantly.
        tau = np.asarray(lag_days, float)
        if not np.all(np.isfinite(tau) & (tau >= 0)):
            raise ValueError("need finite non-negative lag_days")
        weight = -np.expm1(-DAYS / np.maximum(tau, 1e-6)) * (tau / DAYS)
    for i, now in enumerate(series):
        if monthly_mean:
            out[i] = now + (level - now) * weight
        level = now + (level - now) * keep
        if not monthly_mean:
            out[i] = level
    return out.reshape(f.shape[0], 12, -1).transpose(0, 2, 1)


def lag(half_m, yields: float = VALUE["gravel_yield"], transmits: float = VALUE["gravel_transmits"]) -> np.ndarray:
    """Days by which ground water under a plain `half_m` wide on each side follows its river: 4 S b2 / (pi2 T)."""
    return 4 * yields * np.asarray(half_m, float) ** 2 / (np.pi**2 * transmits)
