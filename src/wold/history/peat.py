"""Peat that grows on wold's own water, from bare mineral soil (experiments/bog_growth.yaml, bog_history.yaml, peat_nation.yaml).

Known to be wrong: bogs begin thousands of years too early, and flat ground under much rain grows 5 to 20 m."""

from dataclasses import replace

import numpy as np
from scipy.special import exp1, gamma, gammainc

from ..engine import Engine, Places
from ..engine.core import _look
from ..engine.params import CANOPY, COVER_TEXTURE

START = 11_700  # years before 1950
DENSITY, FRESH = 128.0, 50.0  # kg/m3, of peat and of litter
OXIC, ROT = 0.0215, 1e-4  # rot a year at 10 degC, above the water and in it
LITTER_K, SEDGE_K = 0.22, 0.57  # rot of a year's litter at first, a year: bog plants, and sedges
DROWNED, FADE_M = 0.3, 0.3  # rot at the water over the best rate, and the depth under it in which that falls by e: Frolking et al. 2010, eq. 9
SEDGE_ROOTS, BOG_ROOTS = 0.80, (0.15, 0.13)  # share of growth under ground: sedges; in a bog that of its sedges, and of its shrubs and forbs
ROOTS_E, ROOTS_M = 0.3 / np.log(5), 0.2  # m: sedge roots thin by e in this, 80 % of them in the top 0.3 m; other roots are spread evenly to the water, or to this
SOIL_M, LITTER_M, BOG_M = 0.5, 0.3, 0.1  # m: soil at the start, the depth litter gathers in, and the peat that makes a bog
PLANTS = ((0.55, 0.09, 1.25), (0.45, 0.37, 2.1))  # moss, and a bog's other plants: share of growth, rot of a year's litter at first (Frolking et al. 2010, table 1), and times as fast for 10 degrees (Mao et al. 2018; the rest 1.84 to 2.35)
MER_BLEUE = 6.0 + 15.85 * np.sin(np.pi * (np.arange(12) - 3) / 6)  # degC by month, where those rots were set: Moore et al. 2007, a sine through its January and July
DEEP_M = 2.0  # prior: reeds and sedges grow under this much water, and lay peat
REACH_M = 1.0  # prior: peat this deep stands over the water that feeds a fen, and lives on rain as a bog
SHUT = 1e-12  # mm a day: next to nothing, but the engine still sends the water sideways over the layer
BLANKET_WARMEST = 14.5  # degC, mean of the warmest month, over which no blanket bog is found: Gallego-Sala and Prentice 2013, p. 152, from a world map with Britain in it
HILL_K = 6.0  # m a day: sideways conductivity of an old hillside soil over 0.35 m, Svartberget (Seibert et al. 2003, experiments/hill_speed.yaml)
CLOG_YR = 5000.0  # years in which young hillside conductivity falls by e, middle of 3,900 and 6,700 (Maier and van Meerveld 2021, experiments/peat_early.yaml)
CLOG_RATIO = 11.66  # ratio of fresh-moraine to mature subsurface conductivity (5-40 cm pooled fit with stratum intercepts, n=144, Maier and van Meerveld 2021)
CLOG_ASYMP_YR = 2848.0  # relaxation timescale (years) of asymptotic clogging toward mature HILL_K (same fit; dAIC=-12.3 over pure exponential)
CORE_SCALE = 6.1  # hillslope conductivity over small cores, middle of 5.8 and 6.4 (Di Prima et al. 2017, experiments/peat_early.yaml); kept on clayey drift
CREEP = (6.93223, -0.22702, 0.02419, -0.10673)  # ln(cm a year) of bog lateral spread: intercept, slope (deg), fines (%), latitude (deg N) (Juselius-Rajamaki et al. 2023, table 3)
CREEP_FLOOR_M = 50.0  # m: least lateral step between adjacent terrain fifths (one 50 m Terrain-50 pixel)
SPREAD = 0.3  # prior: swing of a month's rain, of its log
EVERY, YEARS = 100, 20  # years between moves of the ground, and years of water worked for each (checks/SCORECARDS.md, 0.7)

WASHED = 3.0  # t/km2 a year of solid peat from peat catchments under whole vegetation, the middle of six
RULES = {  # sets of rules by name. `sea`: fens where the water, backed up by the sea, makes them; else on every floodplain, fed
    "standard": {"drowned": True, "roots": True, "sea": True},
    "cool": {"drowned": True, "roots": True, "sea": True, "warmest": BLANKET_WARMEST},  # as standard, and no rain-fed bog gathers where summers are too warm. Not the set that met the marks in experiments/thin_floor.yaml: scored there by itself, it is better placed than standard and grows half as much bog again as is mapped
    "litter": {"drowned": True, "roots": False, "sea": False},
    "plain": {"drowned": False, "roots": False, "sea": False},
}


def made(tas):
    """Peat plants add, m a year, from the year's mean warmth."""
    return 0.06006 * np.maximum(tas, 0) ** 1.134 / DENSITY


def warmth(tas):
    """Rot over that at 10 degC."""
    return np.where(tas < -4, 0, np.where(tas > 5, 2.2 ** ((tas - 10) / 10), 2.2**-0.5 * 3.7 ** ((tas - 5) / 10)))


def _by_plant(tas, litter, way):
    """What is left of moss, and of a bog's other litter, after `way` m of litter has buried it. Each part rots by dm/dt = -k m^2 / m0, k warmed month by month over
    that at Mer Bleue with none in frost, and what is left of both is what buries them. `tas`: months last."""
    rot = lambda t, q: np.where(t > 0, q ** (t / 10), 0.0).mean(-1)  # noqa: E731
    k = [np.maximum(first * rot(tas, q) / rot(MER_BLEUE, q), 1e-6) for _, first, q in PLANTS]
    over = way * FRESH / np.maximum(litter, 1e-3)
    lo, hi = np.zeros(np.broadcast_shapes(over.shape, k[0].shape)), np.maximum(k[0], k[1]) * over  # log(1 + k t) of the faster part
    fast = np.maximum(k[0], k[1])
    for _ in range(50):
        mid = (lo + hi) / 2
        t = np.expm1(np.minimum(mid, 500)) / fast
        far = sum(a * np.log1p(v * t) / v for (a, _, _), v in zip(PLANTS, k, strict=True)) > over
        lo, hi = np.where(far, lo, mid), np.where(far, mid, hi)
    t = np.expm1(np.minimum(hi, 500)) / fast
    return [1 / (1 + v * t) for v in k]


def _roots(rate, water, sedge: bool):
    """Share of root litter that gets through to old peat, where `rate` is the rot for each metre on its way through air, with water `water` m down. Under the
    water what is left of the way is DROWNED x FADE_M, less by e for each FADE_M. The integral over the depths roots are put at."""
    below = DROWNED * FADE_M * rate
    if sedge:
        n, a = FADE_M / ROOTS_E, rate - 1 / ROOTS_E
        wet = np.exp(-water / ROOTS_E) * n * gammainc(n, below) * gamma(n) / below**n
        a = np.where(np.abs(a) < 1e-6, 1e-6, a)
        return wet + (np.exp(-below - water / ROOTS_E) - np.exp(-below - rate * water)) / (ROOTS_E * a)
    deep = np.maximum(water, ROOTS_M)
    wet = FADE_M / deep * (exp1(below * np.exp(-(deep - water) / FADE_M)) - exp1(below))
    return wet - np.exp(-below) * np.expm1(-rate * water) / (rate * deep)


def thicken(peat, water, tas, years, sedge=False, rot=ROT, drowned=True, roots=True, wastes=False, months=None, exposed=None, gathers=1.0, raw_k=0.0, *, rot_months=None):
    """Peat depth, m, after `years` with the water at `water` m down, one value for each of some years first. Litter rots slower the more it has
    rotted, dm/dt = -k m^2 / m0, until the water covers it. Litter and rot are averaged over the years and not the water, for they fall off so fast
    with depth that wet years bring most of the peat. `drowned`: litter rots on under the water until it is buried, which in peat that grows with its water
    comes to the same as water DROWNED x FADE_M deeper. `roots`: part of the litter is put under ground, as Frolking's plants do; with `drowned` only.
    `wastes`: peat over the water and under LITTER_M rots as in air, till the top has come down to that over the water.
    `months`: warmth by month, months last; a bog's litter is then moss and other plants, each rotting by its own warmth. Roots, all of the other plants, take that litter's mean rot
    down to the water. With bounded litter paths, exposed gives the fraction of time the whole column is in air.
    `rot_months`: monthly temperatures for old peat alone, paired with monthly exposure fractions (months last).
    `gathers`: fraction of fresh input retained, from 0 to 1.
    `raw_k`: initial litter rot a year while `peat < BOG_M` (raw mineral soil before bog moss establishes); 0 uses LITTER_K throughout."""
    if not np.isfinite(raw_k) or raw_k < 0:
        raise ValueError("`raw_k` must be 0 or more")
    if rot_months is not None:
        if exposed is None or np.shape(exposed)[-1:] != (12,) or np.shape(rot_months)[-1:] != (12,):
            raise ValueError("monthly rot needs twelve exposures and temperatures")
        rots = ((rot + (OXIC - rot) * exposed) * warmth(rot_months)).mean(-1)
    elif exposed is None:
        rots = np.where(water > np.maximum(peat, LITTER_M), OXIC, rot).mean(0) * warmth(tas)
    else:
        rots = (rot + (OXIC - rot) * exposed) * warmth(tas)
    litter, reaches = made(tas) * DENSITY, gathers * made(tas) * DENSITY
    way = water + DROWNED * FADE_M * drowned
    if months is not None:
        if raw_k:
            raise ValueError("`raw_k` cannot be combined with `by_plant`")
        if np.any(sedge) or not (roots and drowned):
            raise ValueError("litter by plant is a bog's, with its roots and its rot under water")
        moss, rest = _by_plant(months, litter, np.maximum(way, 1e-6))
        rate = -np.log(rest) / np.maximum(way, 1e-6)
        wet, others = _roots(rate, np.maximum(water, 0), True), _roots(rate, np.maximum(water, 0), False)
        left = PLANTS[0][0] * moss + (PLANTS[1][0] - sum(BOG_ROOTS)) * rest + BOG_ROOTS[0] * wet + BOG_ROOTS[1] * others
        return _kept_peat(peat, water, tas, years, rots, reaches * left, wastes)
    bog_k = np.where(peat >= BOG_M, LITTER_K, raw_k) if raw_k else LITTER_K
    rate = np.where(sedge, SEDGE_K, bog_k) * FRESH / np.maximum(litter, 1e-3)
    left = np.exp(-rate * (way))
    if roots:
        if not drowned:
            raise ValueError("litter put in as roots needs its rot under water: drowned=True")
        wet, others = _roots(rate, np.maximum(water, 0), True), _roots(rate, np.maximum(water, 0), False)
        left = np.where(sedge, left + SEDGE_ROOTS * (wet - left), left + BOG_ROOTS[0] * (wet - left) + BOG_ROOTS[1] * (others - left))
    return _kept_peat(peat, water, tas, years, rots, reaches * left, wastes)


def _kept_peat(peat, water, tas, years, rots, reaches, wastes):
    """Peat after `years` where `reaches` kg/m2 a year gets through to the water."""
    gain = reaches.mean(0) / DENSITY
    dry = np.clip(water - LITTER_M, 0, peat).mean(0) if wastes else 0.0
    kept = np.where(rots > 0, gain * -np.expm1(-rots * years) / np.where(rots > 0, rots, 1.0), gain * years)  # nothing rots under -4 degC
    return np.maximum(peat * np.exp(-rots * years) + kept + dry * np.expm1(-OXIC * warmth(tas) * years), 0)


def ground(peat, bare, texture):
    """Soil depth and texture where `peat` m of peat lies over mineral soil."""
    on = peat >= BOG_M
    return {"soil_depth": np.where(on, np.maximum(peat, LITTER_M), bare)[..., None], "texture": np.where(on[..., None], COVER_TEXTURE["peat"], texture)}


def weather(climate: dict, runs: int, rng) -> dict:
    """One year drawn from a climate's averages: the same swing of rain for every place and run."""
    wet = np.exp(rng.normal(0, SPREAD, 12) - SPREAD**2 / 2)
    return {v: np.broadcast_to(a * (wet if v == "pr" else 1), (runs, *a.shape[-2:])) for v, a in climate.items()}


def _kept(age: int, every: int) -> bool:
    return (age - every) % 100 == 0


def _exposure(peat, depths, *, monthly=False, bound_peat=True):
    """Annual litter path and full exposure, pooled or by month. Keep the annual mineral threshold."""
    on = peat >= BOG_M
    floor = np.maximum(peat, LITTER_M)
    water = depths.mean(-1)
    mineral = (water > floor).mean(0)
    dry = depths > floor[..., None]
    if monthly:
        exposed = np.where(on[..., None], dry.mean(0), mineral[..., None])
    else:
        exposed = np.where(on, dry.mean((0, -1)), mineral)
    if bound_peat:
        water = np.where(on, np.minimum(depths, floor[..., None]).mean(-1), water)
    return water, exposed


def creep_rate(slope_deg, fines, lat):
    """Lateral bog expansion rate, m a year (Juselius-Rajamaki et al. 2023, table 3)."""
    a, b_s, b_f, b_l = CREEP
    return np.exp(a + b_s * np.asarray(slope_deg, float) + b_f * np.asarray(fines, float) + b_l * np.asarray(lat, float)) / 100.0


def _hill_k(p: Places, side_k, clogs: float | np.ndarray, clayey, age: int, clog_ratio: float = 0.0) -> np.ndarray:
    """Sideways conductivity (m a day) of mineral soil over a floor at `age` years before 1950."""
    k = np.broadcast_to(np.asarray(side_k, float), p.area.shape)
    clog = np.asarray(clogs, float)
    if clog.ndim == 1:
        clog = clog[:, None]
    if np.any(clog > 0):
        safe = np.where(clog > 0, clog, np.inf)
        if clog_ratio:
            elapsed = max(START - max(age, 0), 0.0)
            mult = (1.0 + (clog_ratio - 1.0) * np.exp(-elapsed / safe)) / (1.0 + (clog_ratio - 1.0) * np.exp(-START / safe))
        else:
            mult = np.exp(max(age, 0) / safe)
        k = np.where(clog > 0, k * mult, k)
    if clayey is not None:
        clay = np.asarray(clayey, bool)
        clay = clay[:, None] if clay.ndim == 1 else clay
        k = np.where(clay, _look(p.texture, (2,))[..., 0] / 1000 * CORE_SCALE, k)
    return k


def _wet_progress(depths, eligible, factor):
    """Relative distance covered per year, separately for each run and square."""
    years, runs, _ = depths.shape
    wet = depths.reshape(years, runs, *eligible.shape) <= LITTER_M
    count = eligible.sum(-1)
    share = (wet & eligible).sum((0, 3)) / (years * np.maximum(count, 1))
    return np.where(count, factor ** (2 * share - 1), 1.0)


def bogs(p: Places, climate, runs: int = 1, every: int = EVERY, years: int = YEARS, seed: int = 0, drowned: bool = True, roots: bool = True, wastes: bool = False, washes: float = 0.0, given: float = 0.0, by_plant: bool = False, bound_peat: bool = False, closes: float = 0.0, warmest: float = np.inf, side_k: float | np.ndarray | None = None, clogs: float | np.ndarray = 0.0, clayey: np.ndarray | None = None, *, monthly_rot: bool = False, clog_ratio: float = 0.0, raw_k: float = 0.0, spread_parts: int = 0, spread_rate: np.ndarray | None = None, spread_step: np.ndarray | None = None, spread_on: np.ndarray | None = None, spread_once: bool = False, spread_timed: bool = False, spread_wet: float = 1.0, spread_retreat: float = 0.0, spread_retreat_monthly: bool = False, start_band: float = 0.0, **engine):
    """Peat, m, on open ground at each hundred years from START to today, (times, runs, places), and the water lost, mm. `climate(age)` gives the
    averages of a time by name, (places, 12) or (runs, places, 12). `p` has one habitat. `given`: peat, m, on all of it at START.
    `washes`: solid peat that leaves with the water, t/km2 a year; WASHED under whole vegetation. `by_plant`: litter of moss and of other plants, each rotting by its own warmth (PLANTS).
    `monthly_rot`: pair each month below the floor with its own warmth for old peat, independently of the litter path.
    bound_peat: count a month below the bog floor as full exposure, limiting the litter path to the column.
    `closes`: m of peat over which what a tight layer in hill soil lets down (`perch_leak`) falls evenly to nothing, and rises again if the peat goes; 0 leaves it as it is up to BOG_M, where a bog's own floor takes over.
    `warmest`: degC; while the mean of the warmest month is over it no peat is added, and what is there rots on (BLANKET_WARMEST for blanket bog).
    `side_k`: m a day, today's sideways conductivity of mineral soil over a tight or perched floor (HILL_K for old hillside soil); None uses the texture's own.
    `clogs`: years in which young mineral soil's sideways conductivity falls toward `side_k` (CLOG_YR for pure exponential, or CLOG_ASYMP_YR with `clog_ratio=CLOG_RATIO` for asymptotic relaxation); scalar or per-place array where 0 keeps `side_k` fixed through time without falling back to `CORE_SCALE` times texture conductivity, while `clayey` keeps `CORE_SCALE` times texture conductivity.
    `clog_ratio`: ratio of fresh to mature conductivity for asymptotic clogging (`1 + (clog_ratio - 1) * exp(-t / clogs)`, scaled to 1 at today); 0 uses pure exponential `exp(age / clogs)`.
    `raw_k`: initial litter rot a year while `peat < BOG_M` (raw mineral soil before bog moss establishes); 0 uses LITTER_K throughout.
    `start_band`: below warmest, ramp fresh input on ground below BOG_M and front speed
    from zero to full over this many degrees C. Zero keeps the sharp cutoff.
    `spread_parts`: when > 1, places are grouped in contiguous blocks of `spread_parts` terrain parts (slowest-draining first); an established bog in part k-1 creeps laterally into part k at `spread_rate` (m/yr) over distance `spread_step` (m) while rain exceeds evaporation, warmest month <= `warmest`, and `spread_on` holds.
    With spread_wet above one, the remaining route is that many times longer
    on dry ground and shorter by the same factor on wet ground. Interpolate
    on a log scale by the share of eligible part-years with mean water depth
    at most LITTER_M. Count progress in units of the original route.
    With positive spread_retreat, each wet year advances the front and each
    dry year in the receiving part costs that fraction of a wet year's travel.
    Dry means the annual mean water table lies deeper than LITTER_M, or with
    `spread_retreat_monthly` the fraction of months deeper than LITTER_M.
    Use the net rate over active time, with no debt or reversal after arrival.
    Distance persists through pauses. On arrival the receiving part gets at least BOG_M
    of peat in each active interval. With `spread_once`, only the first crossing
    supplies peat, even if the receiver already has bog. Later losses stand. A newly crossed part only passes the time remaining in the interval to the next front. This adds peat, not a transfer of water.
    With spread_timed, a local rise through BOG_M also leaves only the fraction
    after crossing, assuming linear net accumulation within the interval.
    As before, a local source must still have bog at the end of the interval."""
    if closes and (p.perch is None or p.perch_leak is None):
        raise ValueError("`closes` needs a tight layer: `perch` and `perch_leak`")
    clog_arr = np.asarray(clogs, float)
    if clog_arr.shape not in ((), (len(p.names),), p.area.shape):
        raise ValueError("`clogs` must be a scalar or match places")
    has_clogs = bool(np.any(clog_arr > 0))
    if not np.all(np.isfinite(clog_arr)) or np.any(clog_arr < 0) or (has_clogs and side_k is None):
        raise ValueError("`clogs` must be 0 or more, and needs `side_k`")
    if not np.isfinite(clog_ratio) or (clog_ratio and (clog_ratio <= 1 or not has_clogs)):
        raise ValueError("`clog_ratio` must be 0 or over 1, and needs `clogs`")
    if not np.isfinite(raw_k) or raw_k < 0:
        raise ValueError("`raw_k` must be 0 or more")
    if raw_k and by_plant:
        raise ValueError("`raw_k` cannot be combined with `by_plant`")
    if side_k is not None and not np.all(np.asarray(side_k, float) > 0):
        raise ValueError("`side_k` must be over 0")
    if not np.isfinite(start_band) or start_band < 0 or (start_band and not np.isfinite(warmest)):
        raise ValueError("start_band needs a finite nonnegative width and a finite warmest limit when enabled")
    if not np.isfinite(spread_retreat) or spread_retreat < 0 or (spread_retreat and not spread_once):
        raise ValueError("spread_retreat must be finite, nonnegative and needs spread_once when enabled")
    if spread_retreat_monthly and not spread_retreat:
        raise ValueError("spread_retreat_monthly needs positive spread_retreat")
    if not np.isfinite(spread_wet) or spread_wet < 1 or (spread_wet != 1 and not spread_parts):
        raise ValueError("spread_wet needs a finite factor of at least one and spread_parts when enabled")
    if spread_parts:
        if not isinstance(spread_parts, (int, np.integer)) or spread_parts < 2 or len(p.names) % spread_parts != 0:
            raise ValueError("`spread_parts` must be 2 or more and divide the number of places")
        if spread_rate is None or spread_step is None:
            raise ValueError("`spread_parts` needs `spread_rate` and `spread_step`")
        s_rate = np.broadcast_to(np.asarray(spread_rate, float), (len(p.names),))
        s_step = np.broadcast_to(np.asarray(spread_step, float), (len(p.names),))
        if not (np.all(np.isfinite(s_rate)) and np.all(s_rate >= 0) and np.all(np.isfinite(s_step)) and np.all(s_step > 0)):
            raise ValueError("`spread_rate` must be >= 0 and `spread_step` > 0")
        s_on = np.ones(len(p.names), bool) if spread_on is None else np.broadcast_to(np.asarray(spread_on, bool), (len(p.names),))
        s_rate = s_rate.reshape(-1, spread_parts)
        s_step = s_step.reshape(-1, spread_parts)
        s_on = s_on.reshape(-1, spread_parts)
        crept = np.zeros((runs, len(p.names) // spread_parts, spread_parts))
    elif spread_timed:
        raise ValueError("`spread_timed` needs `spread_parts`")
    elif spread_once:
        raise ValueError("`spread_once` needs `spread_parts`")
    elif spread_rate is not None or spread_step is not None or spread_on is not None:
        raise ValueError("`spread_rate`, `spread_step`, and `spread_on` need `spread_parts`")
    start_p = replace(p, slab_k=_hill_k(p, side_k, clogs, clayey, START, clog_ratio)) if side_k is not None else p
    e = Engine(start_p, ["detailed"] * runs, ["simple"] * runs, ["off"] * runs, cover="grass", **engine)
    e._open = np.full_like(e._open, CANOPY["grass"][1])  # grass where no crowns stand
    peat, rng, out = np.full((runs, len(p.names)), float(given)), np.random.default_rng(seed), []
    if given:
        if closes:
            e.places = replace(e.places, perch_leak=np.maximum(p.perch_leak * (1 - peat[..., None] / closes), SHUT))
        e.reshape(bog=(peat >= BOG_M)[..., None], **ground(peat, SOIL_M, p.texture))
    for age in range(START, 0, -every):
        k = climate(age)
        levels = (e.year(weather(k, runs, rng))["water_depth"][:, :, 0] for _ in range(years))
        if monthly_rot or bound_peat or spread_retreat_monthly:
            depths = np.stack(list(levels))
            if monthly_rot or bound_peat:
                water, exposed = _exposure(peat, depths, monthly=monthly_rot, bound_peat=bound_peat)
            else:
                water, exposed = depths.mean(-1), None
            if spread_wet != 1 or (spread_retreat and not spread_retreat_monthly):
                # A cap on the litter path must not make dry terrain count as wet.
                annual = depths.mean(-1) if bound_peat else water
            if spread_retreat_monthly:
                dry_monthly = (depths > LITTER_M).mean((0, -1))
            del depths
        else:
            annual = water = np.stack([d.mean(-1) for d in levels])
            exposed = None
        previous = peat
        summer = k["tas"].max(-1)
        gathers = summer <= warmest
        if start_band:
            fraction = np.broadcast_to(np.clip((warmest - summer) / start_band, 0, 1), peat.shape)
            gathers = np.where(peat < BOG_M, fraction, gathers)
        peat = np.maximum(thicken(peat, water, k["tas"].mean(-1), every, drowned=drowned, roots=roots, wastes=wastes, months=k["tas"] if by_plant else None, exposed=exposed, rot_months=k["tas"] if monthly_rot else None, gathers=gathers, raw_k=raw_k) - washes / 1000 / DENSITY * every, 0)
        if spread_parts:
            pd = peat.reshape(runs, -1, spread_parts)
            wet_ok = np.broadcast_to(k["pr"].sum(-1) > k["pet"].sum(-1), peat.shape).reshape(pd.shape)
            cool_ok = np.broadcast_to(summer <= warmest, peat.shape).reshape(pd.shape)
            clim_ok = wet_ok & cool_ok & s_on[None]
            local_time = np.where(pd >= BOG_M, float(every), 0.0)
            if spread_timed:
                before = previous.reshape(pd.shape)
                rising = (before < BOG_M) & (pd >= BOG_M)
                local_time[rising] *= (pd[rising] - BOG_M) / (pd[rising] - before[rising])
            if spread_wet != 1:
                progress = _wet_progress(annual, s_on, spread_wet)
            if spread_retreat:
                dry = dry_monthly.reshape(pd.shape) if spread_retreat_monthly else (annual > LITTER_M).mean(0).reshape(pd.shape)
                net = 1 - (1 + spread_retreat) * dry
            carry = np.zeros(pd.shape[:-1])
            for part_i in range(1, spread_parts):
                dt = np.maximum(local_time[:, :, part_i - 1], carry)
                active = (dt > 0) & clim_ok[:, :, part_i]
                was_below = crept[:, :, part_i] < s_step[None, :, part_i]
                if spread_once:
                    active &= was_below
                rate_i = s_rate[None, :, part_i]
                if spread_wet != 1:
                    rate_i = rate_i * progress
                if start_band:
                    rate_i = rate_i * fraction.reshape(pd.shape)[:, :, part_i]
                if spread_retreat:
                    rate_i = rate_i * net[:, :, part_i]
                step_i = s_step[None, :, part_i]
                crept[:, :, part_i] = np.where(active, crept[:, :, part_i] + rate_i * dt, crept[:, :, part_i])
                if spread_retreat:
                    np.maximum(crept[:, :, part_i], 0, out=crept[:, :, part_i])
                crossed = active & was_below & (crept[:, :, part_i] >= step_i)
                arrived = active & (crept[:, :, part_i] >= step_i) & (pd[:, :, part_i] < BOG_M)
                pd[:, :, part_i] = np.where(arrived, BOG_M, pd[:, :, part_i])
                leftover = np.minimum((crept[:, :, part_i] - step_i) / np.where(rate_i > 0, rate_i, 1.0), dt)
                # A front may beat local growth to the threshold. Use the earlier
                # crossing downstream even if the final depth needs no top-up.
                carry = np.where(arrived | (spread_timed & crossed), np.where(crossed, leftover, dt), 0.0)
            peat = pd.reshape(runs, -1)
        updates = {}
        if closes:
            updates["perch_leak"] = np.maximum(p.perch_leak * (1 - peat[..., None] / closes), SHUT)
        if side_k is not None and has_clogs:
            updates["slab_k"] = _hill_k(p, side_k, clogs, clayey, age - every, clog_ratio)
        if updates:
            e.places = replace(e.places, **updates)
        e.reshape(bog=(peat >= BOG_M)[..., None], **ground(peat, SOIL_M, p.texture))
        if _kept(age, every):
            out.append(peat)
    return np.stack(out), float(np.abs(e.residual()).max())


def fens(p: Places, climate, runs: int = 1, every: int = EVERY, years: int = YEARS, seed: int = 0, drowned: bool = True, roots: bool = True, wastes: bool = False, washes: float = 0.0, told: bool = False, river=None, height=0.0, silt=0.0, silted: bool = False, **engine):
    """As `bogs`, on floodplain that is fen from the start: sedge litter, and the engine's fen rule for its floor and its feed. Peat over REACH_M goes
    on as a bog, and sheds water down the slope of its own dome. Where fens lie is the caller's to say, or with `told`
    false the water's: the ground starts as any floodplain, `plain_m` wide, that drains to its river and is given nothing.
    `river(age)`: how far (m) the sea holds each river up. The floodplain, `height` m over the river's own level at the start, then trades water with it both
    ways; peat grows under up to DEEP_M of water; it is a bog while its top stands REACH_M over the river, and a fen again when the river has caught it up. `silt`: m a year that fills
    ground under the river towards its level; where that keeps up it is marsh, and lays no peat.
    `silted`: the silt laid so far comes too, m, as (peat, silt)."""
    shape = (len(p.names), 1)
    q = Places(p.names, ["floodplain"], np.ones(shape), np.full(shape, SOIL_M), np.full(shape, 0.5), np.zeros(shape), np.full(shape, "silt_loam"),
               to_channel=p.to_channel, fen=np.full(shape[0], told), plain_m=p.plain_m, both_ways=None if river is None else np.ones(shape[0], bool), bog=np.zeros(shape, bool), slope=np.zeros(shape))
    e = Engine(q, ["detailed"] * runs, ["simple"] * runs, ["off"] * runs, cover="grass", sea_floor=False, **engine)
    e._open = np.full_like(e._open, CANOPY["grass"][1])
    peat, bog, rng, out = np.zeros((runs, shape[0])), np.zeros((runs, shape[0]), bool), np.random.default_rng(seed), []
    laid = np.zeros(peat.shape)
    for age in range(START, 0, -every):
        k = climate(age)
        over = peat if river is None else peat + laid + height - river(age)  # the ground over the river's level, m
        fills = np.clip(-over, 0, silt * every) if river is not None else 0.0
        laid, marsh, over = laid + fills, (fills > 0) & (fills >= -over), over + fills
        extra = {} if river is None else {"head": np.broadcast_to(np.maximum(over, 0)[..., None], (*peat.shape, 12))}
        water = np.stack([e.year(weather(k, runs, rng) | extra)["water_depth"][:, :, 0].mean(-1) for _ in range(years)])
        if river is not None:
            water = np.where(over < 0, 0.0, water)  # the river stands over the ground
        new = thicken(peat, water, k["tas"].mean(-1), every, sedge=~bog, drowned=drowned, roots=roots, wastes=wastes)
        new = np.where(bog, np.maximum(new - washes / 1000 / DENSITY * every, 0), new)  # a fen's plain takes in as much as it gives
        if river is not None:
            new = np.where(marsh | (over < -DEEP_M), peat, new)
            over = new + laid + height - river(age)
        peat = new
        bog = (peat >= REACH_M) & ((over >= REACH_M) if river is not None else True)
        e.places = replace(e.places, slope=(np.maximum(peat - REACH_M, 0) / (2 * p.to_channel))[..., None])
        e.reshape(bog=bog[..., None], **ground(peat, SOIL_M, "silt_loam"))
        if _kept(age, every):
            out.append((peat, laid))
    out = np.stack(out, 1)
    return out if silted else out[0]
