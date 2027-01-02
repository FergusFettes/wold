"""Water equations for one habitat, one step, as scalars. Depths are mm over the habitat, dt is in months.

A soil step takes the month's rain, potential evaporation, the share that falls as snow and the snow it can melt and returns the new stores,
and what was intercepted, drawn by plants, wanted by plants, risen from the water table and drained. The
two-layer store also returns what passed from the top layer to the one below, and what was drawn from the top.
"""

import math
from typing import NamedTuple

import numba as nb
import numpy as np

from .days import all_shares, shares, wet_level, wetness
from .params import DAYS, VALUE

_COMPILED_WITH = "35d18e6e406c"  # scripts/compiled_with.py

CW, T_SNOW, T_RAIN, DAY_SPREAD = (VALUE[k] for k in ("supply_max_mm", "snow_t", "rain_t", "day_spread"))
EASY = VALUE["easy_share"]


@nb.njit(cache=True)
def rise_max(depth, ks, bubbling, lam):
    """Fastest steady rise (mm a day) from a water table `depth` m below the roots into dry soil, for
    K = Ks / (1 + (h / hb)^n), n = 2 + 3 lam: the solution of Gardner 1958, at most Ks."""
    if depth <= 0:
        return math.inf
    n = 2 + 3 * lam
    a = math.pi / n
    return min(ks, ks * (a / math.sin(a) * bubbling / depth) ** n)


@nb.njit(cache=True)
def climb(below, soil_m, ks, bubbling, lam, beta, low_roots, d, top, low, days):
    """Water from a table `below` m down that roots drink in `days`, mm, when only the roots it reaches may drink it. Water can climb to any depth z at `rise_max` of the height,
    and the roots under z take of it at most what they lack: their share of what is asked, `d`, less their part of what the soil gave, `top` and `low` mm from its two layers.
    Of all z the plant has the best. Roots thin out as beta^(100 z) down to the soil's foot, `soil_m`; `low_roots` is the share of the lower layer. A table at the surface leaves no root short."""
    foot = beta ** (100 * soil_m)

    def lack(z):
        s = (beta ** (100 * z) - foot) / (1 - foot)
        gave = low * s / low_roots if s <= low_roots and low_roots > 0 else low + top * (s - low_roots) / (1 - low_roots)
        return max(s * d - gave, 0.0)

    if below <= 0:
        return lack(0.0)
    near, far = 0.0, soil_m  # as z goes down more arrives, and fewer roots want it: they meet once
    if rise_max(below, ks, bubbling, lam) * days >= lack(0.0):
        return lack(0.0)
    for _ in range(24):
        z = (near + far) / 2
        if rise_max(below - z, ks, bubbling, lam) * days < lack(z):
            near = z
        else:
            far = z
    return lack(far)


MELT_RULES = ("degree_days", "forclim")


def thaw(t, canopy, rule: str = "degree_days"):
    """Snow that a month at mean temperature `t` can melt under this canopy cover, mm.

    degree_days: a measured rate over 0 degC, on days spread normally round the month's mean, so that cold months thaw a little.
    forclim: 0.5 mm a degree-day over -1 degC on the month's mean, and everything from 5.5 degC. The default before 2026-12-23."""
    if rule == "forclim":
        return np.where(t < VALUE["grow_t"], np.maximum(VALUE["melt_mm_dd"] * (t - T_SNOW) * DAYS, 0.0), np.inf) + 0.0 * canopy
    if rule != "degree_days":
        raise ValueError(f"unknown melt rule {rule!r}; choose from {MELT_RULES}")
    s = VALUE["day_spread"]
    z = np.asarray(t, float) / s
    warm = s * np.exp(-(z**2) / 2) / math.sqrt(2 * math.pi) + s * z * _below(z)
    return (VALUE["melt_open"] - VALUE["melt_shade"] * canopy) * np.maximum(warm, 0.0) * DAYS


SNOW_RULES = ("drawn_days", "month_mean")
DAILY_SNOW_RULES = ("drifts", "drifts_wet", "drifts_bursts", "drifts_spells", "drifts_joined", "drifts_drawn")

# Measured winter daily rain/warmth and persistence at MIDAS build stations (experiments/day_spread.py, experiments/day_rain.py).
SNOW_OFF = np.array([-5.5, -3.75, -2.25, -0.75, 0.75, 2.25, 3.75, 5.5])
SNOW_SHARE = np.array([0.35, 0.48, 0.70, 0.88, 1.11, 1.32, 1.49, 1.63])
SNOW_WET_CHANCE = np.array([0.36, 0.78])
SNOW_PERSIST = 0.77
# Priors for daily cover, wind-blown drifts and wet spells (experiments/snow_days.yaml, experiments/snow_drifts.yaml).
SNOW_WET_PERSIST = 0.5
BURST_PERSIST = 0.25
BURST_SHAPE = 0.5
SPELL_SHAPE = 1.0  # exponential wet-day amounts, selected on MIDAS build months
SNOW_LEAST_MM = 1.0
SNOW_SHELTER = 0.25
SNOW_TRANSFER = 0.6
SNOW_RELIEF_MM = 240.0
SNOW_EXPOSURE_M = (200.0, 400.0)
_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def snow_exposure(elevation, hill_lift=None, *, excess_wind=False) -> np.ndarray:
    """Wind exposure for snow drifting, 0 to 1, from height over sea level (m) and topographic `hill_lift`.

    Combines the UK wind altitude factor (`gust_height`) with Taylor and Lee 1984 linear terrain speed-up and
    valley shelter (`hill_shear`), scaled between flat-ground `SNOW_EXPOSURE_M` bounds so flat terrain
    (`hill_lift=0` or `None`) reduces to the linear elevation ramp. With excess_wind, terrain scales only
    the wind above the onset of drifting, leaving the lower height threshold fixed."""
    z = np.maximum(np.asarray(elevation, float), 0.0)
    lo, hi = SNOW_EXPOSURE_M
    gh = VALUE["gust_height"]
    u = 1.0 + gh * z
    if hill_lift is not None:
        lift = np.asarray(hill_lift, float)
        if lift.ndim == 2 and u.ndim == 1:
            u = u[:, None]
        factor = np.maximum(1.0 + VALUE["hill_shear"] * lift, 0.0)
        if excess_wind:
            # (u - u_lo) / (u_hi - u_lo), cancelling the common altitude coefficient.
            return np.clip((z.reshape(u.shape) - lo) * factor / (hi - lo), 0.0, 1.0)
        u = u * factor
    u_lo, u_hi = 1.0 + gh * lo, 1.0 + gh * hi
    return np.clip((u - u_lo) / (u_hi - u_lo), 0.0, 1.0)


def snow_share(t, rule: str = "drawn_days"):
    """Share of the rain of a month at mean temperature `t` that falls as snow: all of a day's at -1 degC and none at 3.

    drawn_days: days lie normally round the month's mean, and a day's rain grows in step with its warmth, so that a mild month has
    some snow and a cold one some rain.
    month_mean: the same limits on the month's mean, as in ForClim. The default before 2026-12-24."""
    t = np.asarray(t, float)
    if rule == "month_mean":
        return np.clip((T_RAIN - t) / (T_RAIN - T_SNOW), 0.0, 1.0)
    if rule != "drawn_days":
        raise ValueError(f"unknown snow rule {rule!r}; choose from {SNOW_RULES}")
    s = VALUE["day_spread"]
    warm, cold = (T_RAIN - t) / s, (T_SNOW - t) / s
    under = lambda z: s * (z * _below(z) + np.exp(-(z**2) / 2) / math.sqrt(2 * math.pi))  # noqa: E731
    even = under(warm) - under(cold)
    fewer = VALUE["rain_warmth"] * s**2 * (_below(warm) - _below(cold))
    return np.clip((even - fewer) / (T_RAIN - T_SNOW), 0.0, 1.0)


@nb.vectorize(["f8(f8)"], cache=True)
def _below(z):
    """Share of a normal distribution under z."""
    return math.erfc(-z / math.sqrt(2)) / 2


@nb.njit(cache=True)
def _snow(snow, p, white, dt, thaw):
    fall = p * white
    melt = min(thaw * dt, snow)
    return snow + fall - melt, p - fall + melt


@nb.njit(cache=True)
def _through(w, cap, dry, wet, d):
    """The store, what is drawn and what drains, over a step in which `wet` mm come and `d` mm are asked, both evenly: dw/dt = wet - d while over `dry` mm are left,
    wet - d w / dry below that, and what will not fit drains. Exact, so a step may be a month."""
    drawn, drain, left = 0.0, max(w - cap, 0.0), 1.0
    w -= drain
    if d <= 0:
        over = max(w + wet - cap, 0.0)
        return w + wet - over, 0.0, drain + over
    for _ in range(3):  # it crosses `dry` once at most
        if w > dry or (w == dry and wet >= d):
            net = wet - d
            if net >= 0:
                over = max(w + net * left - cap, 0.0)
                return w + net * left - over, drawn + d * left, drain + over
            t = min(left, (dry - w) / net)
            w1 = w + net * t if t == left else dry
        else:
            ends = wet * dry / d  # where rain and roots balance
            t = min(left, dry / d * math.log((ends - w) / (ends - dry))) if ends > dry else left
            w1 = ends + (w - ends) * math.exp(-d * t / dry) if t == left else dry
        drawn += w + wet * t - w1
        w = w1
        left -= t
        if left <= 0:
            break
    return w, drawn, drain


@nb.njit(cache=True)
def _layer(w, dry, d):
    """What is left after drawing d, or less once the layer holds under `dry` mm. Implicit,
    so any step is stable."""
    return w - d if w - d >= dry else w * dry / (dry + d)


@nb.njit(cache=True)
def _two(w, sub, dry, dry_sub, d, top_roots, limit):
    """What is left in two layers of which `d` is asked. `limit` 0: the top is asked for its share of roots, and the layer below for all that is still wanting, however few roots
    it has. Over 0: each is asked for its own share, and while the share of roots with water is under 1 each is asked for more, by at most 1 / `limit`. At 1 neither makes up for the other."""
    if limit <= 0:
        w1 = _layer(w, dry, d * top_roots)
        return w1, _layer(sub, dry_sub, d - (w - w1))
    a = min(w / dry, 1.0) if dry > 0 else 0.0
    b = min(sub / dry_sub, 1.0) if dry_sub > 0 else 0.0
    d /= max(top_roots * a + (1 - top_roots) * b, limit)
    return _layer(w, dry, d * top_roots), _layer(sub, dry_sub, d * (1 - top_roots))


@nb.njit(cache=True)
def _roots_first(w, sub, cap_top, cap_sub, d, top_roots, limit, joined):
    """Two layers that already hold the step's rain, even over full: roots draw on the top, what it cannot hold goes on, and they draw on the layer below before that drains. So a full
    soil drains its rain less the same step's evaporation, however long the step. `joined`: the top's spill goes to the layer below; if not, it is what drains.
    Returns what is left in each, the spill, what drains and what the top gave. `limit` as in `_two`."""
    dry, dry_sub = (1 - EASY) * cap_top, (1 - EASY) * cap_sub
    each = d
    if limit > 0:
        a = min(w / dry, 1.0) if dry > 0 else 0.0
        b = min(sub / dry_sub, 1.0) if dry_sub > 0 else 0.0
        each = d / max(top_roots * a + (1 - top_roots) * b, limit)
    left = _layer(w, dry, each * top_roots)
    top = w - left
    spill = max(left - cap_top, 0.0)
    left -= spill
    if joined:
        sub += spill
    s1 = _layer(sub, dry_sub, min(each * (1 - top_roots), d - top) if limit > 0 else d - top)
    low = sub - s1
    drain = max(s1 - cap_sub, 0.0) if joined else spill
    if joined:
        s1 -= drain
    return left, s1, spill, drain, top, low


@nb.njit(cache=True)
def _past(over, w, cap, power):
    """Of the rain `over` what evaporation asks, the mm that pass a store holding `w` of `cap`: ground is uneven, and parts of it are full before the whole is."""
    return over * min(max(w / cap, 0.0), 1.0) ** power if power > 0 and cap > 0 and over > 0 else 0.0


@nb.njit(cache=True)
def simple(w, snow, p, pet, white, thaw, catch, demand, cap, reach, dt, free=0.0, power=0.0):
    """ForClim's monthly store, the same equations as weald's. Water that rises from the table meets
    demand the store does not. With `power` a share of the rain that evaporation leaves, fullness to that power, passes a store that is not full. With `free` the store gives all that is asked until so many mm are gone, and then in proportion to what is left."""
    pi = catch * p
    d = demand * max(pet - pi, 0.0)
    snow, wet = _snow(snow, p - pi, white, dt, thaw)
    past = _past(wet - d, w, cap, power)
    wet -= past
    if free > 0:
        w1, e, drain = _through(w, cap, cap - free, wet, d)
    else:
        e = min(CW * dt * w / max(cap, 1e-9), d)
        w1 = w + wet - e
        drain = max(w1 - cap, 0.0)
        w1 = min(w1, cap)
        if w1 < 0:
            e, w1 = e + w1, 0.0
    rise = min(reach, d - e)
    return w1, 0.0, snow, pi, e + rise, d, rise, drain + past


@nb.njit(cache=True)
def detailed(w, sub, snow, p, pet, white, thaw, catch, demand, cap, cap_top, top_roots, reach, dt, power=0.0, limit=0.0, first=False):
    """Two layers. Roots draw first on the top one by their share there, then on the one below; or as `limit` says (`_two`). With `first`, before the soil spills (`_roots_first`)."""
    pi = catch * p
    d = demand * max(pet - pi, 0.0)
    cap_sub = cap - cap_top
    snow, wet = _snow(snow, p - pi, white, dt, thaw)
    past = _past(wet - d, w + sub, cap, power)
    wet -= past
    w = w + wet
    if first:
        w1, s1, spill, drain, top, low = _roots_first(w, sub, cap_top, cap_sub, d, top_roots, limit, True)
        rise = min(reach, max(d - top - low, 0.0))
        return w1, s1, snow, pi, top + low + rise, d, rise, drain + past, spill, top
    spill = max(w - cap_top, 0.0)
    w -= spill
    sub += spill
    drain = max(sub - cap_sub, 0.0)
    sub -= drain
    w1, s1 = _two(w, sub, (1 - EASY) * cap_top, (1 - EASY) * cap_sub, d, top_roots, limit)
    e = w - w1
    e += sub - s1
    rise = min(reach, max(d - e, 0.0))
    return w1, s1, snow, pi, e + rise, d, rise, drain + past, spill, w - w1


@nb.njit(cache=True)
def over_layer(w, sub, snow, p, pet, white, thaw, catch, demand, cap, cap_top, top_roots, reach, dt, layered, power=0.0, limit=0.0, first=False):
    """`simple`, or `detailed` where `layered`, for soil parted by a layer: `w` lies over it, under `cap_top`, and what will not fit drains onto the layer. `sub` lies below and gets no rain.
    Each part gives as the one store does, by its own fullness and its share of the roots, `top_roots` over the layer: parts as full as each other give what one store would."""
    pi = catch * p
    d = demand * max(pet - pi, 0.0)
    snow, wet = _snow(snow, p - pi, white, dt, thaw)
    past = _past(wet - d, w, cap_top, power)
    wet -= past
    if layered and first:
        w1, s1, _s, drain, top, _l = _roots_first(w + wet, sub, cap_top, cap - cap_top, d, top_roots, limit, False)
    elif layered:
        w += wet
        drain = max(w - cap_top, 0.0)
        w -= drain
        w1, s1 = _two(w, sub, (1 - EASY) * cap_top, (1 - EASY) * (cap - cap_top), d, top_roots, limit)
        top = w - w1
    else:
        top = CW * dt * top_roots * w / max(cap_top, 1e-9)
        low = CW * dt * (1 - top_roots) * sub / max(cap - cap_top, 1e-9)
        less = min(d / max(top + low, 1e-9), 1.0)
        top, s1 = min(less * top, w + wet), max(sub - less * low, 0.0)
        w1 = w + wet - top
        drain = max(w1 - cap_top, 0.0)
        w1 -= drain
    e = top + sub - s1
    rise = min(reach, max(d - e, 0.0))
    return w1, s1, snow, pi, e + rise, d, rise, drain + past, top


@nb.njit(cache=True)
def table(store, gain, top, days, recession):
    """The store above stream level (mm over the cell; below zero the stream feeds the ground), drained
    in proportion to itself, exactly for a steady gain. Returns it and what reached the stream."""
    k = math.exp(-days / recession)
    s = store * k + gain * recession / days * (1 - k)
    s = min(s, top)
    return s, store + gain - s


class SnowDays(NamedTuple):
    days: np.ndarray
    noise: np.ndarray
    rain: np.ndarray


class PatchRule(NamedTuple):
    melt: float
    relief: float
    extra_thaw: float
    spread: float
    least: float


@nb.njit(inline="always")
def _rain_melt(rain, temp):
    """Water equivalent melted as liquid rain cools to freezing (kJ/kg)."""
    return rain * max(temp, 0.0) * (4.18 / 334.0)


@nb.njit(inline="always")
def _spare_thaw(thaw, used, shelter):
    """Unused open-ground melt in hollow mm, capped at one extra thaw."""
    return min(thaw, max(0.0, thaw - used) * (1.0 - shelter) / shelter)


@nb.njit(parallel=True, cache=True)
def snow_patches(t, p, transfer, exposure, weather: SnowDays, rule: PatchRule, taper=False, drift_melt=1.0, spare_thaw=False, thaw_scale=None, rain_heat=False):
    """Time by cell. Only the larger patch can give more than half cover.

    Depths on each patch are local mm of water. Only spare_thaw lets bare ground
    supply unused melt to a drift. Open melt uses ordinary thaw first.
    Rain heat is local and any unused rain heat stays on its own patch.
    Return covered days, liquid input and area mean store.
    Inputs are monthly degrees C and mm, daily standardised temperature
    deviations and rain fractions shared by cells. Exposure and the fraction
    of fresh snow moved are cell vectors. Relief limits deposition in mm
    water equivalent. Extra thaw is fractional at full exposure.
    """
    if thaw_scale is not None and thaw_scale.shape != (t.shape[1], 12):
        raise ValueError("thaw_scale needs 12 months per cell")
    days, noise, rain = weather
    melt, relief, extra_thaw, spread, least = rule
    if (p.shape != t.shape or days.size != len(t) or noise.shape != rain.shape
            or len(noise) != len(t) or transfer.size != t.shape[1] or exposure.size != t.shape[1]):
        raise ValueError("snow needs matching months, days and cells")
    if np.any(days > noise.shape[1]) or np.any(days < 1):
        raise ValueError("missing daily snow weather")
    shelter = SNOW_SHELTER
    cover = np.zeros(t.shape)
    liquid = np.zeros(t.shape)
    store = np.zeros(t.shape)
    for j in nb.prange(t.shape[1]):
        bare = drift = 0.0
        for k in range(len(days)):
            rate = melt if thaw_scale is None else melt * thaw_scale[j, k % 12]
            for d in range(days[k]):
                temp = t[k, j] + spread * noise[k, d]
                wet = p[k, j] * rain[k, d]
                fall = wet * min(1.0, max(0.0, (T_RAIN - temp) / (T_RAIN - T_SNOW)))
                loose = min(1.0, max(0.0, (T_RAIN - temp) / T_RAIN)) if taper else 1.0
                # Moving x mm off the exposed patch increases the gap by x / shelter.
                moved = min(
                    fall * transfer[j] * loose, shelter * max(0.0, relief - (drift - bare))
                )
                bare += fall - moved
                drift += fall + moved * (1 - shelter) / shelter
                thaw = rate * max(temp, 0.0)
                heat = _rain_melt(wet - fall, temp) if rain_heat else 0.0
                a = min(bare, thaw * (1 + extra_thaw * exposure[j]) + heat)
                b = min(drift, thaw + heat)
                bare -= a
                if spare_thaw:
                    b = min(drift, thaw + heat + _spare_thaw(thaw, a, shelter))
                elif drift_melt > 1.0:
                    b = min(drift - bare, drift_melt * thaw + heat)
                drift -= b
                liquid[k, j] += wet - fall + (1 - shelter) * a + shelter * b
                cover[k, j] += bare >= least
            store[k, j] = (1 - shelter) * bare + shelter * drift
    return cover, liquid, store


def _ar_within_sd(n: int, r: float) -> float:
    """Standard deviation of a unit-variance AR(1) series around its n-day sample mean."""
    var_mean = (1.0 / n) * (1.0 + 2.0 * r / (1.0 - r) - 2.0 * r * (1.0 - r**n) / (n * (1.0 - r) ** 2))
    return math.sqrt(max(1.0 - var_mean, 1e-12))


def drift_weather(rule, months, seed, start_month=0, ar_prev=0.0):
    """Use the same daily draws in the engine and build comparisons."""
    if rule == "drifts_drawn":
        raise ValueError("drifts_drawn lays rain on days by each place's own month: use drawn_days or hidden_days")
    if rule not in DAILY_SNOW_RULES:
        raise ValueError(f"expected daily snow rule, got {rule!r}")
    spells = rule in ("drifts_spells", "drifts_joined")
    return snow_days_weather(
        months, seed, start_month, ar_prev,
        persistence=SNOW_WET_PERSIST if spells or rule == "drifts_wet" else None,
        bursts=spells or rule == "drifts_bursts",
        shape=SPELL_SHAPE if spells else BURST_SHAPE,
        joined=rule == "drifts_joined",
    )


def _days_in(idx):
    """Days of a model month. Year 0 is a leap year."""
    m = idx % 12
    return 29 if m == 1 and (idx // 12) % 4 == 0 else _MONTH_DAYS[m]


def _snow_draw(seed, idx):
    """Replayable monthly stream. Temperature innovations come before wetness."""
    n = _days_in(idx)
    rng = np.random.default_rng([seed, idx])
    return rng, rng.normal(size=n)


def _last_rank(seed, idx, persistence):
    """Recover the most recent fresh rank on restart without changing saved state."""
    while True:
        rng, innovations = _snow_draw(seed, idx)
        ranks = rng.random(len(innovations))
        fresh = np.flatnonzero(rng.random(len(innovations)) >= persistence)
        if fresh.size:
            return ranks[fresh[-1]]
        if idx == 0:
            return ranks[0]
        idx -= 1


def snow_days_weather(n_months: int, seed: int = 0, start_month: int = 0, ar_prev: float = 0.0, persistence: float | None = None, *, bursts: bool = False, shape: float = BURST_SHAPE, joined: bool = False) -> tuple[SnowDays, float]:
    """Deterministic daily temperature anomalies and precipitation fractions for `n_months` starting at `start_month`.

    Each month draws from its own stream `[seed, month]` while carrying `ar_prev` from the last day of the prior month,
    so stepping one month at a time matches a multi-month call bit-for-bit. When `persistence` is given, wet days are drawn
    in spells from the measured MIDAS wet-day frequency range while preserving every month's rain total.
    With joined, the first day can repeat the preceding month’s last wetness rank.
    With bursts, multiply wet-day amounts by independent gamma weights of the given shape before normalising.
    Use BURST_PERSIST unless given a repeat probability. Multiply rain by monthly mm
    and add noise times VALUE["day_spread"] to monthly degC, taking only days[k] entries.
    """
    if joined and persistence is None and not bursts:
        raise ValueError("joined wet spells need persistence")
    if bursts and persistence is None:
        persistence = BURST_PERSIST
    previous = None
    days = np.empty(n_months, np.int64)
    noise = np.zeros((n_months, 31), float)
    rain = np.zeros((n_months, 31), float)
    scale_e = math.sqrt(1.0 - SNOW_PERSIST**2)
    s = VALUE["day_spread"]
    ar = float(ar_prev)
    for k in range(n_months):
        idx = start_month + k
        rng, e = _snow_draw(seed, idx)
        n = len(e)
        days[k] = n
        x = np.empty(n, float)
        for d in range(n):
            ar = SNOW_PERSIST * ar + scale_e * e[d]
            x[d] = ar
        z = (x - x.mean()) / _ar_within_sd(n, SNOW_PERSIST)
        w = np.interp(s * z, SNOW_OFF, SNOW_SHARE)
        w /= w.sum()
        if persistence is not None:
            rank = rng.random(n)
            repeat = rng.random(n) < persistence
            if joined and idx > 0 and repeat[0]:
                rank[0] = previous if previous is not None else _last_rank(seed, idx - 1, persistence)
            for d in range(1, n):
                if repeat[d]:
                    rank[d] = rank[d - 1]
            previous = rank[-1]
            chance = np.interp(s * z, SNOW_OFF[[0, -1]], SNOW_WET_CHANCE)
            amt = np.where(rank < chance, w / chance, 0.0)
            if bursts:
                amt *= rng.gamma(shape, size=n)
                if not amt.any():
                    # No wet day drawn. Put the month's rain on the closest miss.
                    amt[np.argmin(rank - chance)] = 1.0
            tot = amt.sum()
            if tot > 0:
                w = amt / tot
        noise[k, :n] = z
        rain[k, :n] = w
    return SnowDays(days, noise, rain), ar


def hidden_days(n_months: int, seed: int = 0, start_month: int = 0, ar_prev: float = 0.0) -> tuple[SnowDays, float]:
    """The same daily warmth as `snow_days_weather`, and in place of `rain` the hidden wetness that every place cuts by its own month's rain (days.py)."""
    weather, ar = snow_days_weather(n_months, seed, start_month, ar_prev)
    hidden = np.zeros_like(weather.rain)
    for k, n in enumerate(weather.days):
        month = start_month + k
        hidden[k, :n] = wetness(seed, month, [_days_in(month - i) for i in (3, 2, 1, 0)], weather.noise[k, :n])
    return weather._replace(rain=hidden), ar


class Days(NamedTuple):
    """Drawn days: how many each month has; the temperature, degC, and rain, mm, of each, (..., months, 31) and nan after a month's last day; and the
    warmth to hand to the next call."""

    days: np.ndarray
    tas: np.ndarray
    pr: np.ndarray
    carry: float


def drawn_days(tas: np.ndarray, pr: np.ndarray, seed: int = 0, start_month: int = 0, carry: float = 0.0) -> Days:
    """Days drawn within known months, from their mean temperature (degC) and rain (mm), both (..., months). Each month keeps both.

    Places share one run of weather, so they are wet on the same days, and on more of them where more falls. Month 0 is January of a leap year. To go on
    from an earlier call give its `carry` and the month it stopped at."""
    tas, pr = np.broadcast_arrays(np.asarray(tas, float), np.asarray(pr, float))
    if not np.isfinite(pr).all() or (pr < 0).any():
        raise ValueError("drawn_days needs rain of nought or more in every month")
    (days, noise, hidden), carry = hidden_days(tas.shape[-1], seed, start_month, carry)
    level = np.ascontiguousarray(wet_level(pr, days)).reshape(-1, len(days))
    rain = all_shares(hidden, level, days).reshape(*pr.shape, hidden.shape[1]) * pr[..., None]
    over = np.arange(hidden.shape[1]) >= days[:, None]
    return Days(days, np.where(over, np.nan, tas[..., None] + DAY_SPREAD * noise), np.where(over, np.nan, rain), carry)


@nb.njit(parallel=True, cache=True)
def snow_step(tas, p_net, melt_rate, transfer, relief, bare, drift, active, weather: SnowDays, taper=False, retention=0.0, held=None, drift_melt=1.0, spare_thaw=False, thaw_scale=None, rain_heat=False, level=None):
    """Stateful habitat-level daily two-patch snow step for the engine.

    `tas` is (runs, places, months); `p_net` is (runs, places, habitats, months); `melt_rate`, `transfer`, `bare`, `drift`
    are (runs, places, habitats); `active` is (runs,) bool. Updates `bare` and `drift` in place and returns monthly
    snow-covered days, liquid input (mm), and mean exposed snow water equivalent on covered days (mm).
    With retention, held stores local liquid mm on open ground and in
    hollows separately. Only melt can fill it. Rain passes straight through.
    Spare thaw counts all open melt against ordinary thaw first and
    never transfers unused rain heat.
    With `level` (runs, places, months), weather.rain is hidden wetness and each place lays its rain on days by it (`hidden_days`, `wet_level`).
    """
    if retention and held is None:
        raise ValueError("snow retention requires liquid stores")
    days, noise, rain = weather
    R, P, H, M = p_net.shape
    if thaw_scale is not None and thaw_scale.shape != (P, 12):
        raise ValueError("thaw_scale needs 12 months per place")
    spread = DAY_SPREAD
    least = SNOW_LEAST_MM
    shelter = SNOW_SHELTER
    cover = np.zeros((R, P, H, M))
    liquid = np.zeros((R, P, H, M))
    bare_depth = np.zeros((R, P, H, M))
    for rp in nb.prange(R * P):
        r = rp // P
        j = rp % P
        share = rain
        if level is not None:
            share = np.zeros_like(rain)
            for m in range(M):
                shares(rain[m], level[r, j, m], days[m], share[m])
        if not active[r]:
            for h in range(H):
                for m in range(M):
                    liquid[r, j, h, m] = p_net[r, j, h, m]
            continue
        for h in range(H):
            b = bare[r, j, h]
            dr = drift[r, j, h]
            mr = melt_rate[r, j, h]
            tr = transfer[r, j, h]
            for m in range(M):
                n = days[m]
                cov = 0.0
                liq = 0.0
                bsum = 0.0
                tm = tas[r, j, m]
                pm = p_net[r, j, h, m]
                rate = mr if thaw_scale is None else mr * thaw_scale[j, m % 12]
                for d in range(n):
                    temp = tm + spread * noise[m, d]
                    wet = pm * share[m, d]
                    fall = wet * min(1.0, max(0.0, (T_RAIN - temp) / (T_RAIN - T_SNOW)))
                    loose = min(1.0, max(0.0, (T_RAIN - temp) / T_RAIN)) if taper else 1.0
                    moved = min(fall * tr * loose, shelter * max(0.0, relief - (dr - b)))
                    b += fall - moved
                    dr += fall + moved * (1.0 - shelter) / shelter
                    th = rate * max(temp, 0.0)
                    heat = _rain_melt(wet - fall, temp) if rain_heat else 0.0
                    a = min(b, th + heat)
                    c = min(dr, th + heat)
                    b -= a
                    # Only the excess can thaw faster. Carry a nonnegative gap across years.
                    if spare_thaw:
                        c = min(dr, th + heat + _spare_thaw(th, a, shelter))
                    elif drift_melt > 1.0:
                        c = min(dr - b, drift_melt * th + heat)
                    dr -= c
                    if held is not None:
                        for patch in range(2):
                            available = held[patch, r, j, h] + (a if patch == 0 else c)
                            keep = min(available, retention * (b if patch == 0 else dr))
                            held[patch, r, j, h] = keep
                            if patch == 0:
                                a = available - keep
                            else:
                                c = available - keep
                    liq += wet - fall + (1.0 - shelter) * a + shelter * c
                    if b >= least:
                        cov += 1.0
                        bsum += b
                cover[r, j, h, m] = cov
                liquid[r, j, h, m] = liq
                bare_depth[r, j, h, m] = bsum / cov if cov > 0.0 else 0.0
            bare[r, j, h] = b
            drift[r, j, h] = dr
    return cover, liquid, bare_depth
