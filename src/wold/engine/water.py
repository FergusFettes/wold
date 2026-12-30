"""Water equations for one habitat, one step, as scalars. Depths are mm over the habitat, dt is in months.

A soil step takes the month's rain, potential evaporation, the share that falls as snow and the snow it can melt and returns the new stores,
and what was intercepted, drawn by plants, wanted by plants, risen from the water table and drained. The
two-layer store also returns what passed from the top layer to the one below, and what was drawn from the top.
"""

import math
from typing import NamedTuple

import numba as nb
import numpy as np

from .params import DAYS, VALUE

_COMPILED_WITH = "0107dd335568"  # scripts/compiled_with.py

CW, T_SNOW, T_RAIN = (VALUE[k] for k in ("supply_max_mm", "snow_t", "rain_t"))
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
def detailed(w, sub, snow, p, pet, white, thaw, catch, demand, cap, cap_top, top_roots, reach, dt, power=0.0):
    """Two layers. Roots draw first on the top one by their share there, then on the one below."""
    pi = catch * p
    d = demand * max(pet - pi, 0.0)
    cap_sub = cap - cap_top
    snow, wet = _snow(snow, p - pi, white, dt, thaw)
    past = _past(wet - d, w + sub, cap, power)
    wet -= past
    w = w + wet
    spill = max(w - cap_top, 0.0)
    w -= spill
    sub += spill
    drain = max(sub - cap_sub, 0.0)
    sub -= drain
    w1 = _layer(w, (1 - EASY) * cap_top, d * top_roots)
    e = w - w1
    s1 = _layer(sub, (1 - EASY) * cap_sub, d - e)
    e += sub - s1
    rise = min(reach, max(d - e, 0.0))
    return w1, s1, snow, pi, e + rise, d, rise, drain + past, spill, w - w1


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


@nb.njit(parallel=True, cache=True)
def snow_patches(t, p, transfer, exposure, weather: SnowDays, rule: PatchRule):
    """Time by cell. Only the larger patch can give more than half cover.

    Depths on each patch are local mm of water. Unused melt on bare ground
    cannot melt a drift. Return covered days, liquid input and area mean store.
    Inputs are monthly degrees C and mm, daily standardised temperature
    deviations and rain fractions shared by cells. Exposure and the fraction
    of fresh snow moved are cell vectors. Relief limits deposition in mm
    water equivalent. Extra thaw is fractional at full exposure.
    """
    days, noise, rain = weather
    melt, relief, extra_thaw, spread, least = rule
    if (p.shape != t.shape or days.size != len(t) or noise.shape != rain.shape
            or len(noise) != len(t) or transfer.size != t.shape[1] or exposure.size != t.shape[1]):
        raise ValueError("snow needs matching months, days and cells")
    if np.any(days > noise.shape[1]) or np.any(days < 1):
        raise ValueError("missing daily snow weather")
    shelter = 0.25
    cover = np.zeros(t.shape)
    liquid = np.zeros(t.shape)
    store = np.zeros(t.shape)
    for j in nb.prange(t.shape[1]):
        bare = drift = 0.0
        for k in range(len(days)):
            for d in range(days[k]):
                temp = t[k, j] + spread * noise[k, d]
                wet = p[k, j] * rain[k, d]
                fall = wet * min(1.0, max(0.0, (T_RAIN - temp) / (T_RAIN - T_SNOW)))
                # Moving x mm off the exposed patch increases the gap by x / shelter.
                moved = min(
                    fall * transfer[j], shelter * max(0.0, relief - (drift - bare))
                )
                bare += fall - moved
                drift += fall + moved * (1 - shelter) / shelter
                thaw = melt * max(temp, 0.0)
                a, b = min(bare, thaw * (1 + extra_thaw * exposure[j])), min(drift, thaw)
                bare -= a
                drift -= b
                liquid[k, j] += wet - fall + (1 - shelter) * a + shelter * b
                cover[k, j] += bare >= least
            store[k, j] = (1 - shelter) * bare + shelter * drift
    return cover, liquid, store
