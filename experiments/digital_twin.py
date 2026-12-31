"""How many pits and tubes would settle how leaky the ground under hill soil is? (digital_twin.yaml). All of it is invented: no field reading is opened.

uv run python experiments/digital_twin.py own OUT                 the fit on readings made by the fit's own model: do its ranges hold?
uv run python experiments/digital_twin.py grow OUT [POOL ...]     ground, readings and each spot's fit, by trouble; the pool "practice" sets the fit's offset
uv run python experiments/digital_twin.py score OUT [PART ...]    campaigns drawn from them, by the marks
uv run python experiments/digital_twin.py after OUT               other ground, worse rings, and the leak that matters
uv run python experiments/digital_twin.py draw OUT TO.png         the picture"""

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import erf, erfc, exp, log, sqrt
from pathlib import Path

import numpy as np
from numba import njit
from scipy.special import ndtri

CORES, SPOTS, SITES = 4, 1600, 40
DAYS = 1216  # from 1 January; readings in the second winter and the third
WINTER = [np.arange(365 * y + 273, 365 * y + 273 + 212) for y in (1, 2)]  # October to April
CELLS = 40
LOG_L = np.linspace(-3, 2, 26)  # decades of mm a day, middles of the fit's bins
DRAWS = 600  # a bin
TAU = 28.0  # days over which the fit's misses hang together; set on practice ground
STAND = 0.2  # m of water on the layer at which the leak is told

# ---- the ground: hourly, 40 cells down the slope, two bodies of water ----------------------------


def weather(site, seed):
    """Hourly rain on the hill, daily evaporation asked for, and the daily rain a nearby gauge would give; mm."""
    r = np.random.default_rng([seed, 1, site])
    year = np.exp(r.uniform(np.log(900), np.log(2500)))
    season = 1 + 0.3 * np.cos(2 * np.pi * (np.arange(DAYS) - 10) / 365)
    odds = np.clip((0.40 + 0.18 * np.log(year / 900)) * season, 0.05, 0.92)
    wet, rain = False, np.zeros((DAYS, 24))
    for t in range(DAYS):
        wet = r.random() < odds[t] + (0.18 if wet else -0.18)
        if wet:
            n = r.integers(3, 16)
            at = (r.integers(0, 24) + np.arange(n)) % 24
            rain[t, at] = r.gamma(0.75) * season[t] * r.dirichlet(np.full(n, 1.5))
    rain *= year * DAYS / 365 / rain.sum()
    pet = r.uniform(380, 520) / 365 * (1 - 0.85 * np.cos(2 * np.pi * (np.arange(DAYS) + 5) / 365))
    gauge = rain.sum(1) * r.lognormal(0, 0.12) * r.lognormal(0, 0.25, DAYS)
    return rain.ravel(), pet, gauge


def ground(n, seed, trouble):
    """n spots, each on its own hill. The leak is even over the decades of LOG_L; campaigns are drawn from these."""
    r = np.random.default_rng([seed, 2])
    ln = lambda mid, sd: mid * np.exp(r.normal(0, sd, n))  # noqa: E731
    g = {
        "site": r.integers(0, SITES, n),
        "leak": 10 ** r.uniform(-3.2, 2.2, n),
        "tan": np.clip(ln(0.18, 0.55), 0.03, 0.6),
        "long": np.clip(ln(220, 0.5), 60, 800),
        "at": r.uniform(0.1, 0.97, n),
        "d": np.clip(ln(0.5, 0.3), 0.25, 0.95),
        "b": np.clip(ln(0.2, 0.4), 0.08, 0.5),
        "side": ln(3.0, 1.3),
        "fade": np.clip(ln(0.3, 0.4), 0.1, 1.0),
        "sy": np.clip(ln(0.08, 0.45), 0.02, 0.25),
        "hold": ln(80, 0.35),
        "seep": ln(25, 0.6),
        "drip": ln(9, 0.3),
        "bypass": r.uniform(0, 0.4, n),
        "gather": r.normal(0, 0.4, n),
        "pipes": ln(3.0, 0.8),
        "thick2": np.clip(ln(3, 0.8), 0.4, 20),
        "t2": ln(5.0, 1.7),
        "s2": np.clip(ln(0.02, 0.7), 0.004, 0.12),
    }
    dx = g["long"] / CELLS
    g["cell"] = np.minimum((g["at"] * CELLS).astype(int), CELLS - 1)
    e, patch = r.normal(0, 1, (n, CELLS)), np.zeros((n, CELLS))
    keep = np.exp(-dx / 15)
    patch[:, 0] = e[:, 0]
    for i in range(1, CELLS):
        patch[:, i] = keep * patch[:, i - 1] + np.sqrt(1 - keep**2) * e[:, i]
    near = np.abs(np.arange(CELLS) - g["cell"][:, None]) * dx[:, None] <= np.maximum(20, dx[:, None])
    mean = lambda f: (f * near).sum(1) / near.sum(1)  # noqa: E731
    f = np.exp(0.5 * patch)
    f /= mean(f)[:, None]
    g["leak0"], holes, feed = g["leak"].copy(), np.zeros(n, bool), np.zeros(n)
    hit = r.random((2, n)) < {"clean": 0, "holes": 0.3, "upslope": 0.3, "all": 0.15}[trouble]
    if trouble in ("holes", "all"):
        holes = hit[0]
        at = (r.random((n, CELLS)) < 0.08) | ((np.arange(CELLS) == g["cell"][:, None] - r.integers(1, 3, n)[:, None]) & near)
        f = np.where(holes[:, None] & at, f * np.exp(r.uniform(np.log(10), np.log(100), (n, CELLS))), f)
        g["leak"] = g["leak"] * mean(f)
    if trouble in ("upslope", "all"):
        feed = hit[1] * r.uniform(1, 5, n)  # times the ground above the spot
    g["leaks"], g["feed"], g["holes"] = g["leak0"][:, None] * f, feed, holes
    g["way"] = g["at"] * g["long"] * r.lognormal(0, 0.15, n)  # upslope distance as read off a map
    return g


@njit(cache=True)
def hill(rain, pet, tan, long, cell, d, b, side, fade, sy, hold, seep, drip, bypass, gather, thick2, t2, s2, leaks, feed):
    """Water over the layer and head under it at the spot, hourly, m above the layer's top. Slope terms are solved together each hour, so no step is too long; returns the water books' worst miss too."""
    n = leaks.size
    dx, dt, base = long / n, 1 / 24, exp(-d / fade)
    ks = side * d / (fade * (1 - base))  # sideways speed at the surface, for `side` the mean over the soil
    wide = np.array([exp(-gather * (i + 0.5) / n) for i in range(n)])
    edge = np.array([exp(-gather * i / n) for i in range(n + 1)])
    c = leaks / 1000 * b / (STAND + b)
    h, u, w = np.zeros(n), np.full(n, 0.3 * thick2), 0.7 * hold  # u: head over the foot of the lower body
    k2 = t2 / thick2
    top = thick2 + b + d
    lo, di, rh, cp = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    outh, outu = np.zeros(rain.size, np.float32), np.zeros(rain.size, np.float32)
    area = dx * wide
    begun = (area * (sy * h + s2 * u)).sum()
    put = gone = 0.0
    for t in range(rain.size):
        p, e = rain[t] / 1000, pet[t // 24] / 24000
        quick = bypass * p if w > 0.5 * hold else 0.0
        w += 1000 * (p - quick)
        w -= 1000 * e * min(1.0, w / (0.5 * hold))
        down = min(w, seep / 8 * exp(-drip * (1 - w / hold)))
        if w - down > 1.4 * hold:
            down = w - 1.4 * hold
        w -= down
        q = down / 1000 + quick
        into = q * area.sum()
        for i in range(n):
            h[i] += q / sy
        if feed > 0:
            j = max(cell - 2, 0)
            x = feed * q * area[: cell + 1].sum()
            h[j] += x / (sy * area[j])
            into += x
        put += into
        for i in range(n):  # through the layer, each way
            push = u[i] - thick2
            a = c[i] / b
            f = a * (h[i] + b - max(push, 0.0)) * dt / (1 + a * dt * (1 / sy + (1 / s2 if push > 0 else 0)))
            f = min(f, h[i] * sy)
            h[i] -= f / sy
            u[i] += f / s2
        for body in range(2):
            v, s = (h, sy) if body == 0 else (u, s2)
            for i in range(n):  # flow at the lower edge of i: k_i v_i tan + T_i (v_i - v_i+1) / dx
                di[i], rh[i], lo[i] = s * area[i] / dt, s * area[i] / dt * v[i], 0.0
            cp[:] = 0
            for i in range(n):
                if body == 0:
                    x = min(max(v[i], 1e-4), d)
                    T = ks * fade * base * (exp(x / fade) - 1)
                else:
                    x = min(max(v[i], 1e-3), 50.0)
                    T = k2 * min(x, thick2)
                run = edge[i + 1] * T / x * tan
                mix = edge[i + 1] * T / dx if i < n - 1 else 0.0
                di[i] += run + mix
                if i < n - 1:
                    di[i + 1] += mix
                    lo[i + 1] = -(run + mix)
                    cp[i] = -mix
            for i in range(1, n):
                m = lo[i] / di[i - 1]
                di[i] -= m * cp[i - 1]
                rh[i] -= m * rh[i - 1]
            v[n - 1] = rh[n - 1] / di[n - 1]
            for i in range(n - 2, -1, -1):
                v[i] = (rh[i] - cp[i] * v[i + 1]) / di[i]
            gone += run * v[n - 1] * dt
            cap = d if body == 0 else top
            for i in range(n):
                if v[i] > cap:
                    gone += (v[i] - cap) * s * area[i]
                    v[i] = cap
        outh[t], outu[t] = h[cell], u[cell] - thick2 - b
    left = (area * (sy * h + s2 * u)).sum()
    return outh, outu, abs(begun + put - gone - left) / put


# ---- what volunteers hand in ---------------------------------------------------------------------

TROUBLES = ["seal", "through", "silt", "missed", "misread"]


def readings(g, i, h, u, r, trouble):
    """Levels as metres below the ground on every day of both winters, NaN for dry; the fit picks the days it is told. Highest level by fortnight and by four weeks, and by day for the logger."""
    d, b = g["d"][i], g["b"][i]
    hit = {k: r.random() < (0.3 if trouble == k else 0.15 if trouble == "all" else 0) for k in TROUBLES}
    foot, foot2 = d - r.uniform(0.0, 0.05), d + b + r.uniform(0.15, 0.5)
    see = np.where(h > 0.002, h, -9.0)
    low = u.astype(float)
    if hit["through"]:  # the hole lets the water down, and the tube shows something between the two
        x = r.uniform(0.2, 1.0)
        see, foot = np.maximum(see, -0.2) * (1 - x) + np.maximum(low, -b - 0.2) * x, d + r.uniform(0.05, 0.2)
    if hit["seal"]:
        x = r.uniform(0.5, 1.0)
        low = np.where(h > 0.002, x * h + (1 - x) * np.maximum(low, d - foot2), low)
    tubes = []
    for v, f in ((see, foot), (low, foot2)):
        v = np.maximum(v, d - f - 0.001)
        if hit["silt"]:  # answers late, its foot fills, and the tube creeps
            lag, last = 1 - np.exp(-1 / 24 / r.uniform(2, 15)), v[0]
            out = np.empty_like(v)
            for t in range(v.size):
                last += lag * (v[t] - last)
                out[t] = last
            f -= r.uniform(0, 0.12)
            v = np.maximum(out, d - f - 0.001) + np.linspace(0, r.normal(0, 0.05), v.size)
        tubes.append((v, f))
    err = 0.05 if hit["misread"] else 0.015
    noon = [w * 24 + 12 for w in WINTER]
    got = {}
    for name, (v, f) in zip(("shallow", "deep"), tubes):
        y = d - np.array([v[k] for k in noon])
        dry = y >= f - 0.01
        y = np.clip(y + r.normal(0, err, y.shape), -0.05, f)
        if hit["misread"]:  # one in ten is out by ten centimetres or booked to the wrong day
            y = np.where(r.random(y.shape) < 0.1, y + r.choice([-0.1, 0.1], y.shape), y)
        got[name] = np.where(dry, np.nan, y)
        got[name + "_foot"] = f
    v, f = tubes[0]
    day = np.array([v[w[0] * 24 : (w[-1] + 1) * 24].reshape(-1, 24) for w in WINTER])
    got["log"] = np.where(d - day.mean(2) >= f - 0.01, np.nan, d - day.mean(2) + r.normal(0, 0.01))
    for k in (14, 28):
        y = np.full((2, 212), np.nan)
        for t in range(k, 212, k):
            y[:, t] = d - day[:, t - k : t].max((1, 2)) + r.normal(0, err, 2)
        got[f"mark{k}"] = np.where(y >= f - 0.01, np.nan, y)
    miss = r.random((2, 212)) < (0.35 if hit["missed"] else 0.05)
    got["seen"] = ~miss
    w = np.r_[WINTER[0], WINTER[1]]
    hd, ud = h[w * 24 + 12], u[w * 24 + 12]
    wet = hd > 0.05
    from_below = wet.mean() > 0.05 and (ud[wet] >= 0).mean() > 0.5
    got["press"] = (ud[wet] >= -b).mean() if wet.any() else 0.0  # share of wet days when water below touches the layer
    got["kind"] = 0 if wet.mean() <= 0.05 else 2 if from_below else 1  # hardly wet, from above, from below
    got["winter"] = d - np.minimum(hd, d).mean()
    k = g["side"][i] / g["pipes"][i]
    got["bail"] = k * r.lognormal(0, 0.5) if np.nanmin(np.r_[got["shallow"][0, ::14], 9]) < f - 0.08 else np.nan
    got["pit_d"] = d + r.normal(0, 0.04)
    got["pit_sy"] = g["sy"][i] * r.lognormal(0, 0.35)
    grey_below = got["kind"] == 2
    got["pit_grey"] = float(grey_below if r.random() < 0.7 else not grey_below)
    got["ring"] = g["leak0"][i] * r.lognormal(0, 1.0)
    return got


# ---- the fit: one bucket, by the day -------------------------------------------------------------

# parts of the likelihood; a plan is a weight for each
PARTS = ["w1a", "w1b", "w2a", "w2b", "late", "m1", "m2", "m1x", "m2x", "mlate", "log1", "log2"]
D1 = ["w1a", "w1b"]
PLANS = {  # name: (pit, bail, deep tube, shallow parts)
    "full": (1, 1, 1, [*D1, "m1"]),
    "two winters": (1, 1, 1, [*D1, "w2a", "w2b", "m1", "m2"]),
    "28 days": (1, 1, 1, ["w1a", "m1x"]),
    "28 days, two winters": (1, 1, 1, ["w1a", "m1x", "w2a", "m2x"]),
    "logger": (1, 1, 1, ["log1", "m1"]),
    "logger, two winters": (1, 1, 1, ["log1", "log2", "m1", "m2"]),
    "no deep": (1, 1, 0, [*D1, "m1"]),
    "no marker": (1, 1, 1, D1),
    "no bail": (1, 0, 1, [*D1, "m1"]),
    "no pit": (0, 1, 1, [*D1, "m1"]),
    "levels alone": (0, 0, 0, D1),
    "pilot": (1, 1, 1, ["late", "mlate"]),
    "no visits": (1, 0, 0, []),
}


@njit(cache=True)
def upper(x):
    return 0.5 * erfc(x / sqrt(2))


@njit(cache=True)
def chance(y, model, dry, foot, sd):
    """Log chance of a reading (NaN: dry) at a tube that ends at `foot`; one in twenty is taken for a slip."""
    if dry:
        model = max(model, foot) + sd
    if np.isnan(y):
        return log(0.95 * upper((foot - model) / sd) + 0.05 * 0.5)
    z = (y - model) / sd
    return log(0.95 * exp(-0.5 * z * z) / (sd * 2.5066) + 0.05)


@njit(cache=True, fastmath=True)
def bucket(gauge, pet, first, last, start, par, form):
    """Each draw's level over the layer by the day, m, from `start`; the draws go through a day together. par: leak m a day, side 1 a day, yield, depth, hold mm, rain, sd, mm a day let down by full soil.
    form: 0 a slope that holds what fell since its top's water set out, 1 a bucket that drains by its level, 2 water from below, whose side is its own drain and leak its rest level under the layer; then how fast the drip falls as soil drains (powers 4, 8, 16), and how sideways flow grows with level (1, 2, 3)."""
    n = par.shape[0]
    h, w, came = np.zeros(n), par[:, 4].copy(), np.zeros((last - first, n))
    out = np.zeros((last - start, n), np.float32)
    reach = np.array([int(min(par[j, 2] / max(par[j, 1], 1e-6), 400.0)) + 1 for j in range(n)])
    q = np.zeros(n)
    for t in range(first, last):
        rain, asked = gauge[t], pet[t]
        for j in range(n):
            hold = par[j, 4]
            x = max(w[j] + rain * par[j, 5] - asked * min(1.0, w[j] / (0.5 * hold)), 0.0)
            f = min(x / hold, 1.0)
            f = f * f
            f = f * f
            g = f * f
            f = f if form[j, 1] == 0 else (g if form[j, 1] == 1 else g * g)
            y = min(x, max(par[j, 7] * f, x - 1.3 * hold))
            w[j] = x - y
            q[j] = y / 1000
        for j in range(n):
            leak, a, sy, d = par[j, 0], par[j, 1], par[j, 2], par[j, 3]
            if form[j, 0] == 0:
                gone = came[t - first - reach[j]][j] if t - first >= reach[j] else 0.0
                x = min(max(h[j] * sy + q[j] - leak - gone, 0.0) / sy, d)
                came[t - first, j] = (x - h[j]) * sy + gone
                h[j] = x
            elif form[j, 0] == 1:
                g = max(h[j] / d, 0.05)
                g = 1.0 if form[j, 2] == 0 else (g if form[j, 2] == 1 else g * g)
                h[j] = min(max(h[j] * sy + q[j] - leak, 0.0) / (1 + a * g / sy) / sy, d)
            else:
                h[j] = min(((h[j] + leak) * sy + q[j]) / (1 + a / sy) / sy - leak, d)
        if t >= start:
            out[t - start] = h
    return out


@njit(cache=True)
def score(level, days, par, below, y, y2, log_, m14, m28, seen, foot, foot2, tau):
    """Each draw's log chance by part for the shallow tube, and for the deep one. `level` starts the day before the first of `days`."""
    n = par.shape[0]
    out, deep = np.zeros((n, 12)), np.zeros((n, 5))
    big = np.zeros(n)
    for s in range(days.size):
        at = days[s]
        for k in range(0, 212, 1):
            if k % 3 == 0:
                for j in range(n):
                    h = level[at + k, j]
                    out[j, 10 + s] += min(1.0, 3 / tau) * chance(log_[s, k], par[j, 3] - h, h <= 0, foot, par[j, 6])
            if k % 14 or not seen[s, k]:
                continue
            for j in range(n):
                h, d, sd = level[at + k, j], par[j, 3], par[j, 6]
                e = chance(y[s, k], d - h, h <= 0, foot, sd)
                part = 2 * s + (k // 14) % 2
                out[j, part] += e
                if s == 0 and k >= 123:
                    out[j, 4] += e
                if below:
                    e = chance(y2[s, k], d - h, False, foot2, sd)
                elif np.isnan(y2[s, k]):
                    e = log(0.65)
                else:
                    e = log(0.25 / 0.6 if y2[s, k] > d else 0.1 / 0.5)
                deep[j, part] += e
                if s == 0 and k >= 123:
                    deep[j, 4] += e
            for span, m, col in ((14, m14, 5), (28, m28, 7)):
                if k == 0 or k % span:
                    continue
                big[:] = 0
                for t in range(at + k - span - 1, at + k):
                    for j in range(n):
                        big[j] = max(big[j], level[t, j])
                for j in range(n):
                    e = chance(m[s, k], par[j, 3] - big[j], big[j] <= 0, foot, par[j, 6])
                    out[j, col + s] += e
                    if span == 14 and s == 0 and k >= 137:
                        out[j, 9] += e
    return out, deep


def draws(r, n, got, tan, way, pit, bail, below):
    """What the fit takes the ground to be before a level is read."""
    ln = lambda mid, sd: mid * np.exp(r.normal(0, sd, n))  # noqa: E731
    d = np.clip(got["pit_d"] + r.normal(0, 0.05, n) if pit else ln(0.5, 0.35), 0.1, 1.2)
    sy = np.clip(ln(got["pit_sy"], 0.4) if pit else ln(0.08, 0.6), 0.01, 0.35)
    k = ln(2 * got["bail"], 1.1) if bail and np.isfinite(got["bail"]) else ln(2.0, 1.6)
    rest = [ln(80, 0.4), ln(1.0, 0.15), ln(0.10, 0.25), ln(50, 0.7)]
    form = np.column_stack([np.full(n, 2) if below else r.integers(0, 2, n), r.integers(0, 3, n), r.integers(0, 3, n)])
    if below:
        return np.column_stack([ln(0.7, 0.8), ln(0.01, 1.5) * ln(0.04, 0.7), ln(0.04, 0.8), d, *rest]), form
    return np.column_stack([np.zeros(n), k * tan / way, sy, d, *rest]), form


def spot(g, i, sky, seed, trouble, tau, own=False, tilt=1.0, every=True):
    """One spot's truth, and the log chance of its readings by plan: a leak bin each, then wet from below."""
    r = np.random.default_rng([seed, 3, i])
    rain, pet, gauge = sky[g["site"][i]]
    starts = np.array([w[0] for w in WINTER])
    if own:
        got = made_by_fit(g, i, gauge, pet, starts, r)
        miss = 0.0
    else:
        h, u, miss = hill(rain, pet, *(g[k][i] for k in ("tan", "long", "cell", "d", "b", "side", "fade", "sy", "hold", "seep", "drip", "bypass", "gather", "thick2", "t2", "s2", "leaks", "feed")))
        got = readings(g, i, h, u, r, trouble)
    answers = np.zeros((len(PLANS), LOG_L.size + 1))
    r = np.random.default_rng([seed, 4, i])
    step = LOG_L[1] - LOG_L[0]
    for pit in (0, 1):
        for bail in (0, 1):
            plans = [(k, p) for k, p in enumerate(PLANS.values()) if p[:2] == (pit, bail)]
            if not (every or (pit and bail)):
                answers[[k for k, _ in plans]] = np.nan
                continue
            for below in (False, True):
                n = DRAWS * LOG_L.size if not below else DRAWS * 10
                par, form = draws(r, n, got, g["tan"][i], g["way"][i], pit, bail, below)
                par[:, 1] *= 1 if below else tilt
                if not below:
                    par[:, 0] = 10 ** (np.repeat(LOG_L, DRAWS) + r.uniform(-step / 2, step / 2, n)) / 1000
                last = DAYS if pit and bail else WINTER[0][-1] + 1
                level = bucket(gauge, pet, 270, last, starts[0] - 1, par, form)
                days = (starts if pit and bail else starts[:1]) - starts[0] + 1
                shallow, deep = score(level, days, par, below, got["shallow"], got["deep"], got["log"], got["mark14"], got["mark28"], got["seen"], got["shallow_foot"], got["deep_foot"], tau)
                for k, (_, _, two, parts) in plans:
                    thin = {p: min(1.0, (28 if "28" in list(PLANS)[k] else 14) / tau) for p in PARTS} | {"log1": 1.0, "log2": 1.0}
                    v = sum((thin[p] * shallow[:, PARTS.index(p)] for p in parts), np.zeros(n))
                    if two:
                        v = v + sum(thin[p] * deep[:, PARTS.index(q)] for p, q in ((p, p.replace("log1", "w1a").replace("log2", "w2a")) for p in parts) if q in PARTS[:5])
                    if pit:
                        v = v + np.log(0.75 if bool(got["pit_grey"]) == below else 0.25)
                    top = v.max()
                    if below:
                        answers[k, -1] = top + np.log(np.exp(v - top).mean())
                    else:
                        x = np.exp(v - top).reshape(LOG_L.size, DRAWS)
                        x = np.pad(x.mean(1), 1, mode="edge")
                        answers[k, :-1] = top + np.log(0.25 * x[:-2] + 0.5 * x[1:-1] + 0.25 * x[2:] + 1e-300)
    return answers, got, miss


def made_by_fit(g, i, gauge, pet, starts, r):
    """Readings from the fit's own bucket, its own guesses and its own slips."""
    got = {"pit_d": g["d"][i], "pit_sy": g["sy"][i], "bail": g["side"][i] / 2, "ring": g["leak0"][i] * r.lognormal(0, 1.0)}
    below = r.random() < 0.3
    par, form = draws(r, 1, got, g["tan"][i], g["way"][i], 1, 1, below)
    if not below:
        par[0, 0] = g["leak"][i] / 1000
    d, sd = par[0, 3], par[0, 6]
    level = np.r_[np.zeros(270), bucket(gauge, pet, 270, DAYS, 270, par, form)[:, 0]]
    foot, foot2 = got["pit_d"], got["pit_d"] + 0.5

    def tell(v, f, never=True):
        y = np.where((v <= 0) & never, np.maximum(d - v, f) + sd, d - v) + r.normal(0, sd, v.shape)
        y = np.where(r.random(v.shape) < 0.05, r.uniform(0, 1, v.shape), y)
        return np.where(y >= f, np.nan, y)

    v = np.array([level[w] for w in WINTER])
    peak = np.array([np.maximum(level[w], level[w - 1]) for w in WINTER])  # as the fit takes a day's highest
    deep = tell(v, foot2, False) if below else np.where(r.random(v.shape) < 0.65, np.nan, np.where(r.random(v.shape) < 0.71, r.uniform(d, d + 0.6, v.shape), r.uniform(d - 0.5, d, v.shape)))
    got |= {"shallow": tell(v, foot), "deep": deep, "log": tell(v, foot), "seen": np.ones((2, 212), bool), "shallow_foot": foot, "deep_foot": foot2}
    for k in (14, 28):
        y = np.full((2, 212), np.nan)
        for t in range(k, 212, k):
            y[:, t] = tell(peak[:, t - k : t].max(1), foot)
        got[f"mark{k}"] = y
    got |= {"pit_grey": float(below if r.random() < 0.75 else not below), "kind": 2 if below else 1, "press": float(below), "winter": d - v.mean()}
    return got


def part(job):
    os.nice(5)
    a, z, n, seed, trouble, tau, own, tilt, every = job
    where = trouble if trouble in ("holes", "upslope", "all") else "clean"
    g = ground(n, seed, where)
    sky = [weather(s, seed) for s in range(SITES)]
    rows = [spot(g, i, sky, seed, trouble, tau, own, tilt, every) for i in range(a, z)]
    keep = ("kind", "winter", "ring", "press")
    return [np.array([x[0] for x in rows]), np.array([[x[1][k] for k in keep] for x in rows], float), max(x[2] for x in rows), np.array([rule(x[1]) for x in rows])]


def rule(got):
    """What a volunteer would say by eye: of visits with water in the shallow tube, is the deep one's level above its foot by more than half the way up to it? 1 above, 2 below, 0 no water met."""
    y, y2, ok = got["shallow"][0, ::14], got["deep"][0, ::14], got["seen"][0, ::14]
    wet = np.isfinite(y) & ok
    if wet.sum() < 2:
        return 0
    return 2 if (np.where(np.isfinite(y2[wet]), y2[wet], 9) <= got["pit_d"]).mean() > 0.5 else 1


def grow(n, seed, trouble, tau=None, own=False, tilt=1.0, every=True):
    tau = tau or TAU
    cut = np.linspace(0, n, 41).astype(int)
    with ProcessPoolExecutor(CORES) as pool:
        got = list(pool.map(part, [(a, z, n, seed, trouble, tau, own, tilt, every) for a, z in zip(cut[:-1], cut[1:])]))
    g = ground(n, seed, trouble if trouble in ("holes", "upslope", "all") else "clean")
    told = np.concatenate([x[1] for x in got])
    return {"fit": np.concatenate([x[0] for x in got]), "kind": told[:, 0], "winter": told[:, 1], "ring": told[:, 2], "press": told[:, 3], "books": max(x[2] for x in got), "rule": np.concatenate([x[3] for x in got]), "leak": g["leak"], "leak0": g["leak0"], "d": g["d"], "holes": g["holes"], "feed": g["feed"]}


# ---- campaigns -----------------------------------------------------------------------------------

MIDS, SPREADS = (np.log10(0.03), 1.0), (0.2, 0.9)  # decades of mm a day; what campaigns are drawn from, and what the fit allows
MID, SPREAD, FROM_BELOW = np.linspace(*MIDS, 52), np.linspace(*SPREADS, 29), np.array([0.05, 0.2, 0.35, 0.5, 0.7])
RING = 0.5  # decades between a ring's leak and that of the ground around it, as the fit has it
SHAPE = np.exp(-0.5 * ((LOG_L - MID[:, None, None]) / SPREAD[:, None]) ** 2)
SHAPE /= SHAPE.sum(-1, keepdims=True)


def people(logs, ring=None, offset=(0.0, 0.0), ring_sd=RING):
    """The middle and the spread of a campaign's leaks from its spots' chances (spots, bins + 1): low, middle and high of a nine-in-ten range each.
    offset: decades by which this fit reads leaks too small, the same at every spot, and the doubt in it."""
    p = np.exp(logs - logs.max(1, keepdims=True))
    seen = 1.0 if ring is None else np.exp(-0.5 * ((LOG_L - np.log10(ring)[:, None]) / ring_sd) ** 2)
    total = 0.0
    turns = np.linspace(-2, 2, 9) if offset[1] else np.zeros(1)
    parts = []
    for x in turns:
        off = offset[0] + x * offset[1]
        q = np.stack([np.interp(LOG_L - off, LOG_L, row) for row in p[:, :-1]]) * seen
        a = np.tensordot(SHAPE, q, (2, 1))  # middle, spread, spot
        b = np.tensordot(SHAPE, seen * np.ones_like(q), (2, 1)) * p[:, -1]
        parts.append(np.stack([np.log(c * b + (1 - c) * a + 1e-300).sum(-1) for c in FROM_BELOW]) - 0.5 * x * x)
    top = max(x.max() for x in parts)
    total = sum(np.exp(x - top).sum(0) for x in parts)
    out = []
    for grid, m in ((MID, total.sum(1)), (SPREAD, total.sum(0))):
        c = np.cumsum(m) / m.sum()
        out.append([np.interp(q, c - 0.5 * m / m.sum(), grid) for q in (0.05, 0.5, 0.95)])
    return np.array(out)


def campaigns(pool, plan, n, times, seed, wet_bias=False, loggers=0, logger="logger", ring=False, mid=None, offset=(0.0, 0.0), ring_off=(0.0, 0.2)):
    """Rows of true middle, true spread, then the two ranges. Leaks of a campaign are spread evenly by log about a middle, evenly within MIDS and SPREADS."""
    r = np.random.default_rng([seed, 5])
    order = np.argsort(pool["leak0"])
    logs = np.log10(pool["leak0"][order])
    after = np.log10(pool["leak"][order])
    names, rows = list(PLANS), []
    for _ in range(times):
        m, s = r.uniform(*MIDS) if mid is None else np.log10(mid), r.uniform(*SPREADS)
        lo, hi = 0.5 * (1 + np.array([erf((x - m) / s / 2**0.5) for x in (LOG_L[0] - 0.1, LOG_L[-1] + 0.1)]))
        find = lambda k: np.clip(np.searchsorted(logs, m + s * ndtri(r.uniform(lo, hi, k))), 0, len(logs) - 1)  # noqa: B023, E731
        many = after[find(4000)]
        q = np.quantile(many, [0.16, 0.5, 0.84])
        at = find(n)
        if wet_bias:
            three = np.stack([at, find(n), find(n)])
            at = three[np.argmin(pool["winter"][order][three], 0), np.arange(n)]
        idx = order[at]
        f = pool["fit"][idx, names.index(plan)]
        if loggers:  # those spots' chances by the other plan
            f = np.concatenate([pool["fit"][idx[:loggers], names.index(logger)], f[loggers:]])
        rows.append(np.r_[q[1], (q[2] - q[0]) / 2, people(f, pool["ring"][idx] * 10 ** (r.normal(0, ring_off[1]) + r.normal(0, ring_off[0], n)) if ring else None, offset, (RING**2 + ring_off[0] ** 2) ** 0.5).ravel()])
    return np.array(rows)


def marks(x):
    """Share of campaigns with the middle within three times, and the spread within twice; share whose nine-in-ten range holds each; the middle's typical bias; the miss that nine in ten stay under; and the width of its range, the last three in times."""
    off, off2 = x[:, 3] - x[:, 0], np.log2(x[:, 6] / x[:, 1])
    return [(np.abs(off) <= np.log10(3)).mean(), (np.abs(off2) <= 1).mean(), ((x[:, 2] <= x[:, 0]) & (x[:, 0] <= x[:, 4])).mean(), ((x[:, 5] <= x[:, 1]) & (x[:, 1] <= x[:, 7])).mean(), 10 ** np.median(off), 10 ** np.quantile(np.abs(off), 0.9), 10 ** np.median(x[:, 4] - x[:, 2])]


HEAD = f"{'':50s} mid<3x  spread<2x  mid held  spread held  bias x  miss x  range x"


def tell(name, x):
    a, b, c, d, e, m, f = marks(x)
    print(f"{name:50s} {a:6.2f} {b:9.2f} {c:9.2f} {d:11.2f} {e:8.2f} {m:7.1f} {f:8.1f}", flush=True)


def one(job):
    os.nice(5)
    name, path, kw = job
    return name, campaigns(dict(np.load(path)), **kw)


def table(jobs):
    print(HEAD)
    with ProcessPoolExecutor(CORES) as pool:
        for name, x in pool.map(one, jobs):
            tell(name, x)


def kinds(pool, plan):
    """Of spots truly wet from above, and from below, the share told wrongly by the fit and by eye."""
    f = pool["fit"][:, list(PLANS).index(plan)]
    top = f.max(1, keepdims=True)
    p = np.exp(f - top)
    # leaks weighted as the middling campaign's, 0.5 mm a day and 0.6 decades
    w = np.exp(-0.5 * ((LOG_L - np.log10(0.5)) / 0.6) ** 2)
    above = 0.7 * (p[:, :-1] * w).sum(1) / w.sum()
    below = 0.3 * p[:, -1]
    return below / (above + below)


# what main grows: name: (trouble, seed, TAU, tilt of the fit's sideways speed, every plan)
PRACTICE, MAIN = 11, 23
POOLS = {"practice": ("clean", PRACTICE, TAU, 1, True), "clean": ("clean", MAIN, TAU, 1, True), "all": ("all", MAIN, TAU, 1, True)}
POOLS |= {k: (k, MAIN, TAU, 1, False) for k in ("holes", "upslope", *TROUBLES)}
POOLS |= {"tau 14": ("clean", MAIN, 14.0, 1, False), "side x3": ("clean", MAIN, TAU, 3.0, False), "side /3": ("clean", MAIN, TAU, 1 / 3, False)}
POOLS |= {"clean again": ("clean", 31, TAU, 1, False), "all again": ("all", 31, TAU, 1, False), "practice all": ("all", PRACTICE, TAU, 1, False)}  # looked at after


def offsets(out):
    """By plan, how far 80 practice spots miss the middle, and by how much that differs between campaigns: what more spots do not mend."""
    path = out / "offsets.npz"
    if not path.exists():
        jobs = [(p, out / "practice.npz", {"plan": p, "n": 80, "times": 200, "seed": 2}) for p in PLANS]
        with ProcessPoolExecutor(CORES) as pool:
            got = {k: x[:, 0] - x[:, 3] for k, x in pool.map(one, jobs)}
        np.savez(path, **{k: np.array([np.median(v), v.std()]) for k, v in got.items()})
    return {k: tuple(v) for k, v in np.load(path).items()}


def main():
    what, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if what == "own":
        path = out / "own.npz"
        np.savez(path, **grow(SPOTS, 7, "clean", 14.0, True, every=False))
        table([(f"{plan}, {n} spots", path, {"plan": plan, "n": n, "times": 400, "seed": 1}) for plan in ("full", "two winters", "logger", "no deep") for n in (10, 40)])
    if what == "grow":
        for name in sys.argv[3:] or POOLS:
            trouble, seed, tau, tilt, every = POOLS[name]
            got = grow(SPOTS, seed, trouble, tau, tilt=tilt, every=every)
            np.savez(out / f"{name}.npz".replace("/", "over "), **got)
            print(name, "water books' worst miss", got["books"], f"{time.time() - t0:.0f} s", flush=True)
    if what == "score":
        score_all(out)
    if what == "after":
        after(out)
    if what == "draw":
        draw(out, sys.argv[3])
    print(f"{time.time() - t0:.0f} s")


def after(out):
    """Looked at once the marks were scored: other ground, an offset that knows of the troubles, worse rings, and which side of a leak that matters the middle falls."""
    off = offsets(out)["full"]
    x = campaigns(dict(np.load(out / "practice all.npz")), "full", 80, 200, 2)
    v = x[:, 0] - x[:, 3]
    known = (np.median(v), v.std())
    print(f"offset set on practice ground with every trouble: {known[0]:.2f}, {known[1]:.2f}")
    base = {"plan": "full", "times": 400, "seed": 3}
    table([(f"{pool}, {n}", out / f"{pool}.npz", base | {"n": n, "offset": off}) for pool in ("clean again", "all again") for n in (10, 20, 40, 80, 320)]
          + [(f"{pool}, offset knows the troubles, {n}", out / f"{pool}.npz", base | {"n": n, "offset": known}) for pool in ("all", "all again") for n in (20, 40, 80, 320)])
    print("\nrings alone, every trouble in: each ring off by so many decades, all of a campaign's together by so many")
    table([(f"{(0.43**2 + one**2) ** 0.5:.2f} each, {every} shared, {n} spots", out / "all.npz", base | {"plan": "no visits", "n": n, "ring": True, "ring_off": (one, every)}) for one in (0.0, 0.9) for every in (0.2, 0.5) for n in (10, 20, 40)])
    print("\nis the middle leak over or under 2.4 mm a day, where winter soil turns at 1,100 mm of rain (leak_map.yaml)? share told right, by its true size")
    for pool in ("clean", "all"):
        for n in (10, 40):
            x = campaigns(dict(np.load(out / f"{pool}.npz")), "full", n, 600, 4, offset=off)
            t, right = 10 ** x[:, 0], (x[:, 3] > np.log10(2.4)) == (x[:, 0] > np.log10(2.4))
            print(pool, n, {f"{a:g} to {b:g}": round(float(right[(t >= a) & (t < b)].mean()), 2) for a, b in ((0, 0.3), (0.3, 1), (1, 2.4), (2.4, 5), (5, 99))})


def score_all(out):
    off = offsets(out)
    print("offset, decades, and its doubt:", {k: tuple(np.round(v, 2)) for k, v in off.items()})

    def job(name, pool, plan="full", n=20, times=400, by=None, **kw):
        return name, out / f"{pool}.npz".replace("/", "over "), {"plan": plan, "n": n, "times": times, "seed": 3, "offset": off[by or plan], **kw}

    part = sys.argv[3:] or ["spots", "plans", "troubles", "money", "kinds"]
    if "spots" in part:
        for pool in ("clean", "all"):
            print(f"\n{pool}: spots")
            table([job(f"{plan}, {n}", pool, plan, n) for plan in ("full", "two winters") for n in (5, 10, 20, 40, 80, 320)] + [job(f"full, 40, middle {m} mm a day", pool, "full", 40, mid=m) for m in (0.05, 0.2, 0.6, 2, 6)] + [job(f"full, {n}, offset not known", pool, "full", n, offset=(0.0, 0.0)) for n in (20, 80)])
    if "plans" in part:
        for pool in ("clean", "all"):
            for n in (20, 80):
                print(f"\n{pool}, {n} spots: plans")
                table([job(k, pool, k, n) for k in PLANS] + [job("full + ring", pool, "full", n, ring=True), job("rings alone", pool, "no visits", n, ring=True, offset=(0.0, 0.0)), job("levels alone + ring", pool, "levels alone", n, ring=True)])
        print("\npilot, February to April")
        table([job(f"pilot {pool} {n}{' + ring' * g}", pool, "pilot", n, ring=g) for pool in ("clean", "all") for n in (10, 20) for g in (False, True)])
    if "troubles" in part:
        print("\n40 spots, full: one trouble at three spots in ten")
        table([job(k, k, "full", 40) for k in ("clean", "holes", "upslope", *TROUBLES, "all")] + [job("wettest of three chosen", "clean", "full", 40, wet_bias=True), job("all, and wettest of three", "all", "full", 40, wet_bias=True)])
        print("\nis it leak or side flow? the fit told that water runs sideways three times faster, or slower; and visits taken for free of each other")
        table([job(f"{k}, {n}", k, "full", n) for k in ("clean", "side x3", "side /3", "tau 14") for n in (20, 80, 320)])
    if "money" in part:
        print("\nthe same money: a logger for five spots, or for two")
        table([job(name, pool, "full", n, loggers=k) for pool in ("clean", "all") for name, n, k in ((f"{pool}: 20 spots, 4 loggers", 20, 4), (f"{pool}: 40 spots", 40, 0), (f"{pool}: 28 spots", 28, 0), (f"{pool}: 20 spots", 20, 0), (f"{pool}: 20 spots, 20 loggers", 20, 20))])
    if "kinds" in part:
        print("\nwet from above or below, over a middling campaign (0.6 mm a day, 0.6 decades): wrong of truly above, wrong of truly below, share of those called below that are; then by eye, and share it cannot tell")
        for pool in ("clean", "holes", "upslope", *TROUBLES, "all"):
            x = dict(np.load(out / f"{pool}.npz"))
            w = np.exp(-0.5 * ((np.log10(x["leak0"]) - np.log10(0.6)) / 0.6) ** 2)
            above, below = x["kind"] == 1, x["kind"] == 2
            share = lambda a, b: (w * (a & b)).sum() / max((w * b).sum(), 1e-9)  # noqa: B023, E731
            print(f"{pool}: hardly wet, above, below {share(~above & ~below, w > 0):.2f} {share(above, w > 0):.2f} {share(below, w > 0):.2f}")
            for plan in ("full", "no deep", "no pit", "levels alone", "logger", "pilot"):
                p = kinds(x, plan)
                if np.isfinite(p).all():
                    says = p > 0.5
                    print(f"   {plan:14s} {share(says, above):.2f} {share(~says, below):.2f} {share(below, says):.2f}")
            eye = x["rule"]
            print(f"   {'by eye':14s} {share(eye == 2, above & (eye > 0)):.2f} {share(eye == 1, below & (eye > 0)):.2f} {share(below, eye == 2):.2f}   cannot tell {share(eye == 0, above | below):.2f}")


def draw(out, to):
    import matplotlib.pyplot as plt

    ink, grey, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
    plt.rcParams |= {"font.family": "sans-serif", "font.size": 11, "text.color": ink, "axes.edgecolor": "#cccccc", "xtick.color": grey, "ytick.color": grey}
    fig = plt.figure(figsize=(10, 9.6), facecolor="white")
    fig.text(0.05, 0.965, "Two tubes tell you where the water comes from. They do not tell you the leak.", fontsize=15, weight="bold")
    fig.text(0.05, 0.94, "From invented hills and invented readings. Nothing here was measured.", color=grey)
    for k, (title, low, say) in enumerate((("Held up from above", 0.12, "deep tube low or dry:\nthe layer is holding rain up"), ("Pushed up from below", 0.80, "deep tube as high as the shallow:\nthe ground beneath is full, or the seal leaks"))):
        ax = fig.add_axes([0.05 + 0.47 * k, 0.50, 0.43, 0.40])
        ax.set(xlim=(0, 10), ylim=(-0.75, 1.42))
        ax.axis("off")
        ax.fill_between([0, 10], 0.32, 1, color="#eadfce", lw=0)
        ax.fill_between([0, 10], 0.20, 0.32, color="#8a7560", lw=0)
        ax.fill_between([0, 10], -0.62, 0.20, color="#dcdcdc", lw=0)
        ax.fill_between([0, 10], 0.32, 0.80, color=blue, alpha=0.25, lw=0)
        if k:
            ax.fill_between([0, 10], -0.62, 0.20, color=blue, alpha=0.25, lw=0)
        for x, foot, level in ((3, 0.35, 0.80), (6, -0.45, low if k else -0.36)):
            ax.fill_between([x - 0.17, x + 0.17], foot, 1.12, color="white", ec=ink, lw=1.3, zorder=3)
            ax.fill_between([x - 0.17, x + 0.17], foot, level, color=blue, lw=0, zorder=4)
        ax.text(3, 1.16, "shallow", ha="center")
        ax.text(6, 1.16, "deep, sealed", ha="center")
        ax.text(0.15, 1.33, title, fontsize=13, weight="bold")
        ax.text(9.85, 0.91, "soil", ha="right", va="center")
        ax.text(9.85, 0.26, "tight layer", ha="right", va="center", color="white")
        ax.text(9.85, -0.5, "weathered rock", ha="right", va="center")
        ax.text(0.15, -0.72, say, va="top", color=ink)
    ax = fig.add_axes([0.10, 0.085, 0.84, 0.30])
    n = [5, 10, 20, 40, 80]
    off = offsets(out)["full"]
    miss = lambda **kw: [10 ** np.quantile(np.abs((x := campaigns(dict(np.load(out / "all.npz")), n=k, times=400, seed=3, **kw))[:, 3] - x[:, 0]), 0.9) for k in n]  # noqa: E731
    ax.axhline(3, color=grey, lw=1)
    ax.text(84, 2.92, "good enough:\nwithin 3 times", va="top", color=grey)
    for y, c, name in ((miss(plan="full", offset=off), blue, "tubes"), (miss(plan="no visits", ring=True), orange, "ring test on the layer,\nif its error is as guessed")):
        ax.plot(n, y, color=c, lw=2, marker="o", ms=8, clip_on=False)
        ax.text(n[1] * 1.04, y[1] * 1.07, name, va="bottom", ha="left")
    ax.set(xscale="log", yscale="log", xlim=(4.7, 118), ylim=(1.8, 14))
    ax.set_xticks(n, n)
    ax.set_yticks([2, 3, 5, 10], ["2 times", "3", "5", "10"])
    ax.minorticks_off()
    ax.set_xlabel("spots dug, one winter, with the usual mistakes", color=ink)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.set_title("How far out the middle leak may be (nine campaigns in ten do better)", loc="left", fontsize=12, weight="bold")
    fig.savefig(to, dpi=130)


if __name__ == "__main__":
    main()
