"""What readings leave open when the rain is known but not how much of it reaches the table, nor when. Knows nothing of any hidden hill.

Of each rain a share f arrives; of that a part d comes late, evenly over the LAG days after the rain's own day. All is linear, so with
F, H the flow and head (Sy = 1) of a hill whose rain all arrives,
    flow = f F(K / Sy)      head = (f / Sy) H(K / Sy)
and f, K and Sy times one number leave every head as it was. With g = f / Sy and u = 1 / Sy each reading bounds f, g or u for
a given layout, K / Sy and d, so the ranges below come from algebra, not from a grid of f and Sy.
"""
from functools import cache
from typing import NamedTuple

import numpy as np
from family import FLOW_MM, HEAD_CM, MESH, SPEEDS, hills
from section import LONG, Section, ground

READ = [2, 5, 10, 20]
TIMES = np.array([2, 5, 10, 20, 30, 32, 35])  # rain 1 on day 0-1, rain 2 on day 30-31
AT = 10., 60., 75.
RAIN_1, RAIN_2, SECOND = 10., 25., 30
LAG = 10.
LATE = np.arange(0, .301, .05)
SHARES, YIELDS = (.3, 1.), (.05, .25)


def respond(s, speed, begin, days, times=TIMES, where=None):
    """Flow so far (times), mm, and head at the top (times, nx), cm, for Sy = 1 and 1 mm arriving evenly from `begin` for `days`.
    `where`: how much of it falls at each x, mean 1."""
    mu = speed * s.rate
    start = .1 * (s.start if where is None else where @ s.modes)
    since = np.asarray(times, float)[:, None] - begin
    wet = np.clip(since, 0, days)
    a = start / days * -np.expm1(-mu * wet) / mu * np.exp(-mu * np.maximum(since - days, 0))
    sent = (start * wet / days - a) / mu
    return speed * (sent @ (s.to_stream @ s.modes)) * 10 / LONG, a @ s.modes.T


def heads(s, h):
    return np.array([[np.interp(x, s.x, row) for x in AT] for row in h])


class Table(NamedTuple):
    flow: np.ndarray  # (n, times), mm for 1 mm
    head: np.ndarray  # (n, times, AT), cm for 1 mm and Sy = 1
    hill: np.ndarray
    speed: np.ndarray
    late: np.ndarray


@cache
def table():
    flow, head, hill, speed = [], [], [], []
    for i, layers in enumerate(hills()):
        s = Section(ground(layers, *MESH))
        for v in SPEEDS:
            parts = [respond(s, v, *when) for when in ((0, 1), (1, LAG))]
            flow.append([q for q, _ in parts])
            head.append([heads(s, h) for _, h in parts])
            hill.append(i)
            speed.append(v)
    flow, head = np.array(flow), np.array(head)
    n = len(hill)
    d = LATE[:, None, None]
    return Table(((1 - d) * flow[None, :, 0] + d * flow[None, :, 1]).reshape(-1, len(TIMES)),
                 ((1 - d[..., None]) * head[None, :, 0] + d[..., None] * head[None, :, 1]).reshape(-1, len(TIMES), len(AT)),
                 np.tile(hill, len(LATE)), np.tile(speed, len(LATE)), np.repeat(LATE, n))


class Kept(NamedTuple):
    n: np.ndarray      # which candidates
    f: tuple           # least and most share, from the flow
    g: tuple           # least and most f / Sy
    u: tuple           # least and most 1 / Sy


def _between(unit, seen, off):
    """Least and most multiplier that keeps unit * m within `off` of what was seen, all readings together."""
    return ((seen - off) / unit).max(axis=1), ((seen + off) / unit).min(axis=1)


def keep(flow, head10=None, head60=None, f=None, late=True, extra=(), tight=1.):
    """Candidates that agree with the readings. `flow`: mm on READ; `head10`, `head60`: cm on READ. `f`: the share, where known.
    `extra`: more knowledge, by name: flow30 (mm), yield (Sy, off by .02), speed (K, off by 30 %), share (f, off by .1)."""
    t = table()
    extra = dict(extra)
    n = np.arange(len(t.hill)) if late else np.flatnonzero(t.late == 0)
    lo, hi = _between(RAIN_1 * t.flow[n, :4], flow, FLOW_MM * tight)
    if "flow30" in extra:
        a, b = _between(RAIN_1 * t.flow[n, 4:5], np.array([extra["flow30"]]), FLOW_MM * tight)
        lo, hi = np.maximum(lo, a), np.minimum(hi, b)
    share = (f, f) if f is not None else SHARES
    if "share" in extra:
        share = max(share[0], extra["share"] - .1), min(share[1], extra["share"] + .1)
    lo, hi = np.maximum(lo, share[0]), np.minimum(hi, share[1])
    ok = lo <= hi
    n, lo, hi = n[ok], lo[ok], hi[ok]
    ul, uh = np.full(len(n), 1 / YIELDS[1]), np.full(len(n), 1 / YIELDS[0])
    if "yield" in extra:
        ul, uh = np.maximum(ul, 1 / (extra["yield"] + .02)), np.minimum(uh, 1 / max(extra["yield"] - .02, .01))
    if "speed" in extra:
        ul, uh = np.maximum(ul, t.speed[n] / (extra["speed"] * 1.3)), np.minimum(uh, t.speed[n] / (extra["speed"] * .7))
    gl, gh = lo * ul, hi * uh
    for w, seen in ((0, head10), (1, head60)):
        if seen is not None:
            a, b = _between(RAIN_1 * t.head[n, :4, w], seen, HEAD_CM * tight)
            gl, gh = np.maximum(gl, a), np.minimum(gh, b)
    ok = (gl <= gh) & (ul <= uh)
    return Kept(n[ok], (lo[ok], hi[ok]), (gl[ok], gh[ok]), (ul[ok], uh[ok]))


def first(k):
    """Least and most head at 75 m on day 30, by candidate."""
    unit = RAIN_1 * table().head[k.n, 4, 2]
    return k.g[0] * unit, k.g[1] * unit


def second(k, change=False, seen=None, points=9):
    """The same on day 35, five days after the second rain began. `change`: its share may be any other; `seen`: head at 60 m on day 32."""
    t = table()
    old, new = RAIN_1 * t.head[k.n, 6, 2], RAIN_2 * t.head[k.n, 1, 2]
    if not change:
        lo, hi = k.g[0].copy(), k.g[1].copy()
        if seen is not None:
            a, b = _between((RAIN_1 * t.head[k.n, 5, 1] + RAIN_2 * t.head[k.n, 0, 1])[:, None], np.array([seen]), HEAD_CM)
            lo, hi = np.maximum(lo, a), np.minimum(hi, b)
        ok = lo <= hi
        return (lo * (old + new))[ok], (hi * (old + new))[ok]
    g = k.g[0] + np.linspace(0, 1, points)[:, None] * (k.g[1] - k.g[0])  # w, the second rain's f / Sy, is bounded for each g
    lo, hi = SHARES[0] * np.maximum(k.u[0], g / k.f[1]), SHARES[1] * np.minimum(k.u[1], g / k.f[0])
    if seen is not None:
        a, b = RAIN_1 * t.head[k.n, 5, 1], RAIN_2 * t.head[k.n, 0, 1]
        lo, hi = np.maximum(lo, (seen - HEAD_CM - g * a) / b), np.minimum(hi, (seen + HEAD_CM - g * a) / b)
    ok = lo <= hi
    return (g * old + lo * new)[ok], (g * old + hi * new)[ok]
