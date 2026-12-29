"""The hills a fit may choose from, and what each would show. Knows nothing of any hidden hill."""
from functools import cache

import numpy as np
from section import LONG, Section, Tight, ground

DAYS = [2, 5, 10, 20]  # water to the stream and the well are read on these
LATE, POINT = 30, 75.  # the unseen reading: day, m from the stream
FLOW_MM, HEAD_CM = .25, 1.
WELLS = np.arange(10., 100, 10)
SPEEDS = np.geomspace(10, 200, 61)  # K / Sy, m a day
YIELDS = np.arange(.05, .2501, .01)
MESH = 100, 20


def hills():
    out = [()]
    for top in (1., 2., 3.):
        for times in (30, 100, 1000):
            out.append((Tight(top, .5, times),))
            out += [(Tight(top, .5, times, ((c - w / 2, c + w / 2),)),) for c in range(10, 91, 10) for w in (4, 10, 20)]
    return out


def seen(section, speed, times=(*DAYS, LATE)):
    """Flow so far, mm over the hill; head at the top and 4.4 m down, cm for a yield of 1. Head goes as 1 / Sy, flow by K / Sy alone."""
    h, q = section.run(speed, 1., times)
    return q * 1000 / LONG, h * 100, section.below(h, 4.4) * 100


def at(section, head, x):
    return np.array([np.interp(x, section.x, h) for h in head])


@cache
def table():
    """For every hill and speed: flow (n, days), shallow and deep heads at WELLS (n, days, wells), and the unseen head (n)."""
    flow, top, deep, late, which = [], [], [], [], []
    for i, layers in enumerate(hills()):
        s = Section(ground(layers, *MESH))
        for v in SPEEDS:
            q, h, d = seen(s, v)
            flow.append(q[:-1])
            top.append(at(s, h[:-1], WELLS))
            deep.append(at(s, d[:-1], WELLS))
            late.append(at(s, h[-1:], POINT)[0])
            which.append((i, v))
    return tuple(np.array(a) for a in (flow, top, deep, late, which))
