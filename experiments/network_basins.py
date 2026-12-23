"""Land that reaches the sea by another mouth on a new national network than on an old one (river_arrows.yaml).

uv run python experiments/network_basins.py OLD NEW     some seconds; pieces over 15 km2 that rise over 8 m, the largest first"""

import sys
import numpy as np
import shapely
from wold.rivers import Network
from wold.sources import Raw, ground as G
from pyogrio import read_dataframe

a, b = (Network.load(p) for p in sys.argv[1:3])


def own(n):
    o = n.area_km2.astype(float).copy()
    d = n.down
    k = np.flatnonzero(d >= 0)
    np.subtract.at(o, d[k], n.area_km2[k].astype(float))
    return o


import numba


@numba.njit
def end(down):
    e = np.arange(down.size)
    for i in range(down.size - 1, -1, -1):
        if down[i] >= 0:
            e[i] = e[down[i]]
    return e


oa = np.maximum(own(a), 0)
ea, eb = end(a.down), end(b.down)
_, i, j = np.intersect1d(a.cell, b.cell, return_indices=True)
x, y, X, Y = a.x, a.y, b.x, b.y
m, n = ea[i], eb[j]
far = np.hypot(x[m] - X[n], y[m] - Y[n]) >= 6000
i, m, n = i[far], m[far], n[far]
key, inv = np.unique(np.stack([m, n], 1), axis=0, return_inverse=True)
inv = inv.ravel()
w = np.bincount(inv, oa[i])
cx = np.bincount(inv, oa[i] * x[i]) / np.maximum(w, 1e-9)
cy = np.bincount(inv, oa[i] * y[i]) / np.maximum(w, 1e-9)
top = np.zeros(len(key))
np.maximum.at(top, inv, a.floor[i])
rows = [k for k in np.argsort(-w) if w[k] >= 15 and top[k] > 8]
p = (
    Raw.default(download=False)
    .fetch_url("os_open_rivers", G.RIVERS, G.RIVERS_URL)
    .resolve()
)
g = read_dataframe(
    f"/vsizip/{p}/Data/oprvrs_gb.gpkg",
    layer="watercourse_link",
    columns=["watercourse_name"],
).dropna()
T = shapely.STRtree(g.geometry.values)
nm = g.watercourse_name.to_numpy()
near = lambda X, Y: nm[T.nearest(shapely.Point(X, Y))]  # noqa: E731
print(len(rows), "pieces of land over 15 km2 that change mouth, reaching over 8 m")
for k in rows[:75]:
    m, n = key[k]
    print(
        f"{w[k]:6.0f} km2 round {near(cx[k], cy[k])[:24]:24} {cx[k]:.0f},{cy[k]:.0f} top {top[k]:.0f} m  from {near(x[m], y[m])[:20]:20} {x[m]:.0f},{y[m]:.0f} to {near(X[n], Y[n])[:20]:20} {X[n]:.0f},{Y[n]:.0f} {'(new ends inland)' if b.floor[n] > 3 else ''}"
    )
