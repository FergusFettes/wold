"""3.15 Rivers run the way the map says: the length of OS Open Rivers that wold's network runs against the map's arrow (experiments/river_arrows.yaml)."""

import geopandas as gpd
import numba as nb
import numpy as np
import shapely
from rivers_data import NETWORK
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

from wold.rivers import Network
from wold.sources import Raw
from wold.sources.ground import RIVERS, RIVERS_URL

CHECK = dict(
    id="3.15", mark="under 0.5 % of length against the arrow where the mean flow is over 10 m3/s, and under 0.5 % of all, leaving out arrows that lead nowhere", data=["os_open_rivers", "checks/data/network.txt"],
    licence="Open Government Licence v3 (Ordnance Survey Open Rivers, Terrain 50)", kind="open", levels=["full"], minutes=1,
    expected="passes once rivers are routed by the arrows: under 0.3 % in every class",
)
FLOWS = (0, 0.1, 1, 10, np.inf)


@nb.njit
def _steps(down):
    out = np.zeros(down.size, np.int32)
    for i in range(down.size - 1, -1, -1):
        if down[i] >= 0:
            out[i] = out[down[i]] + 1
    return out


@nb.njit
def _leads(a, b, down, x, y, steps):
    """Whether the river from each `a` passes within two pixels of `b`."""
    out = np.zeros(a.size, np.bool_)
    for m in range(a.size):
        i, j = a[m], b[m]
        k = steps[i] - steps[j]
        if 0 < k < 2000:
            for _ in range(k):
                i = down[i]
            out[m] = abs(x[i] - x[j]) <= 100 and abs(y[i] - y[j]) <= 100
    return out


def leads_on(g, line, net: Network) -> np.ndarray:
    """Whether the arrows after each link lead to the sea. An end is at the sea within 3 km of a mouth of the network, 15 km if tidal, so a false mouth of
    ours is not excused; an end within 500 m of another river goes on to it, so neither is a break in the map that ours should have closed."""
    back = (g.flow_direction != "in direction").to_numpy()
    s, e = g.start_node.to_numpy(), g.end_node.to_numpy()
    _, node = np.unique(np.r_[np.where(back, e, s), np.where(back, s, e)], return_inverse=True)
    a, b, n = node[: len(s)], node[len(s) :], node.max() + 1
    at = np.zeros((n, 2))
    at[b] = np.where(back[:, None], *(shapely.get_coordinates(shapely.get_point(line, k)) for k in (0, -1)))
    end = np.setdiff1d(b, a)
    mouth = np.asarray(net.down) < 0
    far, _ = cKDTree(np.stack([net.x, net.y], 1)[mouth]).query(at[end])
    sea = end[(far < 3000) | ((far < 15000) & np.isin(end, b[g.form == "tidalRiver"]))]
    i, k = shapely.STRtree(line).query(shapely.points(at[end]), predicate="dwithin", distance=500)
    to, frm = np.r_[b, b[k], np.full(len(sea), n)], np.r_[a, end[i], sea]
    up = breadth_first_order(coo_matrix((np.ones(len(to)), (to, frm)), shape=(n + 1, n + 1)).tocsr(), n, return_predecessors=False)
    return np.isin(b, up)


def against(net: Network, raw: Raw):
    """Of the links over 300 m that lie on the network: length in km, mean flow, whether they run with the arrow or against it, name, place, and whether the
    arrow leads to the sea."""
    path = raw.fetch_url("os_open_rivers", RIVERS, RIVERS_URL).resolve()
    g = gpd.read_file(f"/vsizip/{path}/Data/oprvrs_gb.gpkg", layer="watercourse_link", columns=["flow_direction", "form", "watercourse_name", "start_node", "end_node"])
    on = leads_on(g, shapely.force_2d(g.geometry.values), net)
    use = (g.flow_direction == "in direction") & (g.form != "canal") & (g.geometry.length > 300)
    g, leads = g[use], on[use]
    x, y = (np.asarray(v, float) for v in (net.x, net.y))
    tree, line = cKDTree(np.stack([x, y], 1)), shapely.force_2d(g.geometry.values)
    p = [shapely.get_coordinates(shapely.line_interpolate_point(line, f, normalized=True)) for f in (0.2, 0.8)]
    (far, a), (near, b) = (tree.query(q) for q in p)
    on = (far < 75) & (near < 75) & (a != b)
    a, b, steps = a[on], b[on], _steps(net.down)
    ways = [_leads(*ends, net.down, x, y, steps) for ends in ((a, b), (b, a))]
    return shapely.length(line)[on] / 1000, np.asarray(net.mean)[b], *ways, g.watercourse_name.fillna("unnamed").to_numpy()[on], p[0][on], leads[on]


def run(level, data):
    km, flow, right, wrong, name, at, leads = against(Network.load(NETWORK), Raw.default(download=False))
    parts = {"km": float(km.sum()), "with_the_arrow": float(km[right].sum() / km.sum())}
    for lo, hi in zip(FLOWS, FLOWS[1:], strict=False):
        m = (flow >= lo) & (flow < hi)
        parts[f"against_over_{lo}_m3s"] = float(km[m & wrong].sum() / km[m].sum())
    parts["against_of_all_arrows"] = float(km[wrong].sum() / km.sum())
    wrong = wrong & leads
    worst = np.argsort(-np.where(wrong & (flow >= 1), km, 0))[:5]
    value = float(km[wrong].sum() / km[leads].sum())
    return dict(value=value, unit="share of mapped river length that runs against an arrow that leads to the sea", n=len(km), passed=max(value, parts["against_over_10_m3s"]) < 0.005,
                parts=parts, note="; ".join(f"{name[k]} {km[k]:.1f} km at {at[k, 0]:.0f},{at[k, 1]:.0f}" for k in worst))
