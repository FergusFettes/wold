"""A plain walker on real ground, for checking the choke point tool. The tool itself knows nothing of walkers."""

import numpy as np
from rivers_data import network

from wold import gates
from wold.grid import Grid, block_mean, blocks
from wold.sources.ground import SUPERFICIAL, bgs625k, os_vmd_natural
from wold.sources.terrain import os_terrain50

# What a walking person pays for height and steepness, in metres of level walking, there and back averaged. From five numbers in the abstract of Minetti and
# others 2002 (J Appl Physiol 93:1039), J/kg/m: 1.64 on the level, 17.33 at +0.45, 3.46 at -0.45, 0.81 at -0.10, and paths cheapest at 0.20 to 0.30 (taken as
# 0.25). Up is 1 + 16.3 s + 16 s^2 and down 1 - 7.3 s + 22.7 s^2 for a slope s. Naismith's rule is 4.2 and 0, a red deer about 4.1 and unknown.
CLIMB, STEEP = 4.5, 19.4
# Soule and Goldman 1972, as listed by Herzog 2014 (Internet Archaeology 36, table 3): light brush 1.2, swampy bog 1.8. Heather is taken as light brush, and
# all peat mapped at 1:625,000 as bog.
OPEN, BOG = 1.2, 1.8
WADE_M, WADE_M2S = 0.6, 0.5  # deepest water, and depth times speed, that can be waded (landsim priors/rivers.yaml)
WADE_COST = 100.0  # metres of walking one wade costs. Assumed
SPACING = 5000.0
BOX = (270_000, 780_000, 310_000, 820_000)  # Strathspey and the Cairngorms: one large river, high passes, few lakes


_land = {}


def land(raw, box):
    """Height, mapped open water and peat at 50 m, read once a box."""
    if box not in _land:
        fine = Grid("EPSG:27700", 50.0, *box)
        water = os_vmd_natural(raw, fine)
        _land[box] = os_terrain50(raw, fine), np.any([v for k, v in water.items() if k in ("inland", "tidal")], axis=0), bgs625k(raw, fine)["superficial_class"] == SUPERFICIAL.index("peat")
    return _land[box]


def ground(raw, box, res: float, month: int = 0, rough: bool = True, wade=(WADE_M, WADE_M2S)):
    """Cost per metre and height of each pixel of `res` m, for a month (0 is January). Made at 50 m, then gathered."""
    n, f = network(), round(res / 50)
    fine = Grid("EPSG:27700", 50.0, *box)
    z, lake, peat = land(raw, box)
    river, deep = np.zeros(fine.shape, bool), np.zeros(fine.shape, bool)
    on = (n.x > box[0]) & (n.x < box[2]) & (n.y > box[1]) & (n.y < box[3])
    r, c = ((box[3] - n.y[on]) // 50).astype(int), ((n.x[on] - box[0]) // 50).astype(int)
    d, v = n.depth(at="riffle")[on, month], n.speed(at="riffle")[on, month]  # people and beasts cross at the shallows
    river[r, c], deep[r, c] = True, (d > wade[0]) | (d * v > wade[1])
    shut = deep | (lake & ~river)
    if f > 1:  # a cell holding any uncrossable water is crossed only where a river in it can be waded across its whole width
        shut, river = blocks(shut, f).any(-1), blocks(river, f).any(-1)
        z, peat = block_mean(z, f), block_mean(peat.astype(float), f)
    going = 1 + (BOG / OPEN - 1) * peat if rough else 1.0
    return np.where(shut, np.inf, going + river * WADE_COST / res), z


def lowest(cost, z, res):
    """One place per whole square of SPACING, its lowest open pixel: nobody starts from a hilltop."""
    n, w = int(SPACING / res), cost.shape[1]
    out = []
    for r in range(0, cost.shape[0] - n + 1, n):
        for c in range(0, w - n + 1, n):
            k = np.where(np.isfinite(cost[r:r + n, c:c + n]), z[r:r + n, c:c + n], np.inf)
            i, j = np.unravel_index(k.argmin(), k.shape)
            if np.isfinite(k[i, j]):
                out.append((r + i) * w + c + j)
    return np.array(out, np.int32)


def top20(raw, box, res, month=0, core=None, shares=()):
    """The top 20 gates, and for each its costliest spot, its named point and its stretch, in metres on the national grid."""
    cost, z = ground(raw, box, res, month)
    p = gates.starts(cost, res, (box[0], box[3]), SPACING)
    inside = None
    if core is not None:
        y, x = box[3] - (np.arange(z.shape[0]) + 0.5) * res, box[0] + (np.arange(z.shape[1]) + 0.5) * res
        inside = (y > core[1])[:, None] & (y < core[3])[:, None] & (x > core[0]) & (x < core[2])
    g = gates.gates(cost, res, p, top=20, z=z, climb=CLIMB, steep=STEEP, directions=32, within=inside, shares=shares)
    where = lambda rc: np.c_[box[0] + (rc[:, 1] + 0.5) * res, box[3] - (rc[:, 0] + 0.5) * res]  # noqa: E731
    return {"gates": g, "spot": where(np.array([(k.row, k.col) for k in g])), "point": where(np.array([k.point for k in g])), "stretch": [where(k.stretch) for k in g],
            "others": {s: [where(k.others[s]) for k in g] for s in shares}}


def _pairs(d, most):
    """Pairs with no partner twice, nearest first."""
    out, d = [], d.copy()
    while d.size and d.min() <= most:
        i, j = np.unravel_index(d.argmin(), d.shape)
        out.append((i, j))
        d[i], d[:, j] = np.inf, np.inf
    return out


def overlap(a, b, within: float = 250.0) -> float:
    """Share of the shorter stretch that lies along the other."""
    from scipy.spatial import cKDTree

    long = lambda s: np.hypot(*np.ptp(s, 0))  # noqa: E731
    a, b = sorted((a, b), key=long)
    return float((cKDTree(b).query(a)[0] <= within).mean())


def same_stretch(a: dict, b: dict, half: float = 0.5) -> tuple[int, float]:
    """How many gates of `a` have one of their own in `b` along the same stretch, by `half` or more, and how far apart the named points of
    those lie, m, middle one."""
    d = np.array([[1 - overlap(s, t) for t in b["stretch"]] for s in a["stretch"]])
    p = _pairs(d, 1 - half)
    away = [np.hypot(*(a["point"][i] - b["point"][j])) for i, j in p]
    return len(p), float(np.median(away)) if away else float("nan")


def by_luck(a: dict, box, tries: int = 50) -> float:
    """same_stretch for gates of the same shapes put down anywhere in the box."""
    rng, n = np.random.default_rng(0), []
    lo, hi = np.array(box[:2]), np.array(box[2:])
    for _ in range(tries):
        moved = []
        for s in a["stretch"]:
            size = np.ptp(s, 0)
            moved.append(s - s.min(0) + lo + rng.random(2) * np.maximum(hi - lo - size, 1))
        n.append(same_stretch({"stretch": moved, "point": a["point"]}, a)[0])
    return float(np.mean(n))


def shared(a, b, within: float = 250.0) -> int:
    """How many of the spots `a` have a partner of their own in `b`: the first rule, gates as points."""
    return len(_pairs(np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)), within))
