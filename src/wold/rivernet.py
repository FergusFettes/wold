"""Which square of the national map each square's stream runs into, read off the river lines, and the order to work them in, hills first."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from .grid import YEAR_S
from .rivers import flood_days

PASSES = 2.0  # prior: a square whose largest stream drains so many times the land the net gives it is one that the net misses
FLOOD_KM2 = 10.0  # prior: the least basin whose flood days are told; the least gauge behind the rule drains 10.5 km2 (checks/data/flood_basins.csv)
KNOWN = 0.9  # prior: the least share of a basin whose ground must be on the map
PIXEL_M, ACROSS, NORTH = 50, 13_200, 1_230_000  # the lines' grid (rivers.BRITAIN)


@dataclass
class Net:
    """`down`: the square each square's water goes to, -1 for the sea or off the map. `order` and `ends`: squares in lots, none in a lot fed by another of
    it, a lot ending at each of `ends`. `enters`: water that comes by river from outside, mm a month over a square's km2 in the average year, (squares, 12). `passes`: squares that a river goes
    through on a way the net does not show, which so get none of its water."""

    down: np.ndarray
    order: np.ndarray
    ends: np.ndarray
    enters: np.ndarray
    passes: np.ndarray | None = None


def lots(down) -> tuple[np.ndarray, np.ndarray]:
    """Squares ordered so that all that feeds a square is in an earlier lot, and where the lots end."""
    left = np.bincount(down[down >= 0], minlength=len(down))
    now, order, ends = np.flatnonzero(left == 0), [], []
    while len(now):
        order.append(now)
        ends.append(len(now))
        to = down[now]
        to, n = np.unique(to[to >= 0], return_counts=True)
        left[to] -= n
        now = to[left[to] == 0]
    if sum(ends) != len(down):
        raise ValueError(f"{len(down) - sum(ends)} squares drain in a ring")
    return np.concatenate(order), np.cumsum(ends)


def feeders(net: Net) -> tuple[np.ndarray, np.ndarray]:
    """The squares whose water comes straight to each: those of square j are at `starts[j]` to `starts[j + 1]`, always in one order."""
    fed = net.order[net.down[net.order] >= 0]
    return fed[np.argsort(net.down[fed], kind="stable")], np.r_[0, np.cumsum(np.bincount(net.down[fed], minlength=len(net.down)))]


def pieces(net: Net, n: int) -> list[list[np.ndarray]]:
    """Two rounds of work that can go side by side within a round: first about `n` pieces of whole rivers and side streams, none much larger than the rest,
    then what is left of each long river, its main stem. Squares of a piece come after all that feed them."""
    down, size = net.down, np.ones(len(net.down), int)
    for j in net.order:
        if down[j] >= 0:
            size[down[j]] += size[j]
    small, top = size <= max(len(down) // n, 1), np.arange(len(down))
    for j in net.order[::-1]:
        if down[j] >= 0 and small[down[j]] == small[j]:
            top[j] = top[down[j]]
    rounds = []
    for these in (net.order[small[net.order]], net.order[~small[net.order]]):
        heads, count = np.unique(top[these], return_counts=True)
        of, full = np.zeros(len(down), int), [(0, i) for i in range(min(n, len(heads)))]
        for k in np.argsort(-count, kind="stable"):
            held, i = heappop(full)
            of[heads[k]] = i
            heappush(full, (held + int(count[k]), i))
        mine = of[top[these]]
        rounds.append([these[mine == i] for i in range(len(full))])
    return rounds


def _beside(rows, columns, height, at, wide, to, dry) -> None:
    """Send squares without a stream (`dry`) to the lowest square around them, or from a hollow to the nearest with a stream. By the sea they keep to themselves."""
    n = len(rows)
    around = np.stack([at[np.clip(rows + i, 0, len(at) // wide - 1) * wide + np.clip(columns + j, 0, wide - 1)] for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j], 1)
    high = np.where(around >= 0, height[around], np.inf)
    low = around[np.arange(n), high.argmin(1)]
    falls = dry & (high.min(1) < height)
    to[falls] = low[falls]
    hollow = np.flatnonzero(dry & ~falls & (around >= 0).all(1))
    if len(hollow) and (~dry).any():
        wet = np.flatnonzero(~dry)
        to[hollow] = wet[cKDTree(np.c_[rows, columns][wet]).query(np.c_[rows, columns][hollow])[1]]


def net(lines, rows, columns, height) -> Net:
    """The net of the squares at `rows` and `columns` of the national map, `height` m. A square drains by its largest stream, past squares that are not among these."""
    cell, down, area = (lines[k] for k in ("cell", "down", "area_km2"))
    rows, columns, per = np.asarray(rows), np.asarray(columns), 1000 // PIXEL_M
    wide = ACROSS // per
    square = (cell // ACROSS // per) * wide + cell % ACROSS // per
    at = np.full(NORTH // 1000 * wide, -1)
    at[rows * wide + columns] = np.arange(len(rows))
    mine = at[square]
    by = np.lexsort((area, mine))
    mouth = by[np.flatnonzero(np.r_[np.diff(mine[by]) > 0, True])]
    mouth = mouth[mine[mouth] >= 0]
    to, here, step = np.full(len(rows), -1), mine[mouth], down[mouth]
    comes = np.where((down >= 0) & (mine < 0) & (mine[down] >= 0), 1.0, 0.0)[:, None] * lines["flow"]  # what crosses into these squares
    while (going := step >= 0).any():
        there = going & (mine[step] >= 0) & (mine[step] != here)
        to[here[there]] = mine[step[there]]
        step = np.where(going & ~there, down[step], -1)
    leaves = np.flatnonzero((down >= 0) & (mine >= 0) & (mine[down] < 0))
    step = down[leaves]
    while len(leaves):  # less what had left them higher up
        back = (down[step] >= 0) & (mine[down[step]] >= 0)
        np.subtract.at(comes, step[back], lines["flow"][leaves[back]])
        on = ~back & (down[step] >= 0)
        leaves, step = leaves[on], down[step[on]]
    enters = np.zeros((len(rows), 12))
    p = np.flatnonzero((comes > 0).any(1))
    np.add.at(enters, mine[down[p]], np.maximum(comes[p], 0) * (YEAR_S / 12 / 1000))
    dry = np.ones(len(rows), bool)
    dry[here] = False
    _beside(rows, columns, np.asarray(height, float), at, wide, to, dry)
    order, ends = lots(to)
    fed, most = np.ones(len(rows)), np.zeros(len(rows))
    np.add.at(fed, mine[down[p]], np.maximum(comes[p], 0).mean(1) / np.maximum(lines["flow"][p].mean(1), 1e-9) * area[p])
    for first, last in zip(np.r_[0, ends[:-1]], ends, strict=True):
        s = order[first:last][to[order[first:last]] >= 0]
        np.add.at(fed, to[s], fed[s])
    np.maximum.at(most, mine[mine >= 0], area[mine >= 0])
    return Net(to, order, ends, enters, most > PASSES * fed + 1)


@nb.njit(cache=True)
def _down_all(down, own):
    """Add each pixel's `own`, (pixels, kinds), to all below it, in place. Every pixel comes before the one it runs to."""
    for i in range(len(down)):
        if down[i] >= 0:
            own[down[i]] += own[i]


def square_floods(lines, rows, columns, bare, plain) -> np.ndarray:
    """Days a year that the largest river in each square stands over its natural bank (rivers.flood_days), from the ground of its whole basin. `rows` and `columns` count
    squares of the national map. `bare` and `plain` are that whole map, a value a square: bare chalk or not, and the share of floodplain; nan where the ground is not known.
    nan for a square without a river of FLOOD_KM2, or whose basin lies for more than 1 - KNOWN off the map."""
    cell, down, area = lines["cell"], lines["down"], lines["area_km2"].astype(float)
    if not np.all((down < 0) | (down > np.arange(len(down)))):
        raise ValueError("the river lines are out of order: each pixel must come before the one it runs to")
    per, wide = 1000 // PIXEL_M, ACROSS // (1000 // PIXEL_M)
    r, c = cell // ACROSS // per, cell % ACROSS // per
    above = np.zeros(len(cell))
    np.add.at(above, down[down >= 0], area[down >= 0])
    own = np.maximum(area - above, 0.0)
    ny, nx = bare.shape
    on = (r < ny) & (c < nx)
    chalk, low = (np.where(on, v[np.minimum(r, ny - 1), np.minimum(c, nx - 1)], np.nan) for v in (bare, plain))
    known = np.isfinite(chalk) & np.isfinite(low)
    of = np.stack([own, own * known, own * np.where(known, chalk, 0.0), own * np.where(known, low, 0.0)], 1)
    _down_all(down, of)
    at = np.full(NORTH // 1000 * wide, -1)
    at[np.asarray(rows) * wide + np.asarray(columns)] = np.arange(len(rows))
    mine = at[r * wide + c]
    by = np.lexsort((area, mine))
    mouth = by[np.flatnonzero(np.r_[np.diff(mine[by]) > 0, True])]
    flow = lines["flow"][mouth].mean(1)
    mouth, flow = (v[(mine[mouth] >= 0) & (area[mouth] >= FLOOD_KM2) & (of[mouth, 1] >= KNOWN * of[mouth, 0]) & (flow > 0)] for v in (mouth, flow))
    out = np.full(len(rows), np.nan)
    _, ground, chalk, low = of[mouth].T
    out[mine[mouth]] = flood_days(np.clip(chalk / ground, 0, 1), flow * YEAR_S / (area[mouth] * 1000), np.clip(low / ground, 0, 1))["days"]
    return out
