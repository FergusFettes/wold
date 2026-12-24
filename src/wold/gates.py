"""Choke points: where the cheapest ways across a piece of land squeeze together, and what it costs when one is shut.

It knows nothing of who moves. The mover hands in `cost`, per metre, of crossing each pixel (inf: cannot), heights with what a metre
of climb or descent adds and what steepness adds (the mean of there and back, so a way costs the same both ways), and where ways start and end. Ways are the cheapest paths between many places on or beyond the edge and inside, not one route, so a gate is a place most ways share.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numba as nb
import numpy as np

PARAMS = {
    "spacing_m": (2000.0, "prior: one start place per square this wide"),
    "gate_m": (500.0, "prior: gates closer than this are one, and shutting a gate shuts this far around it, half each way"),
    "stretch": (0.8, "prior: a gate's stretch is the ground that this share of its ways pass one after the other"),
    "pass_m": (20.0, "prior: a stretch whose highest ground stands this far over both its ends is a pass"),
    "same_ways": (0.5, "prior: two gates are one if this share of the ways through either pass both"),
}
P = {k: v[0] for k, v in PARAMS.items()}
# In this order ties are settled, here and in sources.ground: one table for both would move rivers.
STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def gait(climb: float = 0.0, steep: float = 0.0, directions: int = 16) -> tuple[float, float, np.ndarray]:
    """How the mover walks. A step of length d over a rise h costs `climb` h + `steep` h^2 / d on top of the ground. With 8 `directions` a way
    is up to 8 % too long and bends to the grid; with 16 it is 2.7 %, with 32 it is 1.3 %."""
    if directions not in (8, 16, 32):
        raise ValueError("directions must be 8, 16 or 32")
    longer = {8: (), 16: ((1, 2),), 32: ((1, 2), (1, 3), (2, 3))}[directions]
    steps = list(STEPS) + [(i * a, j * b) for m in longer for a, b in (m, m[::-1]) for i in (-1, 1) for j in (-1, 1)]
    return float(climb), float(steep), np.array(steps, np.int64)


@nb.njit(cache=True)
def _step(c, h, nx, res, r, q, dr, dc, climb, steep):
    """Cost of one step from (r, q), felt along its line; inf if anything it passes is shut. Between two pixels it pays for the dearer, or a
    slanting river would be waded for half."""
    n = max(abs(dr), abs(dc))
    d = np.sqrt(dr * dr + dc * dc) * res / n
    here, high, total = c[r * nx + q], h[r * nx + q], 0.0
    for k in range(1, n + 1):
        y, x = dr * k / n, dc * k / n
        r0, q0, r1, q1 = r + int(np.floor(y)), q + int(np.floor(x)), r + int(np.ceil(y)), q + int(np.ceil(x))
        f = (y - np.floor(y)) + (x - np.floor(x))  # a line leaves the pixel centres along one axis only
        a, b = c[r0 * nx + q0], c[r1 * nx + q1]
        if not (np.isfinite(a) and np.isfinite(b)):
            return np.inf
        there, top = max(a, b), (1 - f) * h[r0 * nx + q0] + f * h[r1 * nx + q1]
        middle = 0.5 * (here + there)
        if n == 1 and dr and dc:  # between two corners: both must be open, and a thin river that runs through both is not slipped across
            a, b = c[r * nx + q + dc], c[(r + dr) * nx + q]
            if not (np.isfinite(a) and np.isfinite(b)):
                return np.inf
            middle = max(middle, min(a, b))
        total += d * (0.25 * here + 0.5 * middle + 0.25 * there) + climb * abs(top - high) + steep * (top - high) ** 2 / d
        here, high = there, top
    return total


@nb.njit(cache=True)
def _between(v, w, nx):
    """The pixel a long step passes nearest its middle, or -1."""
    dr, dc = w // nx - v // nx, w % nx - v % nx
    if max(abs(dr), abs(dc)) < 2:
        return -1, -1
    a = (v // nx + int(np.round(dr / 3))) * nx + v % nx + int(np.round(dc / 3))
    b = (v // nx + int(np.round(2 * dr / 3))) * nx + v % nx + int(np.round(2 * dc / 3))
    return a, (-1 if a == b else b)


@nb.njit(cache=True)
def _sift_up(key, node, i):
    while i > 0:
        p = (i - 1) >> 1
        if key[p] <= key[i]:
            break
        key[p], key[i] = key[i], key[p]
        node[p], node[i] = node[i], node[p]
        i = p


@nb.njit(cache=True)
def _pop(key, node, n):
    k, v = key[0], node[0]
    n -= 1
    key[0], node[0] = key[n], node[n]
    i = 0
    while True:
        c = 2 * i + 1
        if c >= n:
            break
        if c + 1 < n and key[c + 1] < key[c]:
            c += 1
        if key[i] <= key[c]:
            break
        key[c], key[i] = key[i], key[c]
        node[c], node[i] = node[i], node[c]
        i = c
    return k, v, n


@nb.njit(cache=True)
def spread(cost: np.ndarray, res: float, start: int, z: np.ndarray, gait: tuple, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cheapest cost from pixel `start` to every pixel; the pixel each was reached from; and the order reached. Stops once all
    pixels in `wanted` are reached, if any are given. `gait` is what gait() gives."""
    climb, steep, steps = gait
    ny, nx = cost.shape
    c = cost.ravel()
    h = z.ravel()
    left, want = wanted.size, np.zeros(c.size if wanted.size else 1, np.bool_)
    for w in wanted:
        want[w] = True
    far, back = np.full(c.size, np.inf), np.full(c.size, -1, np.int32)
    order, m = np.empty(c.size, np.int32), 0
    done = np.zeros(c.size, np.bool_)
    key, node = np.empty(1024), np.empty(1024, np.int32)
    if not np.isfinite(c[start]):
        return far, back, order[:0]
    far[start], key[0], node[0], n = 0.0, 0.0, start, 1
    while n:
        k, v, n = _pop(key, node, n)
        if done[v]:
            continue
        done[v] = True
        order[m] = v
        m += 1
        if want.size > 1 and want[v]:
            left -= 1
            if left == 0:
                break
        r, q = v // nx, v % nx
        for s in range(len(steps)):
            dr, dc = steps[s, 0], steps[s, 1]
            rr, cc = r + dr, q + dc
            if rr < 0 or cc < 0 or rr >= ny or cc >= nx:
                continue
            w = rr * nx + cc
            if done[w] or not np.isfinite(c[w]):
                continue
            d = k + _step(c, h, nx, res, r, q, dr, dc, climb, steep)
            if d < far[w]:
                far[w], back[w] = d, v
                if n == key.size:
                    key, node = np.append(key, np.empty(n)), np.append(node, np.empty(n, np.int32))
                key[n], node[n] = d, w
                _sift_up(key, node, n)
                n += 1
    return far, back, order[:m]


@nb.njit(cache=True, parallel=True)
def _costs(cost, res, z, gait, sources, at, stop):
    """Cost from each of `sources` to each pixel of `at`; `stop` ends each search once all of `at` are reached."""
    out = np.empty((sources.size, at.size))
    for i in nb.prange(sources.size):
        out[i] = spread(cost, res, sources[i], z, gait, at if stop else at[:0])[0][at]
    return out


@nb.njit(cache=True)
def _ways(cost, res, z, gait, places, weight, near):
    """Ways that pass each pixel, not counting a way within `near` pixels of its own ends, where every way is bunched. Every pair of
    places is one way, weighted by `weight` of both."""
    nx = cost.shape[1]
    out = np.zeros(cost.size)
    for i in range(places.size):
        far, back, order = spread(cost, res, places[i], z, gait, places[:0])
        load = np.zeros(cost.size)
        for j in range(places.size):
            if j != i and np.isfinite(far[places[j]]):
                v, r, c = places[j], places[j] // nx, places[j] % nx
                while v >= 0 and (v // nx - r) ** 2 + (v % nx - c) ** 2 <= near**2:
                    v = back[v]
                if v >= 0:
                    load[v] += weight[i] * weight[j]
        r, c = places[i] // nx, places[i] % nx
        for v in order[::-1]:
            if (v // nx - r) ** 2 + (v % nx - c) ** 2 > near**2:
                out[v] += load[v]
                if back[v] >= 0:
                    for u in _between(v, back[v], nx):
                        if u >= 0:
                            out[u] += load[v]
            if back[v] >= 0:
                load[back[v]] += load[v]
    return out


def starts(cost: np.ndarray, res: float, origin=(0.0, 0.0), spacing: float | None = None) -> np.ndarray:
    """One place per whole square of `spacing`, the cheapest pixel to stand on nearest its middle. Squares are counted from `origin`
    (x of the left edge, y of the top edge), so a larger box holds the same places."""
    s = spacing or P["spacing_m"]
    ny, nx = cost.shape
    x, y = origin[0] + (np.arange(nx) + 0.5) * res, origin[1] - (np.arange(ny) + 0.5) * res
    out = []
    for j in np.unique(np.floor(y / s)):
        for i in np.unique(np.floor(x / s)):
            r, c = np.flatnonzero(np.floor(y / s) == j), np.flatnonzero(np.floor(x / s) == i)
            if (len(r) + 0.5) * res < s or (len(c) + 0.5) * res < s:
                continue
            w = cost[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
            if not np.isfinite(w).any():
                continue
            d = np.hypot(y[r][:, None] - (j + 0.5) * s, x[c][None] - (i + 0.5) * s)
            k = np.unravel_index(np.where(np.isfinite(w), d, np.inf).argmin(), w.shape)
            out.append((r[0] + k[0]) * nx + c[0] + k[1])
    return np.array(out, np.int32)


def _heights(cost, z):
    return np.zeros(cost.shape) if z is None else np.ascontiguousarray(np.where(np.isfinite(z), z, 0), float)


def traffic(cost: np.ndarray, res: float, places: np.ndarray, weight: np.ndarray | None = None, z=None, climb: float = 0.0, steep: float = 0.0,
            directions: int = 16) -> np.ndarray:
    """Share of the ways between all pairs of `places` that pass each pixel, 0 to 1, leaving out ways that start or end within gate_m."""
    w = np.ones(places.size) if weight is None else np.asarray(weight, float)
    total = w.sum() ** 2 - (w**2).sum()
    return _ways(np.ascontiguousarray(cost, float), float(res), _heights(cost, z), gait(climb, steep, directions), places, w, P["gate_m"] / res).reshape(cost.shape) / total


@nb.njit(cache=True, parallel=True)
def _shut(cost, res, z, gait, places, before, through, holes, first):
    """Costs between places with each gate shut. Gate g covers holes[first[g]:first[g + 1]] and through[g] says which pairs use it: only
    those are searched again, each from one of its ends."""
    G, n = through.shape[0], places.size
    out = np.empty((G, n, n))
    for g in nb.prange(G):
        after, todo, shut = before.copy(), through[g].copy(), cost.copy()
        for p in holes[first[g]:first[g + 1]]:
            shut[p // cost.shape[1], p % cost.shape[1]] = np.inf
        while True:
            left = np.array([todo[i].sum() for i in range(n)])
            i = left.argmax()
            if left[i] == 0:
                break
            j = np.flatnonzero(todo[i])
            far = spread(shut, res, places[i], z, gait, places[j].astype(np.int64))[0]
            for k in j:
                after[i, k] = after[k, i] = far[places[k]]
                todo[i, k] = todo[k, i] = False
        out[g] = after
    return out


@nb.njit(cache=True, parallel=True)
def _loads(cost, res, z, gait, places, through, reach):
    """Share of each gate's ways that pass within `reach` pixels of each pixel. A way leaves such a round once, towards its start."""
    G, n, ny, nx = through.shape[0], places.size, cost.shape[0], cost.shape[1]
    w = int(reach)
    out = np.zeros((G, cost.size), np.float32)
    for g in nb.prange(G):
        todo = through[g].copy()
        while True:
            left = np.array([todo[i].sum() for i in range(n)])
            i = left.argmax()
            if left[i] == 0:
                break
            j = np.flatnonzero(todo[i])
            back, order = spread(cost, res, places[i], z, gait, places[j].astype(np.int64))[1:]
            load = np.zeros(cost.size, np.float32)
            for k in j:
                load[places[k]] += 1
                todo[i, k] = todo[k, i] = False
            for v in order[::-1]:
                u = back[v]
                if u < 0 or load[v] == 0:
                    continue
                load[u] += load[v]
                r, c, ur, uc = v // nx, v % nx, u // nx, u % nx
                for y in range(max(r - w, 0), min(r + w + 1, ny)):
                    for x in range(max(c - w, 0), min(c + w + 1, nx)):
                        if (y - r) ** 2 + (x - c) ** 2 <= reach**2 < (y - ur) ** 2 + (x - uc) ** 2:
                            out[g, y * nx + x] += load[v]
        out[g] /= max(through[g].sum() / 2, 1)
    return out


@dataclass
class Gate:
    """A gate is a stretch, not a point: shutting it anywhere along the stretch costs about the same."""

    row: int  # the costliest spot to shut
    col: int
    share: float  # of all ways, those that pass within half of gate_m or just beside it
    extra: float  # mean extra cost of the ways, as a share of their cost, when it is shut; those left with no way count as `lost`
    lost: float  # share of pairs of places with no way left
    detour: float = 0.0  # mean extra cost of a way that used it and still has one, in the units of cost: metres of even ground
    stretch: np.ndarray | None = None  # (pixels, 2) rows and columns that most of its ways pass, joined to the spot
    kind: str = ""  # `pass`: its highest ground stands over both ends; `ford`: it crosses dear ground; `narrows`: neither
    others: dict = field(default_factory=dict)  # the stretch at other shares than P["stretch"], if asked for
    point: tuple = ()  # row and column to name it by: the highest ground of a pass, the dearest of a ford, else the spot


def gates(cost: np.ndarray, res: float, places: np.ndarray, top: int = 20, z=None, climb: float = 0.0, steep: float = 0.0, directions: int = 16, seen: np.ndarray | None = None,
          within: np.ndarray | None = None, look: int = 10, spots: int = 2, shares: tuple = ()) -> list[Gate]:
    """The `top` places whose shutting costs most, ranked by it. The busiest pixels, each the busiest within gate_m, are gathered into
    stretches that carry mostly the same ways, so a long valley counts once. Every pixel of a stretch is first tried on
    the ways from one place only; the `spots` that cost those most are tried in full, and the costliest is its gate. `look` times `top` pixels are looked at and twice `top` stretches tried. `seen` is the traffic if already known. `within`
    masks where gates are looked for; ways still use the whole box. `shares` asks for each stretch at other shares too."""
    cost, h, res, walk = np.ascontiguousarray(cost, float), _heights(cost, z), float(res), gait(climb, steep, directions)
    left = (traffic(cost, res, places, z=z, climb=climb, steep=steep, directions=directions) if seen is None else seen).copy()
    share = left.copy()
    if within is not None:
        left[~within] = 0
    ny, nx = cost.shape
    at = []
    while len(at) < look * top and left.max() > 0:
        r, c = divmod(int(left.argmax()), nx)
        w = int(P["gate_m"] / res) + 1
        near = slice(max(r - w, 0), min(r + w + 1, ny)), slice(max(c - w, 0), min(c + w + 1, nx))
        rr, cc = np.mgrid[near]
        left[near][_round(rr, cc, r, c, P["gate_m"] / res)] = 0
        at.append(_middle(cost, r, c, P["gate_m"] / 2 / res))
    rr, cc = np.mgrid[0:ny, 0:nx]
    holes = [np.flatnonzero(_round(rr, cc, r, c, P["gate_m"] / 2 / res)) for r, c in at]
    rims = [np.flatnonzero(_round(rr, cc, r, c, max(P["gate_m"] / 2 / res, 0.5) + 1.5)) for r, c in at]  # shutting also stops steps past its corners
    far = _costs(cost, res, h, walk, places, np.concatenate([places, *rims]).astype(np.int64), False)
    before, far = far[:, :places.size], far[:, places.size:]
    pair = np.isfinite(before) & ~np.eye(places.size, dtype=bool)
    edge, through, valid = np.cumsum([0] + [e.size for e in rims]), [], []
    for g, hole in enumerate(holes):
        out = ~np.isin(places, hole)  # places the closing itself covers say nothing about ways through
        valid.append(pair & out[:, None] & out[None])
        w = np.zeros_like(pair)
        for d in far[:, edge[g]:edge[g + 1]].T:  # a way passes the gate if the cheapest way by some pixel in or beside it is no dearer
            w |= d[:, None] + d[None] <= before * (1 + 1e-9)
        through.append(w & valid[g])
    same = lambda v, w: (v & w).sum() > P["same_ways"] * (v | w).sum()  # noqa: E731
    stretches = []
    for g in np.argsort([-w.sum() for w in through], kind="stable"):
        home = next((s for s in stretches if same(through[g], through[s[0]])), None)
        if home is not None:
            home.append(g)
        elif len(stretches) < 2 * top:
            stretches.append([g])

    def shut(some, ways):
        first = np.cumsum([0] + [holes[g].size for g in some])
        return _shut(cost, res, h, walk, places, before, np.array(ways), np.concatenate([holes[g] for g in some]), first)

    tried = []
    for s in stretches:
        i, ways = int(through[s[0]].sum(1).argmax()), []  # the place that sends most ways through
        for g in s:
            w = np.zeros_like(pair)
            w[i], w[:, i] = through[g][i], through[g][:, i]
            ways.append(w)
        more = []  # for each hole: how many ways it cuts, and how much longer it makes the rest
        for a, w in zip(shut(s, ways), ways, strict=True):
            still = w[i] & np.isfinite(a[i])
            more.append((np.isinf(a[i][w[i]]).sum(), np.where(still, a[i], 0).sum() - before[i][still].sum()))
        tried += [s[k] for k in sorted(range(len(s)), key=lambda k: more[k], reverse=True)[:spots]]
    after = shut(tried, [through[g] for g in tried])
    found = []
    for g, a in zip(tried, after, strict=True):
        ok = valid[g] & np.isfinite(a)
        extra = float((a[ok] - before[ok]).sum() / before[valid[g]].sum())
        used = through[g] & np.isfinite(a)
        detour = float((a[used] - before[used]).mean()) if used.any() else 0.0
        found.append((Gate(*at[g], float(through[g].sum() / (places.size * (places.size - 1))), extra, float((valid[g] & ~ok).sum() / valid[g].sum()), detour), through[g]))
    kept = []
    for g, w in sorted(found, key=lambda x: (-x[0].lost, -x[0].extra)):
        if len(kept) < top and not any(same(w, v) for _, v in kept):
            kept.append((g, w))
    loads = _loads(cost, res, h, walk, places, np.array([w for _, w in kept]), max(P["gate_m"] / 2 / res, 2.0))
    for (g, _), load in zip(kept, loads, strict=True):
        load = np.where(share > 0, load.reshape(cost.shape), 0)  # the ground itself is where ways run, not all that lies near
        _describe(g, load, cost, h, res)
        g.others = {s: _stretch(g, load, res, s) for s in shares}
    return [g for g, _ in kept]


def _middle(cost, r, c, half):
    """The middle of the open ground round a pixel, so that shutting a narrow valley leaves no gap on one side."""
    w = int(half) + 1
    rows, cols = slice(max(r - w, 0), min(r + w + 1, cost.shape[0])), slice(max(c - w, 0), min(c + w + 1, cost.shape[1]))
    rr, cc = np.mgrid[rows, cols]
    ok = np.isfinite(cost[rows, cols]) & _round(rr, cc, r, c, half + 1)
    m = int(np.rint(rr[ok].mean())), int(np.rint(cc[ok].mean()))
    return m if np.isfinite(cost[m]) else (r, c)


def _stretch(g: Gate, load, res, share) -> np.ndarray:
    from scipy.ndimage import label

    rr, cc = np.ogrid[: load.shape[0], : load.shape[1]]
    near = _round(rr, cc, g.row, g.col, max(P["gate_m"] / 2 / res, 2.0)) & (load > 0)
    on = load >= share * load[near].max()
    lab = label(on, np.ones((3, 3)))[0]
    here = np.argwhere(near & on)
    here = here[((here - (g.row, g.col)) ** 2).sum(1).argmin()]
    return np.argwhere(lab == lab[tuple(here)])


def _describe(g: Gate, load, cost, z, res) -> None:
    g.stretch = _stretch(g, load, res, P["stretch"])
    r, c = g.stretch.T
    # Its two ends are the pixels furthest apart.
    a = np.argmax((r - r[0]) ** 2 + (c - c[0]) ** 2)
    b = np.argmax((r - r[a]) ** 2 + (c - c[a]) ** 2)
    top, dear = z[r, c].argmax(), cost[r, c].argmax()
    if z[r[top], c[top]] >= max(z[r[a], c[a]], z[r[b], c[b]]) + P["pass_m"]:
        g.kind, g.point = "pass", (int(r[top]), int(c[top]))
    elif cost[r[dear], c[dear]] > 1.5 * np.median(cost[np.isfinite(cost)]):
        g.kind, g.point = "ford", (int(r[dear]), int(c[dear]))
    else:
        g.kind, g.point = "narrows", (g.row, g.col)


def _round(rr, cc, r, c, far):
    return (rr - r) ** 2 + (cc - c) ** 2 <= max(far, 0.5) ** 2
