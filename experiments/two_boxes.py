"""The same river in a small box and in a large one that holds all its land upstream (experiments/two_boxes.yaml).

uv run python experiments/two_boxes.py pick STORE LINES       the rivers, by lot; no box is run
uv run python experiments/two_boxes.py run STORE LINES"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from wold.exchange import MapGround
from wold.grid import YEAR_S
from wold.history.guard import BRITAIN
from wold.rivernet import net
from wold.store import fetch, load_manifest

SEED, EACH, HALF, YEARS = 1, 3, 5, 30  # rivers of each kind; the small box is 2 x HALF + 1 km wide
BASIN = 100, 400  # squares upstream
KINDS = {"wet": (1500, np.inf), "dry": (0, 800)}  # mm of rain over the basin


def pick(store, lines):
    """{kind: [(row, column, squares upstream)]}, no basin twice."""
    f = fetch(BRITAIN, "open", store).fields
    ground = f["site_fraction[class]"]
    with np.load(lines) as z:
        z = {k: z[k] for k in ("cell", "down", "area_km2", "flow")}
        rows, columns = np.nonzero(np.nan_to_num(f["land_fraction"]) > 0)
        n = net(z, rows, columns, np.nan_to_num(f["elevation"])[rows, columns])
    rain = np.nan_to_num(f["pr"][rows, columns].sum(-1).astype(float))
    size, wet = np.ones(len(rows)), rain.copy()
    for j in n.order:
        if n.down[j] >= 0:
            size[n.down[j]] += size[j]
            wet[n.down[j]] += wet[j]
    feeds = [[] for _ in rows]
    for j, to in enumerate(n.down):
        if to >= 0:
            feeds[to].append(j)
    names = classes(store)
    banks = np.nan_to_num(ground[rows, columns][:, [names.index("riverbank"), names.index("floodplain")]]).min(-1) > 0
    inland = (np.nan_to_num(f["land_fraction"])[rows, columns] >= 0.999) & (f["elevation"][rows, columns] > 10) & ~n.passes
    rng, out = np.random.default_rng(SEED), {}
    for kind, (low, high) in KINDS.items():
        may = rng.permutation(np.flatnonzero(banks & inland & (size >= BASIN[0]) & (size <= BASIN[1]) & (wet / size >= low) & (wet / size < high)))
        out[kind], taken = [], np.zeros(len(rows), bool)
        for j in may:
            up, k = [j], 0
            while k < len(up):
                up += feeds[up[k]]
                k += 1
            far = np.maximum(np.abs(rows[up] - rows[j]), np.abs(columns[up] - columns[j])) > HALF
            if taken[up].any() or far.mean() < 0.5:
                continue
            taken[up] = True
            out[kind].append((rows[j], columns[j], np.c_[rows[up], columns[up]], wet[j] / size[j]))
            if len(out[kind]) == EACH:
                break
    return out


def classes(store):
    return [c["name"] for c in load_manifest(store, "open")["classes"]]


def bounds(rows, columns):
    return int(columns.min()) * 1000, (1229 - int(rows.max())) * 1000, (int(columns.max()) + 1) * 1000, (1230 - int(rows.min())) * 1000


def worked(store, lines, box):
    """The box in its last year, by (row, column) of the map: water in the stream, m3/s, by month; depth to water, m, by class and month, and its move since the year before; which squares hold a river from outside."""
    g = MapGround(store, box, rivers=Path(lines), yearly_level=True)
    deep = [g.forcing(range(y, y + 1), slow=False)["water_depth"][0][g.at].astype(float) for y in range(YEARS)][-2:]
    n, land = g.engine.net, g.engine.net_land
    flow, through = g.comes * land[:, None], (g.comes > 0).any(1)
    for j in n.order:
        flow[j] += g.engine.sent[0][j] * land[j]
        if n.down[j] >= 0:
            flow[n.down[j]] += np.maximum(flow[j], 0)
            through[n.down[j]] |= through[j]
    return {at: (flow[k] * 1000 * 12 / YEAR_S, deep[1][k], np.abs(deep[1][k] - deep[0][k]), through[k], g.share[g.at][k]) for k, at in enumerate(zip(*g.squares, strict=True))}


def run(kind, r, c, up, rain, store, lines):
    small, large = (worked(store, lines, bounds(np.r_[a, r - HALF, r + HALF], np.r_[b, c - HALF, c + HALF])) for a, b in (([], []), (up[:, 0], up[:, 1])))
    names = classes(store)
    bank, others = [names.index("riverbank"), names.index("floodplain")], [i for i, k in enumerate(names) if k in ("valley_floor", "lower_slope", "upper_slope", "ridge")]
    river = [at for at in map(tuple, up) if at in small and small[at][3]]
    assert (r, c) in river and not any(large[at][3] for at in river)
    gap = lambda at, k: np.where((small[at][4][k] > 0)[:, None], large[at][1][k] - small[at][1][k], 0.0)  # noqa: E731
    d = np.stack([gap(at, bank) for at in river])
    a, b = small[r, c][0], large[r, c][0]
    apart = np.abs(a / a.mean() - b / b.mean()).mean()
    text = [f"{kind} {c * 1000 + 500} {(1229 - r) * 1000 + 500}, {len(up)} km2, {rain:.0f} mm, {len(river)} river squares; still moving {max(np.abs(v[(r, c)][2][bank]).max() for v in (small, large)):.4f} m a year"]
    text.append(f"  year's mean flow, small {a.mean():.2f}, large {b.mean():.2f} m3/s; months apart by {apart:.2f} of the mean; least in month {a.argmin() + 1} and {b.argmin() + 1}")
    text += [f"  {k} " + " ".join(f"{v:6.2f}" for v in x) for k, x in (("small", a), ("large", b))]
    text.append(f"  depth, large less small, worst month: outlet's bank and floodplain {np.abs(gap((r, c), bank)).max(-1).round(3)}, along the river {np.abs(d).max((0, 2)).round(3)}; other ground along it {max(np.abs(gap(at, others)).max() for at in river):.3f} m")
    return "\n".join(text)


if __name__ == "__main__":
    asked, *where = sys.argv[1:4]
    jobs = [(kind, *v) for kind, rivers in pick(*where).items() for v in rivers]
    if asked == "pick":
        for kind, r, c, up, rain in jobs:
            print(kind, "outlet", c * 1000 + 500, (1229 - r) * 1000 + 500, f"{len(up)} km2, {rain:.0f} mm; boxes", bounds(np.r_[r - HALF, r + HALF], np.r_[c - HALF, c + HALF]), bounds(np.r_[up[:, 0], r - HALF, r + HALF], np.r_[up[:, 1], c - HALF, c + HALF]))
    else:
        with ProcessPoolExecutor(4) as pool:
            print(*pool.map(run, *zip(*jobs, strict=True), *([w] * len(jobs) for w in where)), sep="\n")
