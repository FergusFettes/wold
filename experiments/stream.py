"""The stream beside each place for the water table level `limited`: how much of the land it reaches, and what it carries each month.

Cutting one means routing its whole basin at 50 m. Cuts are kept in ~/.cache/wold/streams (or $WOLD_STREAMS), shared by
all checkouts, and each is made in a process of its own, which gives its memory back.

uv run python experiments/stream.py STORE NAME X Y OUT RAW...       one cut, as `beside` asks for it"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from cut_off import CONTEXT
from height_bands import pixels
from scipy import ndimage

from wold import habitat
from wold.engine import Engine, Record
from wold.engine.stream import flow_swing, reach, some
from wold.grid import Grid
from wold.sources import Raw
from wold.sources.ground import cut_off
from wold.store import fetch, load_manifest

NATION = Path("out/gb/natural")
CACHE = Path(os.environ.get("WOLD_STREAMS", "~/.cache/wold/streams")).expanduser()
HALVES = [40_000, 80_000, 120_000]  # m, tried in turn. Under 40 km the edge of the box turns the drainage of flat fens
WIDEST = HALVES[-1]
REACH = {"limited": 1.0, "limited_half": 0.5, "limited_double": 2.0}  # levels of the experiments, as multiples of the reach


def around(raw, store, q) -> list[float]:
    """The box to route: the store's own when that is small, else one round the place that holds the whole basin of every
    river in its square and the eight about it, where its nearest channel may lie."""
    m, res = load_manifest(store, "open"), 1000
    b = m["bounds"]
    if max(b[2] - b[0], b[3] - b[1]) <= 2 * WIDEST:
        return b
    x, y = (int(v // res) * res for v in q[1:3])
    for half in HALVES:
        box = [max(b[0], x - half), max(b[1], y - half), min(b[2], x + res + half), min(b[3], y + res + half)]
        share, _ = cut_off(raw, Grid(m["crs"], res, x - res, y - res, x + 2 * res, y + 2 * res), box)
        if not np.nanmax(share, initial=0) > 0:
            return box
    raise ValueError(f"{q[0]}: its river's basin does not fit in {2 * WIDEST / 1000:.0f} km; cut a store round it with --context")


def streams(raw, store, q):
    """Distance (m) of each land pixel in the cell to the nearest channel, its land share, and the largest flow of those channels (mm km2 a year)."""
    seen, route, b = [], habitat.route, around(raw, store, q)
    habitat.route = lambda *a, **k: seen.append(route(*a, **k)) or seen[-1]
    try:
        _, land, kind = pixels(raw, store.parent, *q, bounds=b, heights="water")  # heights are not read here, and older stores do not say
    finally:
        habitat.route = route
    m, rt = load_manifest(store, "open"), seen[0]
    f = round(m["res"] / 50)
    halo = (rt.channel.shape[0] - round((b[3] - b[1]) / m["res"]) * f) // 2
    d, at = ndimage.distance_transform_edt(~rt.channel, return_indices=True)
    r, c = halo + int((b[3] - q[2]) // m["res"]) * f, halo + int((q[1] - b[0]) // m["res"]) * f
    s = slice(r, r + f), slice(c, c + f)
    return 50 * d[s].ravel(), land, kind, rt.flow[tuple(at)][s].max()


def runoff(store, name, record, j):
    """Monthly runoff of the box round a place, over its mean year: (years + 1, 12). The last row is the average year's."""
    m = load_manifest(store, "open")
    x0, y0, x1, y1 = CONTEXT.get(name, m["bounds"])
    n = load_manifest(NATION, "open")["bounds"]
    x0, y0, x1, y1 = max(x0, n[0]), max(y0, n[1]), min(x1, n[2]), min(y1, n[3])
    t = fetch([x0, y0, x1, y1], "open", NATION).fields
    pick = some(np.isfinite(t["pr"]).all(-1) & np.isfinite(t["pet"]).all(-1) & (t["land_fraction"] > 0.5))
    c = {k: t[k][pick[:, 0], pick[:, 1]].astype(float) for k in ("tas", "pr", "pet")}
    return flow_swing(c["tas"], c["pr"], c["pet"], Record(record.years, *(getattr(record, k)[:, [j]] for k in ("tas", "pr", "pet"))))


def kept(store, q) -> Path:
    """Where the cut of a place is kept: by its name and spot, and by what of the store the routing depends on."""
    m = load_manifest(store, "open")
    says = [q[1], q[2], CONTEXT.get(q[0]), *(m.get(k) for k in ("crs", "res", "bounds", "region", "water", "floodplain", "heights"))]
    return CACHE / f"{q[0]}-{hashlib.sha256(json.dumps(says, default=str).encode()).hexdigest()[:10]}.npz"


def beside(raw, store, q, record, j):
    """A place's streams, cut once and kept: distances (m), land shares, and flow over the cell's land in mm, (years + 1, 12)."""
    saved = kept(store, q)
    if not saved.exists():
        print(f"stream.py: no stream kept for {q[0]}, routing its basin at 50 m into {saved}", file=sys.stderr, flush=True)
        saved.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, __file__, str(store), *map(str, q), str(saved), *map(str, raw.dirs)], check=True)
    z = np.load(saved)
    return z["d"], z["a"], float(z["flow"]) * runoff(store, q[0], record, j)


def near(e: Engine, distances: list, land: list, times: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Share of each place's land its stream feeds: the mean of exp(-distance / L), L = sqrt(K D t / yield). And L, m."""
    far = times * reach(e.places)
    return np.array([(np.exp(-d / max(x, 1e-6)) * a).sum() / a.sum() for d, a, x in zip(distances, land, far, strict=True)]), far


if __name__ == "__main__":
    store, name, x, y, out, *dirs = sys.argv[1:]
    d, a, k, flow = streams(Raw([Path(p) for p in dirs]), Path(store), (name, float(x), float(y)))
    part = Path(out).with_suffix(f".{os.getpid()}.npz")
    np.savez(part, d=d, a=a, k=k, flow=flow)
    part.replace(out)  # whole or not at all, if two ask at once
