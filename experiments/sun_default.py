"""What a run that names no evaporation gives, against one told `sun` by the code before the default moved; and what moves for the trees (experiments/sun_default.yaml).

uv run python experiments/sun_default.py marks STORE FINE LINES named|usual    fingerprints of four calls; run `named` on 83ee633 and `usual` on the new code
uv run python experiments/sun_default.py water STORE LINES                     the slopes' summer level over Britain, sun less warmth"""

import hashlib
import sys
from pathlib import Path

import numpy as np

from wold import datasets, fetch
from wold.engine import Record, stream
from wold.engine.site import read_cells
from wold.exchange import MapGround
from wold.finer import FineGround
from wold.history.guard import BRITAIN
from wold.sources import Raw

BOX = (327_000, 507_000, 337_000, 517_000)  # a corner of the Lakes, where the fine store lies


def marks(store: str, fine: str, lines: str, told: str) -> None:
    ask = {"evaporation": "sun"} if told == "named" else {}
    out = {}
    g = MapGround(store, BOX, rivers=Path(lines), shore=False, **ask)
    out["MapGround"] = g.forcing(range(1))
    out["FineGround"] = FineGround(MapGround(store, BOX, rivers=Path(lines), shore=False, **ask), fine, BOX).forcing(range(1))
    w = datasets.average_water(store, BOX, **ask)
    out["average_water"] = {k: w[k].values for k in w.data_vars}
    rows, columns = np.arange(8), np.arange(8)
    p, _ = read_cells(store, BOX, rows, columns, **ask)
    year = np.ones((6, 1, 12))
    record = Record(np.arange(1990, 1996), 0 * year, year * np.linspace(0.6, 1.4, 6)[:, None, None], year)
    s = stream.limits(p, BOX, 1000, rows, columns, record, Path(lines), Path(store), Raw.default(download=False), **ask)
    out["stream.limits"] = {"near": s.near, "flow": s.flow}
    for name, f in out.items():
        h = hashlib.sha256()
        for k in sorted(f):
            h.update(k.encode() + np.ascontiguousarray(f[k]).tobytes())
        print(f"{name:14} {len(f):3} fields {h.hexdigest()[:16]}")


def water(store: str, lines: str) -> None:
    f = fetch(BRITAIN, "open", store).fields
    rain, level = f["pr"].sum(-1), {}
    for by in ("warmth", "sun"):
        g = MapGround(store, BRITAIN, rivers=Path(lines), shore=False, evaporation=by)
        on = [i for i, c in enumerate(g.classes) if c.name.endswith("_slope")]
        got = g.forcing(range(1))
        part = got["site_fraction"][0][..., on]
        level[by] = (got["water_depth"][0][..., on, 5:8].mean(-1) * part).sum(-1) / np.where(part.sum(-1) > 0.05, part.sum(-1), np.nan)
    d = level["sun"] - level["warmth"]
    for a, b in ((0, 800), (800, 1500), (1500, 9999)):
        m = (rain >= a) & (rain < b) & np.isfinite(d)
        print(f"{a}-{b} mm of rain, {m.sum()} squares: level by warmth {np.median(level['warmth'][m]):.2f} m, sun less warmth, 10th, middle, 90th:", np.round(np.percentile(d[m], [10, 50, 90]), 3))


if __name__ == "__main__":
    {"marks": marks, "water": water}[sys.argv[1]](*sys.argv[2:])
