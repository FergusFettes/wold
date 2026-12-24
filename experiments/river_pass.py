"""What it does to low ground that a river lends no more than comes down it (experiments/lent_water.yaml, "the pass down the river").

uv run python experiments/river_pass.py STORE LINES BOX [YEARS=20]     WOLD_RAW_PATH set. BOX: a name from BOXES"""

import sys
import time

import numpy as np

from wold.exchange import Dealt, MapGround
from wold.sources import Raw

BOXES = {"south-east": (400000, 150000, 660000, 400000), "wales": (220000, 170000, 340000, 390000), "highlands": (170000, 700000, 300000, 860000), "tile": (320000, 540000, 370000, 590000)}
PARTS = {"south-east": {"the Fens": (510000, 270000, 570000, 340000), "Norfolk": (590000, 290000, 660000, 345000), "the Thames below Oxford": (450000, 160000, 550000, 200000)}}
SETTLE, COVER, SUMMER = 5, 0.9, slice(5, 9)


def run(store, lines, box, weather, years, arm):
    """Yearly drought index and wetness by class, and what the ground gave its streams, (years, cells, ...)."""
    g = MapGround(store, box, 1, weather, 4, rivers=None if arm == "no limit" else lines)
    out, t = {"aet_pet_tm": [], "wetness": [], "sent": [], "winter": []}, 0.0
    cover = {"crown_cover": np.full((*g.grid.shape, len(g.classes)), COVER, "f4")}
    for y in range(SETTLE + years):
        at = time.time()
        f = g.forcing(range(y, y + 1), slow=False)
        t += time.time() - at
        g.accept(y, cover)
        if y >= SETTLE:
            for k in ("aet_pet_tm", "wetness"):
                out[k].append(f[k][0][g.at])
            out["sent"].append(g.engine.sent[0].copy())
            out["winter"].append(g.levels[-1][..., [11, 0, 1]].mean(-1))
    return g, {k: np.stack(v) for k, v in out.items()}, t / (SETTLE + years)


def main(store, lines, name, years="20"):
    years, box = int(years), BOXES[name]
    g = MapGround(store, box)
    rows, columns = g.at[0] + g.grid.y0, g.at[1] + g.grid.x0
    base = {k: g.fields[k] for k in ("tas", "pr", "pet")}
    weather = Dealt(Raw.default(download=False), rows, columns, g.fields["dtr"], lambda y: base, SETTLE + years)
    got = {arm: run(store, lines, box, weather, years, arm) for arm in ("no limit", "what comes down")}
    x, y = (columns + 0.5) * 1000, (1230 - rows - 0.5) * 1000
    rain = np.stack([weather(k, rows, columns)["pr"].sum(-1) for k in range(SETTLE, SETTLE + years)])
    low = got["no limit"][0].share[g.at]
    names = [c.name for c in g.classes]
    print(f"{name}: {len(x):,} squares, {years} years; " + "; ".join(f"{a} {v[2]:.2f} s a year" for a, v in got.items()))
    e = got["what comes down"][0].engine
    print(f"  no limit on {e.free.mean():.1%} of squares; water unaccounted for, mm: {np.abs(e.residual()).max():.1e}")
    for part, b in ({"all": box} | PARTS.get(name, {})).items():
        s = np.flatnonzero((x > b[0]) & (x < b[2]) & (y > b[1]) & (y < b[3]))
        dry = np.argsort(rain[:, s].mean(1))[: max(years // 5, 1)]
        for a, (h, v, _) in got.items():
            took = -np.minimum(v["sent"][:, s][..., SUMMER], 0).sum(-1) * h.share[g.at][s][:, [not k.treeless for k in g.classes]].sum(-1)  # mm over each km2
            print(f"  {part}, {a}: takes {took.sum(1).mean() / 122 / 86.4:.1f} m3/s from June to September, {took[dry].sum(1).mean() / 122 / 86.4:.1f} in the driest fifth of years; "
                  f"floodplain within 0.3 m of the surface in winter on {(low[s, names.index('floodplain')] * (v['winter'][:, s, names.index('floodplain')] < 0.3)).sum(1).mean() / low[s, names.index('floodplain')].sum():.0%}")
        print(f"  {part}, {len(s):,} squares; drought index, all years and driest fifth, and wetness")
        for c in (i for i, k in enumerate(g.classes) if not k.treeless):
            w = low[s, c]
            if w.sum() < 1:
                continue
            of = lambda a, k, ys: (got[a][1][k][ys][:, s, c].mean(0) * w).sum() / w.sum()  # noqa: E731
            print(f"    {names[c]:12s}" + "  |  ".join(f"{of(a, 'aet_pet_tm', slice(None)):.3f} {of(a, 'aet_pet_tm', dry):.3f} {of(a, 'wetness', slice(None)):.3f}" for a in got))


if __name__ == "__main__":
    main(*sys.argv[1:])
