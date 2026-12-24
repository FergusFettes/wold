"""The Fens' summer water on two national river networks (fens_networks.yaml).

uv run python experiments/fens_networks.py STORE IN_USE.npz RECORDED.npz [YEARS=20 [cut]]     WOLD_RAW_PATH set. cut: the box of the Fens alone, into which its rivers come from outside, 5 km of its rim not told"""

import sys

import numpy as np
from river_pass import BOXES, COVER, PARTS, SETTLE, SUMMER

from wold.exchange import Dealt, MapGround
from wold.sources import Raw

WHOLE, CUT = BOXES["south-east"], PARTS["south-east"]["the Fens"]


def run(store, lines, box, weather, years):
    """Summer depth, m, and drought index, (years, cells) of the floodplain, and what it takes from streams, mm over each square."""
    g = MapGround(store, box, 1, weather, 4, rivers=lines)
    low = [c.name for c in g.classes].index("floodplain")
    crowns, out = {"crown_cover": np.full((*g.grid.shape, len(g.classes)), COVER, "f4")}, {"depth": [], "drought": [], "took": []}
    land = g.share[g.at][:, [not k.treeless for k in g.classes]].sum(-1)
    for y in range(SETTLE + years):
        f = g.forcing(range(y, y + 1), slow=False)
        g.accept(y, crowns)
        if y >= SETTLE:
            out["depth"].append(g.levels[-1][:, low, 5:8].mean(-1))
            out["drought"].append(f["aet_pet_tm"][0][g.at][:, low])
            out["took"].append(-np.minimum(g.engine.sent[0][..., SUMMER], 0).sum(-1) * land)
    return {k: np.stack(v) for k, v in out.items()}


def main(store, in_use, recorded, years="20", cut=""):
    years, box = int(years), CUT if cut else WHOLE
    g = MapGround(store, box)
    low = [c.name for c in g.classes].index("floodplain")
    rows, columns = g.at[0] + g.grid.y0, g.at[1] + g.grid.x0
    base = {k: g.fields[k] for k in ("tas", "pr", "pet")}
    weather = Dealt(Raw.default(download=False), rows, columns, g.fields["dtr"], lambda y: base, SETTLE + years)
    a, b = (run(store, f, box, weather, years) for f in (in_use, recorded))
    x, y = (columns + 0.5) * 1000, (1230 - rows - 0.5) * 1000
    rain = np.stack([weather(k, rows, columns)["pr"].sum(-1) for k in range(SETTLE, SETTLE + years)])
    share, fen, rng = g.share[g.at][:, low], g.engine.fenny[:, low], np.random.default_rng(1)
    for part, q in PARTS["south-east"].items():
        if cut:
            if q != CUT:
                continue
            q = q[0] + 5000, q[1] + 5000, q[2] - 5000, q[3] - 5000
        inside = (x > q[0]) & (x < q[2]) & (y > q[1]) & (y < q[3])
        dry = np.argsort(rain[:, inside].mean(1))[: max(years // 5, 1)]
        rate = lambda v, ys: v["took"][ys][:, inside].sum(1).mean() / 122 / 86.4  # noqa: B023, E731
        print(f"{part}: taken from streams, June to September, m3/s, in use and recorded: {rate(a, slice(None)):.2f} {rate(b, slice(None)):.2f}; driest fifth {rate(a, dry):.2f} {rate(b, dry):.2f}")
        for name, kind in (("fen", fen), ("other floodplain", ~fen)):
            s = np.flatnonzero(inside & kind & (share > 0))
            if share[s].sum() < 5:
                print(f"  {name}: {share[s].sum():.1f} km2, too little")
                continue
            block = np.unique((x[s] // 10_000) * 1000 + y[s] // 10_000, return_inverse=True)[1]
            n = np.bincount(block, share[s])
            draw = rng.integers(0, len(n), (4000, len(n)))
            print(f"  {name}, {share[s].sum():.0f} km2, {len(n)} blocks")
            for k in ("depth", "drought"):
                for when, ys in (("all years", slice(None)), ("driest fifth", dry)):
                    u, v = a[k][ys][:, s].mean(0), b[k][ys][:, s].mean(0)
                    d = np.bincount(block, share[s] * (v - u))
                    lo, hi = np.percentile(d[draw].sum(1) / n[draw].sum(1), [5, 95])
                    print(f"    {k:8s}{when:13s}{np.average(u, weights=share[s]):7.3f} {np.average(v, weights=share[s]):7.3f}   apart {d.sum() / n.sum():+.4f} ({lo:+.4f} to {hi:+.4f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
