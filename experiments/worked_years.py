"""Fewer worked years a century, judged by the trees (experiments/worked_years.yaml). Needs weald beside wold; WOLD_RAW_PATH set.

uv run --with ~/worldtree/personal/weald python experiments/worked_years.py run STORE IN.npz RUN.npz LINES OUT.npz WORKED DEAL [YEARS=1000] [START=6000] [HELD=1]
uv run python experiments/worked_years.py compare FOLDER     of files named WORKED-DEAL.npz; for held centuries, WORKED is the years worked in a hundred"""

import json
import sys
import time
from pathlib import Path

import numpy as np

MEET, KM = 10, 10  # years, km a side of the squares compared


def run(store, inputs, grown, lines, out, worked, deal, years="1000", start="6000", held="1"):
    from tile_ground import tile
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.taxa.library import load

    years, water, t = int(years), [0.0], time.time()
    g = tile(store, inputs, grown, int(start), years, MEET, 4, lines, int(deal), int(worked), int(held))
    inner = g.forcing

    def forcing(*a, **k):
        t = time.time()
        f = inner(*a, **k)
        water[0] += time.time() - t
        return f

    g.forcing = forcing
    lib = load("british15")
    lib = lib.subset([n for n in lib.names if n != "rowan"])
    r = runner("bins", g, lib=lib, n_bins=10, dtype="float32", dispersal="two_dt", support_m=12000.0, disperse_method="fft", seed_rain=1.0, chunk=MEET)
    r.frames, state, ba, ca, made = True, None, [], [], time.time() - t
    t = time.time()
    for a in range(0, years, 100):
        state, raw, _ = r.run(range(a, a + 100), seed=0, state=state)
        last = np.asarray(raw[-1])
        ba.append(last[..., RAW.index("ba")].sum((-1, -2)))
        ca.append(last[..., RAW.index("ca")].sum(-2))
    took = time.time() - t
    np.savez_compressed(out, ba=np.array(ba, "f4"), ca=np.array(ca, "f4"), land=g.grid.land, taxa=np.asarray(lib.names))
    print(json.dumps({"worked": worked, "held": held, "deal": deal, "made": round(made), "s a year": round(took / years, 4), "of it water": round(water[0] / years, 4)}))


def blocks(v, land):
    """Sums over squares of KM km, those that are mostly land."""
    ny, nx = (n // KM for n in land.shape)
    cut = lambda x: x[: ny * KM, : nx * KM].reshape(ny, KM, nx, KM, *x.shape[2:]).sum((1, 3))  # noqa: E731
    n = cut(land.astype(float))
    return cut(v)[n > KM * KM / 2] / n[n > KM * KM / 2].reshape(-1, *[1] * (v.ndim - 2))


def compare(folder):
    got = {}
    for f in Path(folder).glob("*-*.npz"):
        k, d = f.stem.split("-")
        with np.load(f) as z:
            land, taxa, basal, crowns = z["land"], z["taxa"], z["ba"], z["ca"]
        tile = np.array([b[land].sum() for b in basal]), np.array([c[land].sum(0) / c[land].sum() for c in crowns])
        part = np.array([blocks(b, land) for b in basal]), np.array([(p := blocks(c, land)) / p.sum(-1, keepdims=True) for c in crowns])
        got[int(k), int(d)] = tile, part
    deals, rms = sorted({d for k, d in got if k == 100}), lambda x: float(np.sqrt(np.mean(x**2)))
    pairs = [(a, b) for a in deals for b in deals if a < b]
    luck = [rms(np.concatenate([got[100, a][1][i] / (got[100, b][1][i] if i == 0 else 1) - (1 if i == 0 else got[100, b][1][i]) for a, b in pairs])) for i in (0, 1)]
    print(f"luck of the weather, squares of {KM * KM} km2: basal area {luck[0]:.2%}, a tree's share {luck[1]:.4f}; tile {max(abs(got[100, a][0][0] / got[100, b][0][0] - 1).max() for a, b in pairs):.2%}")
    for k in sorted({k for k, _ in got} - {100}, reverse=True):
        mean = lambda n, i: np.mean([got[n, d][0][i] for d in deals], 0)  # noqa: E731
        area, share = mean(k, 0) / mean(100, 0) - 1, mean(k, 1) - mean(100, 1)
        worst = np.unravel_index(np.abs(share).argmax(), share.shape)
        off = [rms(np.concatenate([got[k, d][1][0] / got[100, d][1][0] - 1 for d in deals])), rms(np.concatenate([got[k, d][1][1] - got[100, d][1][1] for d in deals]))]
        print(f"{k} years a century: tile's basal area {area[-1]:+.2%} at the end, {np.abs(area).max():.2%} at most; worst share {share[worst]:+.4f} ({taxa[worst[1]]}); "
              f"squares stray {off[0]:.2%} and {off[1]:.4f}, {off[0] / luck[0]:.2f} and {off[1] / luck[1]:.2f} times luck")


if __name__ == "__main__":
    {"run": run, "compare": compare}[sys.argv[1]](*sys.argv[2:])
