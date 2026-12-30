"""Replay the small trials and score paired changes on the full build map."""
import sys

import numpy as np

from bog_starts import grow, peat, peat_sample, pit_layer, score_probes

ROWS = [1215, 2874, 7716, 5772, 2435, 2124, 5608, 3643, 4185, 2140, 7099, 5960, 2877, 2026, 7166, 1786, 6054, 3243, 6136, 1182, 5773, 1963, 2357, 2142, 2952, 1305, 5689, 5133, 7947, 692, 3584, 7951, 6366, 2895, 3394, 516, 5545, 7058, 2842, 1927]
ARMS = ["asymp:once:all" + suffix for suffix in ("", ":monthly", ":unlimited", ":unlimited:monthly")]


def probes(path, store, out, seeds):
    grow(path, store, out, 1, seeds, *ARMS, probes_only=True)
    matched(path, store, out)


def matched(path, store, out):
    with np.load(out) as z, np.load(path) as v:
        np.testing.assert_array_equal(z["arms"], ARMS)
        pos, obs = score_probes(z, v["at"], store)
        d = z["probe_depth"][:, :, pos]
        pred = np.ma.median(np.ma.masked_less(d, peat.BOG_M), axis=-1).filled(np.nan)
        for i in (0, 2):
            for a, b in zip(pred[:, i], pred[:, i + 1], strict=True):
                both = np.isfinite(a) & np.isfinite(b)
                print(ARMS[i], "matched probes, squares", both.sum(), len(np.unique(pos[both])))
                for x in (obs, a, b):
                    print("median and mean absolute error (m)", np.median(x[both]), np.abs(x - obs)[both].mean())
                print("paired median change (mm)", 1000 * (np.median(b[both]) - np.median(a[both])))
                print("square, probes, observed, annual, monthly")
                for j in np.unique(pos[both]):
                    on = both & (pos == j)
                    print(z["s_probe"][j], on.sum(), *(round(float(np.median(x[on])), 4) for x in (obs, a, b)))


def relics(path, store, out, seeds):
    grow(path, store, out, 1, seeds, *ARMS, map_rows=ROWS)
    with np.load(out) as z, np.load(path) as v:
        assert (v["k_tas"][z["s_map"]].max(1) > peat.BLANKET_WARMEST).all()
        depth = z["map_depth"]
        for i in (0, 2):
            a, b = depth[:, i], depth[:, i + 1]
            old, new = a >= peat.BOG_M, b >= peat.BOG_M
            print(ARMS[i], "old, new, lost, gained fifths")
            for mask in (old, new, old & ~new, new & ~old):
                print(mask.sum((1, 2)))
            print("mean depth delta (mm)", (1000 * (b - a).mean((1, 2))).round(2))
            print("mean depth delta by square (m)", (b - a).mean(2).round(4))


def selection(path, earlier):
    """Recover ROWS from the original asymp:on:all map, before single arrival."""
    with np.load(earlier) as z, np.load(path) as v:
        np.testing.assert_array_equal(z["s_map"], np.load(peat_sample.PICKED)["square"])
        warm = v["k_tas"][z["s_map"]].max(1) > peat.BLANKET_WARMEST
        bog = z["map_depth"][:, z["arms"].tolist().index("asymp:on:all")] >= peat.BOG_M
        pool = np.flatnonzero(warm & bog.any(2).all(0))
        np.testing.assert_array_equal(np.random.default_rng(93).choice(pool, 40, replace=False), ROWS)


def paired(path, store, ways, countries, out):
    matched(path, store, out)
    g = pit_layer.Ground(path, store, ways, countries)
    with np.load(out) as z, np.load(path) as v:
        np.testing.assert_array_equal(z["seeds"], [0, 1, 2])
        np.testing.assert_array_equal(z["s_map"], np.load(peat_sample.PICKED)["square"])
        np.testing.assert_array_equal(z["at_map"], g.at)
        warm = v["k_tas"][z["s_map"]].max(1) > peat.BLANKET_WARMEST
        bog = z["map_depth"] >= peat.BOG_M

    # bog_starts.score weights, retained by fifth so gains cannot hide losses.
    weight = np.where(g.tight[1], 1.0, np.where(g.high, g.held, 0.0))
    weight *= g.there * g.free[:, None] / weight.shape[1]
    for i in (0, 2):
        old, new = bog[:, i], bog[:, i + 1]
        print(ARMS[i], "annual, monthly, lost, gained")
        for mask in (old, new, old & ~new, new & ~old):
            area = (mask * weight).sum(2)
            print("warm squares", area[:, warm].sum(1).round(4), "cover %", (100 * area.mean(1)).round(4))


if __name__ == "__main__":
    {"probes": probes, "relics": relics, "selection": selection, "paired": paired}[sys.argv[1]](*sys.argv[2:])
