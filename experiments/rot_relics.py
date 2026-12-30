"""Replay build depth probes or 40 warm build squares selected in rot_relics.yaml."""
import sys

import numpy as np

from bog_starts import grow, peat, score_probes

ROWS = [1215, 2874, 7716, 5772, 2435, 2124, 5608, 3643, 4185, 2140, 7099, 5960, 2877, 2026, 7166, 1786, 6054, 3243, 6136, 1182, 5773, 1963, 2357, 2142, 2952, 1305, 5689, 5133, 7947, 692, 3584, 7951, 6366, 2895, 3394, 516, 5545, 7058, 2842, 1927]
ARMS = ["asymp:once:all" + suffix for suffix in ("", ":monthly", ":unlimited", ":unlimited:monthly")]


def probes(path, store, out, seeds):
    grow(path, store, out, 1, seeds, *ARMS, probes_only=True)
    with np.load(out) as z, np.load(path) as v:
        pos, obs = score_probes(z, v["at"], store)
        d = z["probe_depth"][:, :, pos]
        pred = np.ma.median(np.ma.masked_less(d, peat.BOG_M), axis=-1).filled(np.nan)
        for i in (0, 2):
            for a, b in zip(pred[:, i], pred[:, i + 1], strict=True):
                both = np.isfinite(a) & np.isfinite(b)
                print(ARMS[i], "matched probes, squares", both.sum(), len(np.unique(pos[both])))
                for x in (obs, a, b):
                    print("median and mean absolute error (m)", np.median(x[both]), np.abs(x - obs)[both].mean())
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
            print("mean depth delta by square (m)", (b - a).mean(2).round(4))


if __name__ == "__main__":
    {"probes": probes, "relics": relics}[sys.argv[1]](*sys.argv[2:])
