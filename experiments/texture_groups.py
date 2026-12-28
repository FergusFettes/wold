"""Can the three measured topsoil groups predict subsoil supply? Build only."""

from itertools import product

import numpy as np

from texture_missing import supplies
from texture_rise import TEXTURES, build_profiles, panel
from texture_support import group


def errors(rows, water):
    """Absolute misses by site, predictor and assignment. Pool absent groups."""
    top, below = water[:, 0], water[:, 1]
    blocks = [r[1] for r in rows]
    surveys = np.array([r[2] for r in rows])
    groups = np.array([group(r[3]) for r in rows])
    guesses = np.empty((len(rows), 4, below.shape[1]))
    guesses[:, 3] = top
    for block in sorted(set(blocks)):
        here = np.array([b == block for b in blocks])
        pooled = np.median(below[~here], axis=0)
        guesses[here, 0] = pooled
        for i, labels in enumerate((surveys, groups), 1):
            for label in np.unique(labels[here]):
                same = labels == label
                donors = below[same & ~here]
                guesses[here & same, i] = np.median(donors, axis=0) if len(donors) else pooled
    return abs(guesses - below[:, None])


def gains(rows, water):
    misses = errors(rows, water)
    return (misses[:, [0, 1, 3]] - misses[:, [2]]).mean(axis=0)


def main():
    rows = list(panel(list(build_profiles()), 60, keep_missing=True))
    known = [r for r in rows if r[3] in TEXTURES and r[4] in TEXTURES]
    blocks = sorted({r[1] for r in rows})
    print(len(rows), len(blocks))
    for gap, demand in product((0.5, 1, 1.5, 2), (0.5, 1, 2, 4)):
        water = supplies(rows, gap, demand)
        full = gains(rows, water)
        supported = gains(known, supplies(known, gap, demand))[:, 0]
        print("supported", gap, demand, supported.round(3))
        drops = []
        for block in blocks:
            keep = [i for i, r in enumerate(rows) if r[1] != block]
            drops.append(gains([rows[i] for i in keep], water[keep]))
        print(gap, demand, *(f"{a:.3f} {b:.3f}" for a, b in
              zip(full.min(1), full.max(1), strict=True)), "drops",
              np.round(np.min(drops, axis=(0, 2)), 3), np.round(np.max(drops, axis=(0, 2)), 3))


if __name__ == "__main__":
    main()
