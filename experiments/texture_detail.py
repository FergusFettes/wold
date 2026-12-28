"""Does finer topsoil information help when both guesses use outside medians?"""

from itertools import product

import numpy as np

from texture_missing import supplies
from texture_rise import TEXTURES, build_profiles, panel
from texture_support import group


def donors(rows, label):
    """Indices by target site. Empty means use the whole outside pool."""
    return [
        [
            j
            for j, other in enumerate(rows)
            if other[1] != row[1] and label(other[3]) == label(row[3])
        ]
        for row in rows
    ]


def paired(rows, below):
    """Absolute error saved by detailed names against pooling and grouping."""
    pool = donors(rows, lambda _: None)
    guesses = []
    for matches in (pool, donors(rows, group), donors(rows, str)):
        guesses.append(
            np.array(
                [
                    np.median(below[same or outside], axis=0)
                    for same, outside in zip(matches, pool, strict=True)
                ]
            )
        )
    errors = abs(np.array(guesses) - below)
    return errors[:2] - errors[2]


def run(rows):
    blocks = sorted({r[1] for r in rows})
    print(len(rows), len(blocks))
    for label in (group, str):
        counts = list(map(len, donors(rows, label)))
        names = [label(r[3]) for r in rows]
        for name in sorted(set(names)):
            sizes = [n for n, k in zip(counts, names, strict=True) if k == name]
            print(name, len(sizes), min(sizes), max(sizes), sizes.count(0))
    # Fit the same donor sets once across all gaps, demands and substitutions.
    grid = list(product((0.5, 1, 1.5, 2), (0.5, 1, 2, 4)))
    below = np.stack([supplies(rows, g, d)[:, 1] for g, d in grid], axis=1)
    gains = paired(rows, below)
    for row, delta in zip(rows, gains.swapaxes(0, 1), strict=True):
        for point, pair in zip(grid, delta.swapaxes(0, 1), strict=True):
            print(row[:2], point, pair.min(-1), pair.max(-1))
    drops = []
    for block in blocks:
        keep = [i for i, r in enumerate(rows) if r[1] != block]
        drops.append(paired([rows[i] for i in keep], below[keep]).mean(axis=1))
    full = gains.mean(axis=1)
    drops = np.array(drops)
    for i, point in enumerate(grid):
        reduced = drops[:, :, i]
        print(
            "summary",
            point,
            np.round(
                [
                    full[:, i].min(-1),
                    full[:, i].max(-1),
                    reduced.min((0, 2)),
                    reduced.max((0, 2)),
                ],
                3,
            ).T.flatten(),
        )


if __name__ == "__main__":
    rows = list(panel(list(build_profiles()), 60, keep_missing=True))
    run([r for r in rows if r[3] in TEXTURES and r[4] in TEXTURES])
    run(rows)
