"""How much could the nine omitted pairs change the gain over pooling? Build only."""

from itertools import product

import numpy as np

from texture_rise import TEXTURES, build_profiles, panel, rate

MISSING = ("sandy_clay_loam", "silty_clay_loam")
CHOICES = list(product(TEXTURES, repeat=2))


def supplies(rows, gap, demand):
    """One column per assignment, the same substitution in both bands and all sites."""
    values = {name: min(demand, rate(name, gap)) for name in TEXTURES}
    columns = {name: np.full(len(CHOICES), value, dtype=float) for name, value in values.items()}
    for i, name in enumerate(MISSING):
        columns[name] = np.array([values[pair[i]] for pair in CHOICES])
    return np.array([(columns[t], columns[b]) for *_, t, b in rows])


def gains(blocks, water):
    """Paired absolute error saved by copying, by site and assignment."""
    top, below = water[:, 0], water[:, 1]
    pooled = np.empty_like(below)
    for block in np.unique(blocks):
        here = blocks == block
        pooled[here] = np.median(below[~here], axis=0)
    return abs(pooled - below) - abs(top - below)


def main():
    rows = list(panel(list(build_profiles()), 60, keep_missing=True))
    squares = sorted({r[1] for r in rows})
    blocks = np.array([squares.index(r[1]) for r in rows])
    print(len(rows), len(squares))
    for gap, demand in product((0.5, 1, 1.5, 2), (0.5, 1, 2, 4)):
        water = supplies(rows, gap, demand)
        paired = gains(blocks, water)
        for row, site in zip(rows, paired, strict=True):
            print(gap, demand, row, site.min(), site.max())
        full = paired.mean(axis=0)
        drops = []
        for block in np.unique(blocks):
            keep = blocks != block
            drops.append(gains(blocks[keep], water[keep]).mean(axis=0))
        print("summary", gap, demand, full.min(), full.max(), np.min(drops), np.max(drops),
              CHOICES[full.argmin()], CHOICES[full.argmax()])


if __name__ == "__main__":
    main()
