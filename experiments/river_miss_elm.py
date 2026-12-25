"""Elm's years too dry if the air asked less, by as much as would mend the lowland rivers (river_miss.yaml).

uv run python experiments/river_miss_elm.py STORE LINES.npz SHARE     SHARE of today's evaporation by the sun, 1 for all; WOLD_RAW_PATH set; half a minute"""

import sys

import dry_years
import numpy as np

whole = dry_years.aged


def less(*a, share, **how):
    base = whole(*a, **how)

    def of(year):
        return {k: v * share if k == "pet" else v for k, v in base(year).items()}

    of.evaporation = base.evaporation
    return of


def main(store, lines, share):
    dry_years.aged = lambda *a, **how: less(*a, share=float(share), **how)
    x, y = dry_years.PLACES["midland"]
    box = (x - dry_years.HALF, y - dry_years.HALF, x + dry_years.HALF, y + dry_years.HALF)
    for start, model, when in ((0, "hadcm3", "today"), (dry_years.AGE, "hadcm3_fine", "9,700 BP finer")):
        i = dry_years.index(store, lines, box, start, model, "sun")
        print(f"midland {when}, {share} of what the air asks: years nil for elm {np.mean(i < 0.84):.2f}, beech, oak, ash, birch {np.mean(i < 0.75):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
