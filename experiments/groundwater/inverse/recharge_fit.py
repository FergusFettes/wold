"""Fits the hidden hills, blind but for the share where a control is told it.
uv run python experiments/groundwater/inverse/recharge_fit.py SEEN.npz TOLD.npz RANGES.npz     TOLD holds `f` alone

RANGES: (hills, on time or part late, what is taken of the recharge, readings, what is foretold, (fits, least, middle, most))."""
import sys

import numpy as np
from recharge import first, keep, second

TAKEN = "share told, on time", "all arrives, on time", "share unknown, on time", "share unknown, part late"
READINGS = "flow alone", "and 10 m", "and 60 m", "60 m and yield +-0.02"
FORETOLD = "day 30", "day 35, same share", "day 35, share changed unawares", "day 35, any share", "day 35, any share, 60 m read on day 32"


def row(pair):
    lo, hi = pair
    return [len(lo), lo.min(), np.median((lo + hi) / 2), hi.max()] if len(lo) else [0, np.nan, np.nan, np.nan]


def main(seen, told, to):
    s, f = np.load(seen), np.load(told)["f"]
    out = np.zeros((len(f), 2, 4, 4, 5, 4))
    for i in range(len(f)):
        for d in (0, 1):
            for j, how in enumerate(({"f": f[i], "late": False}, {"f": 1., "late": False}, {"late": False}, {"late": True})):
                h = s["head"][i, d]
                for r, read in enumerate(({}, {"head10": h[:, 0]}, {"head60": h[:, 1]}, {"head60": h[:, 1], "extra": {"yield": s["sy_told"][i]}})):
                    k = keep(s["flow"][i, d], **how, **read)
                    same = row(second(k))
                    out[i, d, j, r] = row(first(k)), same, same, row(second(k, True)), row(second(k, True, s["after"][i, d, 1]))
    np.savez(to, ranges=out)


if __name__ == "__main__":
    main(*sys.argv[1:])
