"""Ranges beside answers. uv run python experiments/groundwater/inverse/recharge_score.py RANGES.npz ANSWERS.npz"""
import sys

import numpy as np
from recharge_fit import FORETOLD, READINGS, TAKEN


def main(ranges, answers):
    r, a = np.load(ranges)["ranges"], np.load(answers)
    names = a["names"]
    # what truth each forecast is held to: the first rain, then the second with the same share or another
    truth = np.stack([a["first"], a["second"][..., 0], *[a["second"][..., 1]] * 3], axis=-1)
    n = int((names != "drawn").sum())
    for d, made in enumerate(("ALL ON TIME", "PART LATE")):
        print(f"\n{made}, 120 drawn hills: fitted; range holds the truth; median width; median and 90th miss of the middle, cm")
        for t, what in enumerate(FORETOLD):
            print(f" {what} (median truth {np.median(truth[n:, d, t]):.2f})")
            for j, taken in enumerate(TAKEN):
                if t >= 3 and j < 2:
                    continue  # a known or full share is known for the second rain too
                for q, read in enumerate(READINGS):
                    x, y = r[n:, d, j, q, t], truth[n:, d, t]
                    ok = x[:, 0] > 0
                    miss = abs(x[ok, 2] - y[ok])
                    if ok.any():
                        print(f"   {taken:25} {read:22} {ok.sum():3} {((x[:, 1] <= y) & (y <= x[:, 3])).sum():3} {np.median(x[ok, 3] - x[ok, 1]):7.2f} {np.median(miss):6.2f} {np.percentile(miss, 90):6.2f}")
                    else:
                        print(f"   {taken:25} {read:22}   0")
    print("\nNAMED, 60 m well: range (truth); day 30, then day 35 same share, then any share with day 32 read")
    for i in range(n):
        print(f" {names[i]}, share {a['f'][i]:.2f} then {a['f2'][i]:.2f}")
        for d, made in enumerate(("on time", "part late")):
            for j in (0, 2, 3):
                cells = []
                for t in (0, 1, 4) if j else (0, 1):
                    c, lo, _, hi = r[i, d, j, 2, t]
                    y = truth[i, d, t]
                    cells.append(f"{lo:.2f}-{hi:.2f} ({y:.2f}){'' if lo <= y <= hi else ' MISS'}" if c else "NONE FITS")
                print(f"   {made:9} {TAKEN[j]:25}", "; ".join(cells))


if __name__ == "__main__":
    main(*sys.argv[1:])
