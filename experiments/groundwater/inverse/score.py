"""Sets the fits' ranges beside the answers. uv run python experiments/groundwater/inverse/score.py RANGES.npz ANSWERS.npz"""
import sys

import numpy as np

WAYS = "stream alone", "and shallow well", "and deep well"


def main(ranges, answers):
    r, a = np.load(ranges)["ranges"], np.load(answers)
    late, names = a["late"], a["names"]
    for k, sy in enumerate(("Sy known", "Sy unknown")):
        print(f"\n{sy}: candidates (hills) kept; range and middle, cm, for the unseen head")
        for i in range(5):
            print(f" {names[i]}: truth {late[i]:.2f}")
            for j, way in enumerate(WAYS):
                n, hills, lo, mid, hi = r[i, k, j]
                print(f"   {way:17}", "NONE FITS" if not n else f"{n:.0f} ({hills:.0f}); {lo:.2f} to {hi:.2f}, middle {mid:.2f}, {'holds' if lo <= late[i] <= hi else 'MISSES'} the truth")
        q, t = r[5:, k], late[5:, None]
        fits = q[:, :, 0] > 0
        both = fits.all(axis=1)
        holds = (q[:, :, 2] <= t) & (t <= q[:, :, 4])
        print(f" 120 drawn hills. Fitted {fits.sum(axis=0)}; range holds the truth {holds.sum(axis=0)}")
        print(f"   on the {both.sum()} fitted all three ways: median width {np.round(np.median(np.ptp(q[both][:, :, 2:5:2], axis=2), axis=0), 3)}, median miss of the middle {np.round(np.median(abs(q[both, :, 3] - t[both]), axis=0), 3)}, 90th {np.round(np.percentile(abs(q[both, :, 3] - t[both]), 90, axis=0), 3)}; median hills left {np.median(q[both, :, 1], axis=0)}")
    print("\nplain guess, the drawn hills' own mean:", round(late[5:].mean(), 2), "median miss", round(np.median(abs(late[5:] - late[5:].mean())), 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
