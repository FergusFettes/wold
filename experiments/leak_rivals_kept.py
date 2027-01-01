"""Growth law against warmth, judged once on dated cores abroad. Prints slopes, level and pass or fail, and nothing of any core (leak_rivals.yaml, seventh round).

uv run python experiments/leak_rivals_kept.py CORES.csv [old]     CORES: the librarian's table, made by peat-gain-sum.py and peat-gain-warmth.py; `old`: wold's growth and rot as they stand

Set here and NOT frozen: the law fails its third mark on the build half, so the kept half is not to be read with it."""

import contextlib
import io
import sys

import numpy as np

from leak_rivals_cores import MADE, TIDY, gain, read, slope

STEEP = 0.044  # a degree, of growth at 5 degrees: middle of the two moss slopes that can be told, 0.024 (Bengtsson 2020) and 0.063 (Moore 1989); other plants take it too. Wold's level kept at 7 degrees
WATER, AGE = 0.10, 8000  # m, middle of the yearly means of eight living bogs abroad; years, one for every core, for the table holds none
SLOPE, LEVEL, MILD, LEAST = (0.0, 15.0), (2 / 3, 4 / 3), 4.0, 6  # % a degree; wold over cores; degrees; fewest sites for a slope


def growth(t, steep=STEEP):
    return MADE(TIDY) * np.maximum(1 + steep * (t - 5), 0) / (1 + steep * (TIDY - 5))


def main(path, law="new", water=WATER, steep=STEEP):
    with contextlib.redirect_stdout(io.StringIO()):
        c = read(path)
    t, y = c["mean"], c["gain"]
    g = gain(t, c["top"], float(water), AGE, **({} if law == "old" else {"growth": lambda q: growth(q, float(steep)), "plant": True}))
    bare, mild = int((g < 0.5).sum()), t > MILD
    marks = {}
    s = slope(t, g, g >= 0.5) if (g >= 0.5).sum() >= LEAST else np.nan
    marks["1 slope, all sites"] = (f"wold {s:+.1f} % a degree, cores {slope(t, y):+.1f}; wold bare at {100 * bare / len(t):.0f} % of sites", bare == 0 and SLOPE[0] <= s <= SLOPE[1])
    level = np.median(g) / np.median(y)
    marks["2 level"] = (f"wold {level:.2f} of the cores' middle", LEVEL[0] <= level <= LEVEL[1])
    i, rng = np.flatnonzero(mild), np.random.default_rng(1)
    if len(i) < LEAST:
        marks["3 slope over 4 degrees"] = ("too few sites", False)
    else:
        lo, hi = np.quantile([slope(t[j], y[j]) for j in (rng.choice(i, len(i)) for _ in range(1000)) if np.ptp(t[j]) > 0], (0.05, 0.95))
        m = slope(t, g, mild) if (g[mild] > 0).sum() >= LEAST else np.nan
        marks["3 slope over 4 degrees"] = (f"wold {m:+.1f} % a degree, cores {lo:+.1f} to {hi:+.1f}", lo <= m <= hi)
    for name, (said, ok) in marks.items():
        print(f"{name}: {said}: {'PASS' if ok else 'FAIL'}")
    print("ALL:", "PASS" if all(ok for _, ok in marks.values()) else "FAIL")


if __name__ == "__main__":
    main(*sys.argv[1:])
