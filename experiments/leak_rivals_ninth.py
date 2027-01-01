"""Share of a year's litter loss in months under 0 degrees by the snow rule, and the frost test beside it (leak_rivals.yaml, ninth round).

uv run python experiments/leak_rivals_ninth.py CORES.csv     CORES: the build half"""

import contextlib
import io
import sys

import numpy as np

from leak_rivals_cores import read, slope
from leak_rivals_eighth import law
from leak_rivals_kept import MILD, SNOW, grown
from wold.history import peat


def winter(months, on):
    """Share of rot at first, both plants by their growth, in the months `on`, %."""
    rot = sum(a * k * q ** (np.maximum(months, SNOW) / 10) / (q ** (np.maximum(peat.MER_BLEUE, SNOW) / 10)).mean() for a, k, q in peat.PLANTS)
    return 100 * (rot * on).sum(-1) / rot.sum(-1)


def main(path):
    with contextlib.redirect_stdout(io.StringIO()):
        c = read(path)
    t, top, y = c["mean"], c["top"], c["gain"]
    for name, g in (("snow rule", grown(t, top)), ("frost test, rot by air warmth", law(t, top, frost=False)), ("eighth round", law(t, top))):
        print(f"{name}: all {slope(t, g):+.1f}, over 4 degrees {slope(t, g, t > MILD):+.1f}, level {np.median(g) / np.median(y):.2f}")
    months = t[:, None] + (top - t)[:, None] * np.sin(2 * np.pi * (np.arange(12) - 3) / 12)
    share, long = winter(months, months <= 0), winter(months, ~np.isin(np.arange(12), (5, 6, 7)))
    for name, on in (("under -3 degrees", t < -3), ("-3 to 1", (t >= -3) & (t < 1)), ("1 to 4", (t >= 1) & (t <= MILD)), ("over 4", t > MILD)):
        print(f"{name}, {on.sum()} sites: months under 0 {np.median((months <= 0).sum(1)[on]):.0f}, their share of loss {np.median(share[on]):.0f} %; September to May {np.median(long[on]):.0f} %")
    print(f"Mer Bleue's warmth: {(peat.MER_BLEUE <= 0).sum()} months, {winter(peat.MER_BLEUE, peat.MER_BLEUE <= 0):.0f} %")


if __name__ == "__main__":
    main(*sys.argv[1:])
