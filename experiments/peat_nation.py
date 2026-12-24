"""wold's peat over all Britain, 11,700 years at 1 km (peat_nation.yaml). The run itself is wold.history.nation, `wold peat`; its commands work from here too.

uv run python experiments/peat_nation.py clock IN.npz century|month     ground moved every century against every ten years, 400 squares"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wold.history.guard import BRITAIN as BRITAIN  # noqa: PLC0414, others here take it from this file
from wold.history.nation import ARMS, main, month, take
from wold.history.nation import ground_before as ground_before
from wold.history.peat import BOG_M, START, bogs


def timed(args):
    path, every, years, seed, steps = args
    z, t = np.load(path), time.time()
    p, at = take(z, np.sort(np.random.default_rng(3).permutation(len(z["at"]))[:400]))
    return bogs(p, at, len(ARMS), every, years, seed, **month(steps))[0], time.time() - t


CLOCKS = {  # years between moves of the ground, years of water at each, weather, steps a month; the first is the truth
    "century": ((10, 10, 0, 20), (10, 10, 1, 20), (10, 3, 0, 20), (100, 20, 0, 20), (100, 10, 0, 20), (100, 10, 1, 20), (100, 5, 0, 20)),
    "finer": ((100, 20, 0, 40), (100, 20, 0, 20), (100, 20, 0, 80)),
    "month": ((100, 20, 0, 20), (100, 20, 0, 10), (100, 20, 0, 4), (100, 20, 0, 2), (100, 20, 1, 4)),
}


def clock(path: str, which: str) -> None:
    ways = [(path, *w) for w in CLOCKS[which]]
    with ProcessPoolExecutor(len(ways)) as pool:
        got = list(pool.map(timed, ways))
    truth = got[0][0]
    for (_, every, years, seed, steps), (peat, s) in zip(ways, got, strict=True):
        a, b = peat[-1] >= BOG_M, truth[-1] >= BOG_M
        both, first = a & b, lambda v: START - 100 * (v >= BOG_M).argmax(0)
        off = np.abs(peat[-1][both] / truth[-1][both] - 1)
        print(f"every {every}, {years} years of water, weather {seed}, {steps} steps a month: {s:.0f} s; bogs {a.mean(1).round(3)} for {b.mean(1).round(3)}, alike {np.mean(a == b):.1%}; depth {np.median(peat[-1][a]):.2f} m, off by {np.median(off):.1%}, nine in ten under {np.quantile(off, 0.9):.1%}; start off by {np.quantile(np.abs(first(peat) - first(truth))[both], 0.9):.0f} years at nine in ten", flush=True)


if __name__ == "__main__":
    clock(*sys.argv[2:]) if sys.argv[1:2] == ["clock"] else main(sys.argv[1:])
