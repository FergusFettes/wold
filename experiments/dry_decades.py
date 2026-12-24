"""Peat with one dry decade in each century (dry_decades.yaml).

uv run python experiments/dry_decades.py IN.npz [SQUARES]     IN from peat_nation.py prepare"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import peat_nation as pn

from wold.history.peat import BOG_M, START, bogs

SHORT = 0.0, 0.15, 0.30


def spell(at, short: float):
    """`at` with rain down by `short` in one decade of each century, and made up in the rest."""
    which = np.random.default_rng(5).integers(0, 10, START // 100 + 1)

    def then(age):
        k, dry = at(age), which[int(age - 1) // 100] == int(age - 1) % 100 // 10
        return {"tas": k["tas"], "pr": k["pr"] * (1 - short if dry else 1 + short / 9), "pet": k["pet"][:1]}

    return then


def one(args):
    path, s, short, wastes = args
    p, at = pn.take(np.load(path), s)
    return bogs(p, spell(at, short), 1, 10, 10, drowned=True, roots=True, wastes=wastes, **pn.month(20))[0][:, 0]


def main(path: str, squares: str = "300") -> None:
    n = len(np.load(path)["at"])
    s = np.sort(np.random.default_rng(3).permutation(n)[: int(squares)])
    ways = [(short, wastes) for wastes in (False, True) for short in SHORT]
    with ProcessPoolExecutor(2) as pool:
        got = dict(zip(ways, pool.map(one, [(path, s, *w) for w in ways]), strict=True))
    for (short, wastes), peat in got.items():
        on = peat >= BOG_M
        ever, last, base = on.any(0), on[-1], got[0.0, wastes][-1]
        begun = np.quantile((START - 100 * (on.argmax(0) + 1))[ever], [0.9, 0.5, 0.1])
        both = last & (base >= BOG_M)
        print(f"rain down {short:.0%}, {'wastes' if wastes else 'as now'}: bogs {last.mean():.1%}, {np.median(peat[-1][last]):.2f} m, "
              f"{np.median(peat[-1][both] / base[both]) - 1:+.1%} beside no dry decade; begun {begun[0]:,.0f}, {begun[1]:,.0f} and {begun[2]:,.0f} years ago, first tenth, middle, last; "
              f"bogs once and not today {(ever & ~last).sum() / ever.sum():.1%}; went back under 0.1 m at some time {((on[:-1] & ~on[1:]).any(0)).sum() / ever.sum():.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
