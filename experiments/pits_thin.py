"""Share of wet Scottish ground with 10 cm of peat and with a metre: the pits already looked at (pits_scots.yaml) and wold's Britains on the same squares. Sums only.

Same paths as pits_scots.py. uv run --with scikit-learn python experiments/pits_thin.py RANGE OWN NAME..."""

import json
import sys
from pathlib import Path

import numpy as np
import pits_scots as ps
from scipy.stats import norm

LINES = (10, 70, 100)
LIKELY = ((0.023 + 0.0175, 9.0), (0.135, 0.05), (0.171, 0.05))
MOST = ((0.025 + 0.049, 9.0), (0.135, 0.12), (0.171, 0.3))


def shares(deep, free, scatter=ps.SCATTER, lost=()):
    """% of the ground at each line, as single holes would read it, after `lost` (share of ground, m gone)."""
    x = scatter * norm.ppf((np.arange(41) + 0.5) / 41) - scatter**2 / 2
    hole = deep[..., None] * np.exp(x)
    at = lambda gone: np.array(  # noqa: E731
        [
            np.average(
                np.nanmean(
                    np.where(np.isnan(hole), np.nan, 100 * (hole - gone) >= line),
                    (1, 2),
                ),
                weights=free,
            )
            for line in LINES
        ]
    )
    whole = at(0.0)
    return 100 * (whole + sum(s * (at(g) - whole) for s, g in lost))


def main(folder, own, *names):
    p, z = ps.grown(folder, own, names)
    free, ids = p["free"], p["now"].tolist()
    got = ps.pits(json.loads((Path(own) / "pits-raw.json").read_text()), ids)
    rng = np.random.default_rng(3)
    for rule in ps.RULES:
        v = np.array([ps.depth(got[j], rule) for j in ids], float)
        text = []
        for line in (10, 100):
            on = (v >= line).astype(float)
            lo, hi = np.quantile(ps.again(on, free, p["at"], rng), (0.05, 0.95))
            text.append(
                f"{line} cm or more {100 * np.average(on, weights=free):.0f} % ({100 * lo:.0f} to {100 * hi:.0f})"
            )
        print(f"  pits, {rule}: " + "; ".join(text))
    for name in names:
        for text, kw in {
            "by area": {"scatter": 0.0},
            "as holes read it": {},
            "after the worst loss": {"lost": ps.LOST},
            "after the likely loss, natural_marks.yaml": {"lost": LIKELY},
            "after the most of it": {"lost": MOST},
            "the same, holes scattered by 1.0": {"lost": ps.LOST, "scatter": 1.0},
        }.items():
            a, c, b = np.mean([shares(z[name, s], free, **kw) for s in ps.SEEDS], 0)
            print(
                f"  {name}, {text}: 10 cm {a:.0f} %, 70 cm {c:.0f} %, a metre {b:.0f} %"
            )


if __name__ == "__main__":
    main(*sys.argv[1:])
