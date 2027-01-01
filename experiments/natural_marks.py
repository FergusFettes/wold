"""Deep peat each nation held before cutting, drains, forest and gullies, over what it holds now; and the marks for a Britain without them (natural_marks.yaml). Nothing wold grows is read.

PYTHONPATH and WOLD_RAW_PATH as pits_scots.py. uv run python experiments/natural_marks.py DARTMOOR"""

import csv
import sys

import numpy as np

# three numbers are least, likely, most
CUT = {
    "England": (0.019, 0.13, 0.40),
    "Wales": (0.0, 0.07, 0.20),
    "Scotland": (0.0, 0.03, 0.10),
}  # ground cut until it was deep no more, over the deep peat left
DRAINED = {"England": 0.152, "Wales": 0.035, "Scotland": 0.135}  # of the peat
GULLIED = {"England": 0.128, "Wales": 0.0025, "Scotland": 0.140}
FOREST = {"England": 0.104, "Wales": 0.106, "Scotland": 0.171}
DRAINS = (1.4, 5.0, 12.0)  # cm gone
GULLY = (0.0, 0.125, 0.35)  # of gullied ground that is gully
TREES = ((0.05, 0), (0.13, 0), (0, 30.0))  # share of the depth gone, or cm
MARK = {
    "England": (1.4, 2.4, 3.4),
    "Wales": (2.5, 3.3, 4.5),
    "Scotland": (20.0, 23.0, 28.0),
}  # %, as the land is
HILLS = {
    "England": (0.31, 0.48, 0.65),
    "Wales": (1, 1, 1),
    "Scotland": (1, 1, 1),
}  # of the mark that is neither fen nor lowland bog
LINE = {"England": 40, "Wales": 40, "Scotland": 50}  # cm


def main(dartmoor):
    with np.load("checks/data/peat_depth.npz") as q:
        d = q["depth"][q["part"] == 1]
    d = d * (1 if np.nanmedian(d) > 10 else 100)
    for n, line in LINE.items():
        deep = d[d > line]
        under = lambda share, cm: np.mean(deep * (1 - share) - cm <= line)  # noqa: E731, B023
        out = []
        for j in range(3):
            parts = (
                DRAINED[n] * under(0, DRAINS[j]),
                GULLIED[n] * GULLY[j],
                FOREST[n] * under(*TREES[j]),
            )
            f = (1 + CUT[n][j]) / (1 - sum(parts))
            out.append((f, MARK[n][j] * (1 + HILLS[n][j] * (f - 1)), CUT[n][j], *parts))
        for text, v in zip(("least", "likely", "most"), out, strict=True):
            print(
                f"  {n}, {text}: {v[0]:.2f} times (cut {100 * v[2]:.1f} %, drains {100 * v[3]:.1f}, gullies {100 * v[4]:.1f}, forest {100 * v[5]:.1f}); mark {v[1]:.1f} %"
            )
    r = list(csv.DictReader(open(dartmoor)))
    z, s = (np.array([float(v[k]) for v in r]) for k in ("depth", "Slope_5m"))
    flat, steep = (
        np.median(z[(s >= a) & (s < b) & (z >= 10)]) for a, b in ((0, 3), (7, 10))
    )
    for text, a, b in (
        ("as it is", 0, 0),
        ("1 m cut from all the flat ground", 100, 0),
        ("0.3 m cut from all the slopes", 0, 30),
        ("both", 100, 30),
    ):
        print(
            f"  Dartmoor, peat at 7 to 10 degrees over that at 0 to 3, {text}: {(steep + b) / (flat + a):.2f}"
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
