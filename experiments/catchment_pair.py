"""Forest and moor side by side at Balquhidder: how much more water the forest should use, before the measured balance is read (catchment_pair.yaml).

uv run python experiments/catchment_pair.py out/balquhidder

Cells stand for the two catchments, north of Loch Voil: Kirkton (forest) and Monachyle (moor). Average climate of 1981 to 2010; the measured years are 1983 to 1989.
Forest cover of the measured catchment is taken as 40 %, conifer; the rest, and all of Monachyle, as grass."""

import sys
from pathlib import Path

import numpy as np

from wold.engine import Engine
from wold.engine.site import read

CELLS = {"Kirkton": [(x, y) for x in (252500, 253500) for y in range(722500, 728500, 1000)], "Monachyle": [(x, y) for x in (246500, 247500) for y in range(722500, 727500, 1000)]}
FOREST = 0.40

if __name__ == "__main__":
    store = Path(sys.argv[1])
    points = [(k, float(x), float(y)) for k, v in CELLS.items() for x, y in v]
    p, f = read([store] * len(points), points)
    at = {k: np.array([q[0] == k for q in points]) for k in CELLS}
    average = {k: f[k][None] for k in ("tas", "pr", "pet")}
    used = {}
    for cover in ("grass", "forest", "conifer"):
        e = Engine(p, ["detailed"], ["off"], ["off"], cover=cover)
        for y in range(30):
            if y == 20:
                before = e.books.copy()
            e.year(average)
        used[cover] = (e.books - before)[0, :, 1:3].sum(-1) / 10
    for k, m in at.items():
        print(f"{k}: rain {f['pr'][m].sum(-1).mean():.0f}, potential evaporation {f['pet'][m].sum(-1).mean():.0f} mm; " + ", ".join(f"{c} uses {v[m].mean():.0f}" for c, v in used.items()))
    moor = used["grass"][at["Monachyle"]].mean()
    for c in ("forest", "conifer"):
        kirkton = (FOREST * used[c] + (1 - FOREST) * used["grass"])[at["Kirkton"]].mean()
        print(f"{c}: Kirkton {kirkton:.0f}, Monachyle {moor:.0f}, difference {kirkton - moor:+.0f} mm a year")
