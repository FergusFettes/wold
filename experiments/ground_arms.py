"""The ground's parts, changed one at a time, for "which part matters most" (ground_arms.yaml): is each switch read, and what does it move before any tree is grown?

uv run python experiments/ground_arms.py STORE LINES.npz IN.npz NATION.npz XMIN YMIN SIDE [START=6000 [ARM ...]]     WOLD_RAW_PATH set; metres; under a minute for 50 km"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from wold.exchange import Dealt, MapGround, aged
from wold.history.grown import Grown
from wold.sources import Raw

ARMS = yaml.safe_load(Path(__file__).with_name("ground_arms.yaml").read_text())["arms"]
YEARS, COVER = 12, 0.6


def ground(arm, store, lines, inputs, nation, box, start, years=YEARS):
    """MapGround as the arm says; its keys are those of ground_arms.yaml."""
    raw, g = Raw.default(download=False), MapGround(store, box)
    rows, columns = g.at[0] + g.grid.y0, g.at[1] + g.grid.x0
    model = arm.get("climate", "hadcm3")
    base = (lambda year: {k: g.fields[k] for k in ("tas", "pr", "pet")}) if model == "today" else aged(store, box, g.at, start, model=model)
    grown = Grown.read(inputs, nation, rows, columns, start)
    if arm.get("bog") == "none":
        grown = replace(grown, bog=np.zeros_like(grown.bog))
    return MapGround(store, box, 1, Dealt(raw, rows, columns, g.fields["dtr"], base, years), arm.get("water_steps", 4), grown,
                     lines if arm.get("rivers", True) else None, **arm.get("mapground", {}))


def main(store, lines, inputs, nation, x, y, side, start="6000", *only):
    box, first = (int(x), int(y), int(x) + int(side), int(y) + int(side)), None
    for name, arm in ARMS.items():
        if only and name not in only and name != "usual":
            continue
        g = ground(arm or {}, store, lines, inputs, nation, box, int(start))
        for year in range(YEARS):
            f = g.forcing(range(year, year + 1))
            g.accept(year, {"crown_cover": np.full((*g.grid.shape, len(g.classes)), COVER, "f4")})
        w = f["site_fraction"][0] * np.array([not k.treeless for k in g.classes])
        of = lambda v: float((v * w).sum() / w.sum())  # noqa: B023, E731
        got = {"degree days over 5": float(f["gdd5"][0][g.at].mean()), "rain, mm": float(f["pr"][0][g.at].sum(-1).mean()), "drought index": of(f["aet_pet_tm"][0]), "summer water, m, 3 at most": of(np.minimum(f["water_depth"][0][..., 5:8].mean(-1), 3)),
               "ground under 0.3 m in summer, %": 100 * of(f["water_depth"][0][..., 5:8].mean(-1) < 0.3), "poor in nitrogen, %": 100 * of(f["n_avail"][0] < 1e5), "its kg N": of(np.where(f["n_avail"][0] < 1e5, f["n_avail"][0], 0)) / max(of(f["n_avail"][0] < 1e5), 1e-9), "base status": of(f["base_status"][0])}
        first = first or got
        print(f"{name:14s}" + "; ".join(f"{k} {v:.4g} ({v - first[k]:+.3g})" for k, v in got.items()))


if __name__ == "__main__":
    main(*sys.argv[1:])
