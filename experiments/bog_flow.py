"""What the conductivity of bog peat below its loose top does to the water of open bog: 4.4e-10 m/s, as Morris et al. 2022 give it for the wettest climates, against 28 times that,
the same equation without that term. Squares are bogs of the national store by the engine's own rule; no measured level is read.

uv run python experiments/bog_flow.py STORE     (seconds)"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from wold.engine import Engine
from wold.engine.params import VALUE
from wold.engine.site import read_cells
from wold.store import fetch, load_manifest

store = Path(sys.argv[1])
b = load_manifest(store, "open")["bounds"]
f = fetch(b, "open", store).fields
on = np.nan_to_num(f["site_fraction[class]"])[..., 1:].sum(-1) > 0.9
rows, cols = np.nonzero(on & np.isfinite(f["pr"]).all(-1) & (f["pr"].sum(-1) > f["pet"].sum(-1)))
some = np.random.default_rng(1).choice(len(rows), 8000, replace=False)
rows, cols = rows[some], cols[some]
p, field = read_cells(store, b, rows, cols)
pick = np.flatnonzero(np.asarray(p.bog).reshape(len(rows), -1).any(1))
pick = np.random.default_rng(1).choice(pick, min(400, len(pick)), replace=False)
p, field = read_cells(store, b, rows[pick], cols[pick])
w = {k: np.asarray(field[k], float)[None] for k in ("tas", "pr", "pet")}
kept = VALUE["bog_k"]
for way in (100.0, 300.0, 1000.0):  # mean distance to a channel, m
    deep = {}
    for times in (1, 28):
        VALUE["bog_k"] = kept * times
        e = Engine(replace(p, to_channel=np.full(len(pick), way)), ["detailed"], ["simple"], ["off"], cover="grass")
        for _ in range(6):
            out = e.year(w)
        deep[times] = out["water_depth"][0][np.broadcast_to(np.asarray(p.bog).reshape(len(pick), -1), out["water_depth"].shape[1:3])]
        deep[times] = deep[times][np.isfinite(deep[times]).all(-1)]
    VALUE["bog_k"] = kept
    d = deep[28] - deep[1]
    print(f"{way:4.0f} m: mean depth {deep[1].mean():.3f} to {deep[28].mean():.3f} m, deepest month {deep[1].max(1).mean():.3f} to {deep[28].max(1).mean():.3f}; nine habitats in ten move under {np.quantile(np.abs(d.mean(1)), 0.9):.4f} m, most {np.abs(d).max():.3f}; {len(d)} habitats")
