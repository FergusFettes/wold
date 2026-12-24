"""July of the climates through time beside July from midges in three British lakes, each as a change from its own 5,000 to 8,000 BP (trace_climate.yaml). Nothing is fitted.
uv run python experiments/past_midges.py FOLDER     the Temp12k files (Kaufman et al. 2020)"""

import sys
from pathlib import Path

import numpy as np

from wold.history.climate import MODELS, _between, changes
from wold.sources import Raw

LAKES = {"Lochnagar28.Dalton.2005": (325200, 785800), "Lochnagar30.Dalton.2005": (325200, 785800), "TalkinTarn.Langdon.2004": (354500, 558900), "BiglandTarn.Barber.2013": (335500, 482700)}
SPANS = ((0, 500), (500, 2000), (2000, 3500), (3500, 5000), (5000, 6500), (6500, 8000), (8000, 9400), (9400, 10500), (10500, 11600))
x, y = (np.array(v, float) for v in zip(*LAKES.values(), strict=True))
raw = Raw.default(download=False)
july = {m: changes(x, y, raw, m)[0][:, 6] for m in MODELS}
off = {m: [] for m in MODELS}
for i, name in enumerate(LAKES):
    rows = [v.split("\t") for v in (Path(sys.argv[1]) / f"{name}.txt").read_text(errors="replace").splitlines() if v and v[0] != "#"]
    a, t = rows[0].index(next(c for c in rows[0] if c.startswith("age"))), rows[0].index(next(c for c in rows[0] if c.startswith("temperature")))
    v = np.array([(float(r[a]), float(r[t])) for r in rows[1:] if r[a] and r[t]])
    v = v[(v[:, 0] < 11_700) & (np.abs(v[:, 1]) < 100)]
    now = {m: np.array([_between(july[m][:, i], max(b, 0)) for b in v[:, 0]]) for m in MODELS}
    base = (v[:, 0] >= 5000) & (v[:, 0] < 8000)
    print(f"\n{name}: {len(v)} samples, {base.sum()} in the base\n{'BP':>14s}{'n':>4s}{'midges':>8s}" + "".join(f"{m:>13s}" for m in MODELS))
    if base.sum() < 3:
        base = np.ones(len(v), bool)
        print("  too few in the base: from the mean of all its samples")
    for low, high in SPANS:
        s = (v[:, 0] >= low) & (v[:, 0] < high)
        if s.any():
            d = v[s, 1].mean() - v[base, 1].mean()
            e = {m: now[m][s].mean() - now[m][base].mean() for m in MODELS}
            print(f"{low:6,d}-{high:6,d} {s.sum():4d}{d:+8.1f}" + "".join(f"{e[m]:+13.1f}" for m in MODELS))
