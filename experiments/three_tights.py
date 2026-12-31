"""The three rules for tight ground beside each other on the same squares (experiments/three_tights.yaml). No well, soil or peat map is read.

uv run python experiments/three_tights.py STORE LINES     under a minute"""

import itertools
import sys

import numpy as np
from scipy.stats import spearmanr

from wold.engine.held import WINTER, held_up, lets_through, perch_shares
from wold.history.guard import BRITAIN
from wold.history.start import places
from wold.sources.ground import BEDROCK, DRIFT_UNITS, ROCK_UNITS, SUPERFICIAL
from wold.store import fetch

NAMES = ("bogs", "subsoil", "slope")
HALF = 0.5


def rules(store, lines):
    """At land squares: by `history.start`, 0 or 1; by `held_up`, a share of ground; by `perch_shares`, the share over its two tighter layers, none on bare chalk, as `site.perched` has it."""
    f = fetch(BRITAIN, "open", store).fields
    ok = (np.nan_to_num(f["land_fraction"]) >= 0.9) & np.isfinite(f["pet_sun"]).all(-1) & np.isfinite(f["slope"])
    r, c = np.nonzero(ok)
    v = {k: f[k][r, c] for k in ("drift_unit", "rock_unit", "pr", "pet_sun")}
    p, _ = places(store, r, c, lines, pet=v["pet_sun"].astype(float))
    second = held_up(v["drift_unit"], v["rock_unit"], v["pr"], v["pet_sun"])
    bed, sup = (np.nan_to_num(f[k][r, c]).astype(int) for k in ("bedrock_class", "superficial_class"))
    third = np.where(lets_through([BEDROCK[k] for k in bed], [SUPERFICIAL[k] for k in sup]), 0.0, perch_shares(p.slope[:, 0])[:2].sum(0))
    keep = np.isfinite(second)
    rock, drift = (np.nan_to_num(v[k]).astype(int) for k in ("rock_unit", "drift_unit"))
    under = np.where(drift == DRIFT_UNITS.index("none_mapped"), "bare " + np.array(ROCK_UNITS)[rock].astype(object), np.array(DRIFT_UNITS)[drift].astype(object))
    spare = (v["pr"].astype(float) - v["pet_sun"])
    out = {"rain": v["pr"].sum(-1).astype(float), "deg": np.degrees(np.arctan(p.slope[:, 0])), "far": p.to_channel, "winter": spare[:, WINTER].sum(-1), "under": under, "north": 1229 - r, "east": c}
    return np.stack([p.tight[:, 0].astype(float), second, third])[:, keep], {k: x[keep] for k, x in out.items()}, len(r)


def line(name, on, x):
    y = x[:, on]
    says = y > HALF
    apart = [100 * (says[i] != says[j]).mean() for i, j in itertools.combinations(range(3), 2)]
    print(f"  {name:34} {on.sum():7,} " + " ".join(f"{v:5.2f}" for v in y.mean(1)) + "   " + " ".join(f"{v:5.0f}" for v in apart))


if __name__ == "__main__":
    x, g, n = rules(*sys.argv[1:3])
    says = x > HALF
    print(f"{x.shape[1]:,} squares of land, of {n:,} (the rest have no rock or drift named). Order: {', '.join(NAMES)}")
    print("rank likeness", {f"{NAMES[i]}, {NAMES[j]}": round(float(spearmanr(x[i], x[j])[0]), 2) for i, j in itertools.combinations(range(3), 2)})
    print("all three say, % of squares (yes: over half the ground)")
    for k in itertools.product((True, False), repeat=3):
        print("  " + " ".join(f"{n} {'tight' if v else 'open '}" for n, v in zip(NAMES, k, strict=True)), f"{100 * (says == np.array(k)[:, None]).all(0).mean():5.1f}")
    print("mean share that is tight by each; % of squares where bogs and subsoil, bogs and slope, subsoil and slope say different things")
    line("all", np.ones(x.shape[1], bool), x)
    for a, b in ((0, 800), (800, 1500), (1500, 9999)):
        line(f"rain {a} to {b} mm", (g["rain"] >= a) & (g["rain"] < b), x)
    for a, b in ((0, 2), (2, 5), (5, 10), (10, 90)):
        line(f"slope {a} to {b} degrees", (g["deg"] >= a) & (g["deg"] < b), x)
    kinds, count = np.unique(g["under"].astype(str), return_counts=True)
    for k in kinds[np.argsort(-count)][:16]:
        line(k, g["under"] == k, x)
    print("squares of 100 km where they part most often (over 1,000 squares of land): south-west corner, km")
    box = g["north"] // 100 * 10 + g["east"] // 100
    for i, j in itertools.combinations(range(3), 2):
        far = sorted(((100 * (says[i] != says[j])[box == b].mean(), b) for b in np.unique(box) if (box == b).sum() > 1000), reverse=True)[:4]
        print(f"  {NAMES[i]}, {NAMES[j]}: " + ", ".join(f"{b % 10 * 100} {b // 10 * 100} ({v:.0f} %)" for v, b in far))
    print("ground to measure: a kind of ground in a square of 100 km (300 squares or more), by how many squares part; % of them, and mean share tight by bogs, subsoil, slope")
    for i, j in itertools.combinations(range(3), 2):
        apart, rows = says[i] != says[j], []
        for b in np.unique(box):
            for k in np.unique(g["under"][box == b].astype(str)):
                on = (box == b) & (g["under"] == k)
                if on.sum() >= 300:
                    rows.append((int(apart[on].sum()), k, b, 100 * apart[on].mean(), x[:, on].mean(1).round(2)))
        print(f"  {NAMES[i]}, {NAMES[j]}: " + "; ".join(f"{k} at {b % 10 * 100} {b // 10 * 100}: {n:,} ({v:.0f} %; {' '.join(map(str, m))})" for n, k, b, v, m in sorted(rows, key=lambda r: -r[0])[:6]))
