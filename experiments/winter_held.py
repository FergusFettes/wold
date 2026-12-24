"""The share of each square whose subsoil holds the winter's rain up, from measured conductivities, against gleyed soil in the build pits (winter_held.yaml).

uv run python experiments/winter_held.py STORE LINES LANDIS_FOLDER"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from perched import by_pit, ground, kept, kind, shares
from pits_gley import NEAR_CM, WINTER, ahead, water
from scipy.stats import norm, rankdata

from wold.engine.site import read_cells
from wold.history.guard import BRITAIN
from wold.history.start import to_channel
from wold.sources.ground import DRIFT_FLOW, DRIFT_UNITS, ROCK_UNITS
from wold.store import fetch

DAYS = 121.25  # December to March
MUD, CLAY = (0.003, 0.01, 0.03), (7.8e-5, 2.0e-4, 3.6e-3)
DOWN = {k: DRIFT_FLOW[k] for k in ("till", "other_diamicton", "brickearth", "head_colluvium", "alluvium")} | {"clayey_till": (1.2e-3, 2.5e-3, 6.8e-3)} | dict.fromkeys(
    ("mercia_mudstone", "mudstone_shale", "siltstone_heterolithic", "coal_bearing"), MUD) | dict.fromkeys(("soft_clay", "tertiary_clay"), CLAY)
HELD = ("glaciolacustrine", "lacustrine", "marine_estuarine", "peat")


def held(unit, spare) -> np.ndarray:
    """The share of ground of each unit that lets down less than `spare`, mm a day."""
    out = np.isin(unit, HELD).astype(float)
    for k, (low, middle, high) in DOWN.items():
        on = unit == k
        out[on] = norm.cdf(np.log(np.maximum(spare[on], 1e-6) / 1000 / middle) / (np.log(high / low) / 2 / norm.ppf(0.75)))
    return out


def main(store: str, lines: str, folder: str) -> None:
    f = fetch(BRITAIN, "open", store).fields
    at, rows = ground(kept(Path(folder)), f)
    deep, half = by_pit(rows)
    yes = np.array([r["DGLEY"] for r in rows], float) <= NEAR_CM
    r, c = at.T
    drift, rock = (np.array(n)[np.nan_to_num(f[k][r, c]).astype(int)] for n, k in ((DRIFT_UNITS, "drift_unit"), (ROCK_UNITS, "rock_unit")))
    unit = kind(drift, rock)
    spare = (f["pr"][r, c][:, WINTER].sum(1) - f["pet"][r, c][:, WINTER].sum(1)) / DAYS
    rule = held(unit, spare)
    learnt = {}
    for name, what in (("tight share, learnt", deep < 999), ("gleyed share, learnt", yes)):
        learnt[name] = np.zeros(len(rows))
        for h in (0, 1):
            s = shares(unit[half != h], what[half != h])
            learnt[name][half == h] = [s.get(k, s[""]) for k in unit[half == h]]
    p, g = read_cells(store, BRITAIN, at[:, 0], at[:, 1])
    now = np.nansum(p.area * np.minimum(water(replace(p, to_channel=to_channel(lines, at)), g), 20), 1)
    print(f"{len(rows)} pits, {yes.mean():.2f} gleyed; spare rain {np.quantile(spare, [0.1, 0.5, 0.9]).round(1)} mm a day; the rule's mean share {rule.mean():.2f}")
    square = np.array([int(x["EAST_NSI"] // 20000) * 1000 + int(x["NORTH_NSI"] // 20000) for x in rows])
    where, rng = [np.flatnonzero(square == b) for b in np.unique(square)], np.random.default_rng(0)
    again = [np.concatenate([where[i] for i in rng.integers(len(where), size=len(where))]) for _ in range(300)]
    scores = {"the rule": rule, "the rule at the middle rain": held(unit, np.full(len(rows), np.median(spare))), "winter rain alone": spare, **learnt, "wold's depth now": -now}
    scores |= {f"{k}, ranks added to wold's depth": rankdata(v) + rankdata(-now) for k, v in list(scores.items())[:1] + list(learnt.items())}
    for k, v in scores.items():
        print(f"  {k:55s} {ahead(v, yes):.3f}  {np.quantile([ahead(v[i], yes[i]) for i in again], [0.05, 0.95]).round(3)}")
    off = []
    for k in sorted(np.unique(unit), key=lambda k: -(unit == k).sum()):
        on = unit == k
        if on.sum() >= 50:
            off.append(abs(rule[on].mean() - yes[on].mean()))
        if on.sum() >= 20:
            print(f"    {k:30s} {on.sum():4d} pits: rule {rule[on].mean():.2f}, gleyed {yes[on].mean():.2f}, tight layer {(deep[on] < 999).mean():.2f}")
    print(f"  off by kind, 50 pits or more: {np.median(off):.2f} at the middle of {len(off)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
