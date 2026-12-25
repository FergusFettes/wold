"""The share of each square whose subsoil holds the winter's rain up, from measured conductivities, against gleyed soil in the build pits (winter_held.yaml).

uv run python experiments/winter_held.py STORE LINES LANDIS_FOLDER"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from perched import by_pit, ground, kept, kind, shares
from pits_gley import NEAR_CM, WINTER, ahead, water
from scipy.stats import norm, rankdata

from wold import held_up
from wold.engine.held import SPREAD, SUBSOIL
from wold.engine.site import read_cells
from wold.history.guard import BRITAIN
from wold.history.start import to_channel
from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
from wold.store import fetch

DAYS = 122.0  # December to March, as the engine counts them

def subsoil(unit, spare, times: float = 1.0) -> np.ndarray:
    """The share of each unit's ground whose subsoil lets down less than `spare`, mm a day."""
    out = np.zeros(len(unit))
    for k, middle in SUBSOIL.items():
        on = unit == k
        out[on] = norm.cdf(np.log(np.maximum(spare[on], 1e-6) / 1000 / middle / times) / SPREAD)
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
    rule = np.nan_to_num(held_up(f["drift_unit"][r, c], f["rock_unit"][r, c], f["pr"][r, c], f["pet"][r, c], subsoil=False))  # none held where the ground is not known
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
    slow = {t: 1 - (1 - rule) * (1 - subsoil(unit, spare, t)) for t in (1 / 3, 1.0, 3.0)}
    assert np.allclose(slow[1.0], np.nan_to_num(held_up(f["drift_unit"][r, c], f["rock_unit"][r, c], f["pr"][r, c], f["pet"][r, c])))
    print("  with the subsoil too, a third as fast, as measured, three times as fast: share", {round(t, 2): round(float(v.mean()), 2) for t, v in slow.items()})
    half_pull = np.nan_to_num(held_up(f["drift_unit"][r, c], f["rock_unit"][r, c], f["pr"][r, c], f["pet"][r, c], gradient=0.5))
    known = np.isfinite(f["pr"]).all(-1) & np.isfinite(f["pet"]).all(-1)
    every = [np.nanmean(held_up(f["drift_unit"][known], f["rock_unit"][known], f["pr"][known], f["pet"][known], gradient=v)) for v in (1.0, 0.5)]
    print(f"  pulled down by half its weight: share {half_pull.mean():.2f} of the pits; all Britain {every[0]:.2f} to {every[1]:.2f}")
    even = np.repeat(np.median(spare) * DAYS / 4, 12 * len(rows)).reshape(-1, 12)
    scores = {"the rule": rule, "the rule with the subsoil": slow[1.0], "the same at half the pull": half_pull, "the rule at the middle rain": np.nan_to_num(held_up(f["drift_unit"][r, c], f["rock_unit"][r, c], even, 0 * even, subsoil=False)), "winter rain alone": spare, **learnt, "wold's depth now": -now}
    scores |= {f"{k}, ranks added to wold's depth": rankdata(v) + rankdata(-now) for k, v in list(scores.items())[:2] + list(learnt.items())}
    for k, v in scores.items():
        print(f"  {k:55s} {ahead(v, yes):.3f}  {np.quantile([ahead(v[i], yes[i]) for i in again], [0.05, 0.95]).round(3)}")
    print("  gleyed share by kind, all build pits:", {str(k): round(float(v), 2) for k, v in shares(unit, yes).items()})
    off = []
    for k in sorted(np.unique(unit), key=lambda k: -(unit == k).sum()):
        on = unit == k
        if on.sum() >= 50:
            off.append([abs(v[on].mean() - yes[on].mean()) for v in (rule, slow[1.0], half_pull)])
        if on.sum() >= 20:
            print(f"    {k:30s} {on.sum():4d} pits: rule {rule[on].mean():.2f}, with the subsoil {slow[1.0][on].mean():.2f}, at half the pull {half_pull[on].mean():.2f}, gleyed {yes[on].mean():.2f}, tight layer {(deep[on] < 999).mean():.2f}")
    print(f"  off by kind, 50 pits or more: {np.median(off, 0).round(2)} at the middle of {len(off)}, {np.mean(off, 0).round(3)} on average, without and with the subsoil, and at half the pull")


if __name__ == "__main__":
    main(*sys.argv[1:])
