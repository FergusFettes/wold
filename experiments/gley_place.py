"""How well gleyed soil can be told from the kind of ground and the slope at the pit itself (gley_place.yaml). Build pits only.

uv run python experiments/gley_place.py STORE LINES LANDIS_FOLDER     (half a minute; WOLD_RAW_PATH set)"""

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from perched import by_pit, ground, kept
from pits_gley import NEAR_CM, ahead, water
from scipy.optimize import minimize
from scipy.stats import norm, rankdata

from wold import held_up
from wold.engine import Engine
from wold.engine.held import SPREAD, WINTER
from wold.engine.params import DAYS
from wold.engine.site import read_cells
from wold.history.guard import BRITAIN
from wold.grid import Grid
from wold.history.start import to_channel
from wold.sources import Raw
from wold.sources.terrain import os_terrain50
from wold.store import fetch


def learnt(x: np.ndarray, yes: np.ndarray, half: np.ndarray) -> np.ndarray:
    """A logistic score of each pit by weights learnt on the other half."""
    x = np.c_[np.ones(len(x)), (x - x.mean(0)) / x.std(0)]
    out = np.empty(len(x))
    for h in (0, 1):
        on = half != h
        loss = lambda w, a=x[on], y=yes[on]: np.logaddexp(0, -(2 * y - 1) * (a @ w)).mean() + 1e-4 * (w @ w)  # noqa: E731
        out[~on] = x[~on] @ minimize(loss, np.zeros(x.shape[1])).x
    return out


def even_cut(score, yes) -> float:
    """The share found where as many of the others are left alone."""
    cuts = np.quantile(score, np.linspace(0, 1, 400))
    return max(min((score[yes] >= c).mean(), (score[~yes] < c).mean()) for c in cuts)


def lie(rows) -> tuple[np.ndarray, np.ndarray]:
    """From 50 m terrain: the mean slope within 100 m of each pit, degrees, and its height over the mean ground within 500 m, m."""
    raw, steep, over = Raw([Path(p) for p in os.environ["WOLD_RAW_PATH"].split(":")]), np.empty(len(rows)), np.empty(len(rows))
    for i, r in enumerate(rows):
        x, y = (round(float(r[k]) / 50) * 50 for k in ("EASTING", "NORTHING"))
        z = os_terrain50(raw, Grid("EPSG:27700", 50, x - 550, y - 550, x + 550, y + 550))  # 22 by 22 pixels, the pit where the middle four meet
        gy, gx = np.gradient(z, 50)
        steep[i] = np.nanmean(np.degrees(np.arctan(np.hypot(gx, gy)))[9:13, 9:13])
        over[i] = np.nanmean(z[10:12, 10:12]) - np.nanmean(z)
    return steep, over


def drains(p, g, held: np.ndarray, degrees: np.ndarray, way: np.ndarray, loose_m: float = 0.3) -> np.ndarray:
    """The chance that a spot is wet in winter: that its ground holds the spare rain up, and that the loose soil cannot carry it down the slope."""
    k = (Engine(p, ["off"], ["off"], ["off"])._hyd[..., 0] * p.area).sum(-1) / p.area.sum(-1) / 1000  # m a day
    spare = np.maximum((g["pr"] - g["pet"])[:, WINTER].sum(-1), 0) / (DAYS * len(WINTER)) / 1000
    carries = k * loose_m * np.tan(np.radians(np.maximum(degrees, 0.1))) / way
    return held * norm.cdf(np.log(np.maximum(spare, 1e-9) / carries) / SPREAD)


def main(store: str, lines: str, folder: str) -> None:
    f = fetch(BRITAIN, "open", store).fields
    at, rows = ground(kept(Path(folder)), f)
    slope = np.array([np.nan if r["SLOPE"] is None else float(r["SLOPE"]) for r in rows])
    ok = np.isfinite(slope) & (slope >= 0) & (slope < 90)
    print(f"{len(rows)} pits, {(~ok).sum()} without a slope; slopes at a tenth, half and nine tenths {np.quantile(slope[ok], [0.1, 0.5, 0.9])}")
    at, rows, slope = at[ok], [r for r, k in zip(rows, ok, strict=True) if k], slope[ok]
    _, half = by_pit(rows)
    yes = np.array([r["DGLEY"] for r in rows], float) <= NEAR_CM
    r, c = at.T
    rule = np.nan_to_num(held_up(f["drift_unit"][r, c], f["rock_unit"][r, c], f["pr"][r, c], f["pet"][r, c]))
    p, g = read_cells(store, BRITAIN, r, c)
    deep = np.log(np.nansum(p.area * np.clip(water(replace(p, to_channel=to_channel(lines, at)), g), 0.05, 20), 1))
    flat, square = np.log1p(slope), np.log1p(np.nan_to_num(g["slope"]))
    sets = {"held_up": (rule,), "the pit's slope": (flat,), "held_up, the pit's slope": (rule, flat, rule * flat), "held_up, the square's slope": (rule, square, rule * square),
            "held_up, the pit's slope, wold's depth": (rule, flat, rule * flat, deep), "all, and spare rain and the square's slope": (rule, flat, rule * flat, deep, square, (g["pr"] - g["pet"]).sum(-1))}
    steep, over = lie(rows)
    r_ = lambda v: rankdata(v) / len(v)  # noqa: E731
    way = np.nan_to_num(to_channel(lines, at), nan=500.0)
    one = drains(p, g, rule, steep, np.maximum(way, 50.0))
    free = {"drained by its slope": one, "drained by its slope, and wold's depth": r_(one) + r_(-deep), "ranks added": r_(rule) + r_(-steep), "ranks added, and wold's depth": r_(rule) + r_(-steep) + r_(-deep)}
    steep, over = np.log1p(steep), np.sign(over) * np.log1p(np.abs(over))
    print(f"  the terrain's slope against the surveyor's: correlation {np.corrcoef(steep, flat)[0, 1]:.2f}")
    sets |= {"the terrain's slope": (steep,), "the place over its neighbours": (over,), "held_up, terrain's slope and place": (rule, steep, rule * steep, over), "and wold's depth": (rule, steep, rule * steep, over, deep)}
    where = np.array([int(x["EAST_NSI"] // 20000) * 1000 + int(x["NORTH_NSI"] // 20000) for x in rows])
    of, rng = [np.flatnonzero(where == b) for b in np.unique(where)], np.random.default_rng(0)
    again = [np.concatenate([of[i] for i in rng.integers(len(of), size=len(of))]) for _ in range(200)]
    for k, x in sets.items():
        s = learnt(np.column_stack(x), yes, half)
        print(f"  {k:45s} rank {ahead(s, yes):.3f} {np.quantile([ahead(s[i], yes[i]) for i in again], [0.05, 0.95]).round(3)}, of both at the best cut {even_cut(s, yes):.2f}")
    print("without a weight from the pits; then of the gleyed found, and of the others left alone, where 40, 45 and 50 % of pits are called wet")
    for k, s in free.items():
        cuts = [(s >= np.quantile(s, 1 - v)) for v in (0.4, 0.45, 0.5)]
        print(f"  {k:45s} rank {ahead(s, yes):.3f} {np.quantile([ahead(s[i], yes[i]) for i in again], [0.05, 0.95]).round(3)}  " + "  ".join(f"{c[yes].mean():.2f} {(~c[~yes]).mean():.2f}" for c in cuts))


if __name__ == "__main__":
    main(*sys.argv[1:])
