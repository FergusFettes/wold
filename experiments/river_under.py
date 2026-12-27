"""How much the ground lets down in winter, by its drift, the rock under it, and the rain: rivers, second and last try (river_under.yaml).

uv run python experiments/river_under.py basins TO.csv                what lies in each basin and winter's spare rain; reads no flow
uv run python experiments/river_under.py known BASINS.csv             does the fit find leaks that are known? Made-up flows
uv run python experiments/river_under.py score BASINS.csv DIR         flows by river_leak.py fetch; fits on build, scores test if its flows are there"""

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from floods_basins import NX, RES, TOP, gather
from river_leak import DRIFTS, winter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from wold import hub
from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
from wold.store import fetch as tiles

ROOT = Path(__file__).parents[1]
OPEN = ("chalk", "limestone", "permo_triassic_sandstone", "unconsolidated_tertiary")
SOFT = ("mercia_mudstone", "tertiary_clay", "soft_clay", "evaporite_bearing")
KINDS = ["open rock", "till over open rock", "till over other rock", "soft clay", "old or hard rock", "gravel and sand", "other drift"]
STRIP = 205_000  # m, a sixth of the country's length


def kinds(drift, rock):
    """The kind of ground, a code of KINDS, from codes of drift and rock."""
    def among(v, names, units):
        return np.isin(v, [units.index(u) for u in names])
    open_ = among(rock, OPEN, ROCK_UNITS)
    bare = np.select([open_, among(rock, SOFT, ROCK_UNITS)], [0, 3], 4)
    return np.select([among(drift, DRIFTS["till"], DRIFT_UNITS), among(drift, DRIFTS["gravel and sand"], DRIFT_UNITS), drift > 0], [np.where(open_, 1, 2), 5, 6], bare)


def basins(to: str) -> None:
    d = hub.data()
    def strip(y):
        f = tiles((0, y, 660_000, y + STRIP), "open", d.store).fields
        spare = np.maximum((np.asarray(f["pr"], float) - np.asarray(f["pet"], float))[..., [11, 0, 1]].sum(-1), 0) / 90
        return kinds(*(np.nan_to_num(f[k]).astype(int) for k in ("drift_unit", "rock_unit"))), spare
    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(strip, range(0, TOP, STRIP)))[::-1]  # north first
    kind, spare = (np.concatenate(v) for v in zip(*got, strict=True))
    with np.load(d.rivers) as n:
        cell, down, km2 = n["cell"], n["down"], n["area_km2"].astype(float)
    row, col = cell // NX, cell % NX
    x, y, above = col * RES + RES / 2, TOP - row * RES - RES / 2, np.zeros(len(cell))
    np.add.at(above, down[down >= 0], km2[down >= 0])
    own = np.maximum(km2 - above, 0.0)
    at = np.clip((row * RES // 1000).astype(int), 0, kind.shape[0] - 1), np.clip((x // 1000).astype(int), 0, kind.shape[1] - 1)
    share = [gather(down, own * (kind[at] == i)) / km2 for i in range(len(KINDS))]
    known = np.isfinite(spare[at])
    rain = gather(down, own * np.where(known, spare[at], 0)) / np.maximum(gather(down, own * known), 1e-9)
    place = {g["id"]: g for g in csv.DictReader(open(ROOT / "checks/data/flood_gauges.csv"))}
    tree, rows = cKDTree(np.c_[x, y]), []
    for b in csv.DictReader(open(ROOT / "checks/data/leak_basins.csv")):
        g = place[b["id"]]
        near = np.array(tree.query_ball_point([float(g["easting"]), float(g["northing"])], 1000), int)
        i = near[np.abs(np.log(km2[near] / float(b["km2"]))).argmin()]
        rows.append({"id": b["id"], "part": b["part"], "km2": b["km2"], "spare": round(float(rain[i]), 3), **{k: round(float(s[i]), 3) for k, s in zip(KINDS, share, strict=True)}})
    with open(to, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def told(leak, x, w):
    """Slow share of winter flow: each kind lets down L of w mm a day at the rate w L / (w + L), all of a little rain and at most L of much."""
    return (x * (leak / (leak + w[:, None]))).sum(1)


def fit(x, w, y):
    """The leak of each kind, mm a day, by least squares."""
    return np.exp(least_squares(lambda p: told(np.exp(p), x, w) - y, np.full(x.shape[1], 0.5), bounds=(np.log(0.01), np.log(300))).x)


def read(table: str):
    rows = list(csv.DictReader(open(table)))
    return rows, np.array([[float(r[k]) for k in KINDS] for r in rows]), np.array([float(r["spare"]) for r in rows]), np.array([r["part"] == "build" for r in rows]), np.array([int(r["id"]) // 1000 for r in rows])


def known(table: str) -> None:
    _, x, w, b, _ = read(table)
    true, rng = np.array([12, 3, 0.7, 0.5, 2.5, 8, 1.0]), np.random.default_rng(0)
    got = np.array([fit(x[b], w[b], told(true, x[b], w[b]) + rng.normal(0, 0.1, b.sum())) for _ in range(100)])
    print("a miss of 0.1 on each gauge; leak put in, then found, tenths of 100 tries")
    for k, t, q in zip(KINDS, true, np.quantile(got, [0.1, 0.5, 0.9], axis=0).T, strict=True):
        print(f"  {k:22}{t:5.1f}   {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}")
    for part, on in (("build", b), ("test", ~b)):
        print(part, on.sum(), "spare rain", np.quantile(w[on], [0, 0.5, 1]).round(1), {k: f"{v:.2f}, {n} over half" for k, v, n in zip(KINDS, x[on].mean(0), (x[on] > 0.5).sum(0), strict=True)})


def score(table: str, flows: str) -> None:
    rows, x, w, b, area = read(table)
    got = [winter(p, float(r["km2"])) if (p := Path(flows) / f"{r['id']}.csv").exists() else None for r in rows]
    on = np.array([g is not None and g[0] > 0 for g in got])
    y = np.array([g[1] / g[0] if o else np.nan for g, o in zip(got, on, strict=True)])
    b, t, all_ = b & on, ~b & on, np.ones((len(w), 1))
    ways = {"ground and rain": lambda f, s: told(fit(x[f], w[f], y[f]), x[s], w[s]), "rain alone": lambda f, s: told(fit(all_[f], w[f], y[f]), all_[s], w[s]), "one number": lambda f, s: np.full(s.sum(), np.median(y[f]))}
    areas, rng = np.unique(area[b]), np.random.default_rng(0)
    draws = np.array([fit(x[i], w[i], y[i]) for i in (np.concatenate([np.flatnonzero(b & (area == a)) for a in rng.choice(areas, len(areas))]) for _ in range(300))])
    print(f"{b.sum()} build gauges; leak, mm a day [nine in ten, whole areas redrawn]")
    for k, v, q in zip(KINDS, fit(x[b], w[b], y[b]), np.quantile(draws, [0.05, 0.95], axis=0).T, strict=True):
        print(f"  {k:22}{v:6.2f} [{q[0]:.2f} to {q[1]:.2f}]")
    miss = {k: np.mean(np.concatenate([np.abs(f(b & (area != a), b & (area == a)) - y[b & (area == a)]) for a in areas])) for k, f in ways.items()}
    print("areas left out, mean miss:", {k: round(float(v), 3) for k, v in miss.items()}, f"{miss['ground and rain'] / miss['one number']:.2f} of one number's")
    if t.any():
        miss = {k: np.mean(np.abs(f(b, t) - y[t])) for k, f in ways.items()}
        print(f"{t.sum()} test gauges, mean miss:", {k: round(float(v), 3) for k, v in miss.items()}, f"{miss['ground and rain'] / miss['one number']:.2f} of one number's, {miss['ground and rain'] / miss['rain alone']:.2f} of rain's")


if __name__ == "__main__":
    {"basins": basins, "known": known, "score": score}[sys.argv[1]](*sys.argv[2:])
