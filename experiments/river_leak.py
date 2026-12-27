"""How much of winter's water goes down through the ground, by what the ground is, told by rivers (river_leak.yaml).

uv run python experiments/river_leak.py basins TO.csv            what lies in each basin; reads no flow
uv run python experiments/river_leak.py fetch PART DIR           daily flows of the gauges of a part, Environment Agency, Open Government Licence v3
uv run python experiments/river_leak.py score BASINS.csv DIR     fits on build; with test flows in DIR, scores them too"""

import csv
import io
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
from floods_basins import NX, RES, TOP, gather
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from wold import hub
from wold.sources.ground import DRIFT_UNITS, ROCK_UNITS
from wold.store import fetch as tiles

ROOT = Path(__file__).parents[1]
API = "https://environment.data.gov.uk/hydrology/id/measures/{}/readings.csv?min-date=2000-10-01&max-date=2020-09-30&_limit=20000"
DRIFTS = {"till": ("till", "clayey_till", "other_diamicton"), "gravel and sand": ("glaciofluvial_sand_gravel", "river_terrace", "blown_sand", "raised_beach_marine_terrace")}
ROCKS = {"chalk and limestone": ("chalk", "limestone"), "soft sandstone": ("permo_triassic_sandstone", "unconsolidated_tertiary"),
         "clay and mudstone": ("mudstone_shale", "mercia_mudstone", "tertiary_clay", "soft_clay", "evaporite_bearing", "siltstone_heterolithic")}
KINDS = [*DRIFTS, *ROCKS, "hard rock", "other drift"]
WINTER, FULL = (12, 1, 2), 0.9


def kinds(drift, rock):
    """The kind of ground by its drift, and by its rock where no drift is mapped; codes of KINDS."""
    out = np.full(drift.shape, KINDS.index("hard rock"))
    for k, units in ROCKS.items():
        out[np.isin(rock, [ROCK_UNITS.index(u) for u in units])] = KINDS.index(k)
    out[drift > 0] = KINDS.index("other drift")
    for k, units in DRIFTS.items():
        out[np.isin(drift, [DRIFT_UNITS.index(u) for u in units])] = KINDS.index(k)
    return out


def basins(to: str) -> None:
    d = hub.data()
    with np.load(d.rivers) as n:
        cell, down, km2 = n["cell"], n["down"], n["area_km2"].astype(float)
    row, col = cell // NX, cell % NX
    x, y, above = col * RES + RES / 2, TOP - row * RES - RES / 2, np.zeros(len(cell))
    np.add.at(above, down[down >= 0], km2[down >= 0])
    own = np.maximum(km2 - above, 0.0)
    f = tiles((0, 0, 660_000, TOP), "open", d.store).fields
    kind = kinds(*(np.nan_to_num(f[k]).astype(int) for k in ("drift_unit", "rock_unit")))
    here = kind[np.clip((row * RES // 1000).astype(int), 0, kind.shape[0] - 1), np.clip((x // 1000).astype(int), 0, kind.shape[1] - 1)]
    share = [gather(down, own * (here == i)) / km2 for i in range(len(KINDS))]
    size = {r["id"]: float(r["km2"]) for r in csv.DictReader(open(ROOT / "checks/data/flood_basins.csv"))}
    tree, rows = cKDTree(np.c_[x, y]), []
    for g in csv.DictReader(open(ROOT / "checks/data/flood_gauges.csv")):
        if g["part"] != "sealed" and g["id"] in size:
            near = np.array(tree.query_ball_point([float(g["easting"]), float(g["northing"])], 1000), int)
            i = near[np.abs(np.log(km2[near] / size[g["id"]])).argmin()]
            if abs(np.log(km2[i] / size[g["id"]])) < np.log(1.05):
                rows.append({"id": g["id"], "part": g["part"], "km2": round(km2[i], 1), **{k: round(float(s[i]), 3) for k, s in zip(KINDS, share, strict=True)}})
    with open(to, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for part in ("build", "test"):
        v = np.array([[r[k] for k in KINDS] for r in rows if r["part"] == part])
        print(part, len(v), "basins; over half of one kind:", {k: int(n) for k, n in zip(KINDS, (v > 0.5).sum(0), strict=True)})


def one(g: dict, to: Path) -> None:
    for wait in (5, 30, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(API.format(g["measure"]), headers={"User-Agent": "python"}), timeout=90) as r:
                text = r.read().decode()
            break
        except OSError as e:
            if wait is None:
                return print("failed", g["id"], e, flush=True)
            time.sleep(wait)
    (to / f"{g['id']}.csv").write_text("".join(f"{q['date']},{float(q['value']):.4g}\n" for q in csv.DictReader(io.StringIO(text)) if q["value"] and q.get("quality") not in ("Suspect", "Missing")))


def fetch(part: str, to: str) -> None:
    Path(to).mkdir(parents=True, exist_ok=True)
    want = [g for g in csv.DictReader(open(ROOT / "checks/data/flood_gauges.csv")) if g["part"] == part and not (Path(to) / f"{g['id']}.csv").exists()]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda g: one(g, Path(to)), want))
    print(part, len(want), "asked for;", len(list(Path(to).glob("*.csv"))), "there")


def slow(q: np.ndarray) -> np.ndarray:
    """Slow flow of each day: a line through the turning points of five-day lows (Institute of Hydrology 1980)."""
    n = len(q) // 5
    five = q[: 5 * n].reshape(n, 5)
    low, at = five.min(1), five.argmin(1) + 5 * np.arange(n)
    turn = np.flatnonzero((0.9 * low[1:-1] < low[:-2]) & (0.9 * low[1:-1] < low[2:])) + 1
    return np.minimum(np.interp(np.arange(len(q)), at[turn], low[turn]), q) if len(turn) > 1 else np.full(len(q), np.nan)


def winter(path: Path, km2: float) -> tuple[float, float] | None:
    """Winter's flow and slow flow, mm a day, over winters with FULL of their days."""
    rows = [r.split(",") for r in path.read_text().split()]
    if len(rows) < 1000:
        return None
    day = np.array([date.fromisoformat(d).toordinal() for d, _ in rows])
    q = np.full(day.max() - day.min() + 1, np.nan)
    q[day - day.min()] = [float(v) * 86.4 / km2 for _, v in rows]
    got = []
    for y in range(2000, 2020):
        a, b = (date(y, 10, 1).toordinal() - day.min(), date(y + 1, 5, 1).toordinal() - day.min())
        if a < 0 or b > len(q) or np.isfinite(q[a:b]).mean() < FULL:
            continue
        v = q[a:b]
        v = np.interp(np.arange(len(v)), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)])
        on = np.isin([date.fromordinal(int(k + a + day.min())).month for k in range(len(v))], WINTER)
        got.append((v[on].mean(), slow(v)[on].mean()))
    got = np.array(got)
    return tuple(got[np.isfinite(got).all(1)].mean(0)) if len(got) >= 5 else None


def score(table: str, flows: str) -> None:
    rows = []
    for r in csv.DictReader(open(table)):
        p = Path(flows) / f"{r['id']}.csv"
        w = winter(p, float(r["km2"])) if p.exists() else None
        if w and w[0] > 0:
            rows.append((r["part"], int(r["id"]) // 1000, [float(r[k]) for k in KINDS], w[1] / w[0], w[1], w[0]))
    part, area, x, y, mm, all_mm = (np.array(v) for v in zip(*rows, strict=True))
    b = part == "build"
    fit = lambda on, v: nnls(x[on], v[on])[0]  # noqa: E731
    print(f"{b.sum()} build gauges, winter flow {np.median(all_mm[b]):.1f} mm a day in the middle, slow share {np.median(y[b]):.2f}")
    rng, areas = np.random.default_rng(0), np.unique(area[b])
    draws = [np.concatenate([np.flatnonzero(b & (area == a)) for a in rng.choice(areas, len(areas))]) for _ in range(1000)]
    s, m = (np.array([nnls(x[i], v[i])[0] for i in draws]) for v in (y, mm))
    print("kind of ground: slow share of winter flow [nine in ten, whole areas redrawn]; slow flow, mm a day")
    for i, k in enumerate(KINDS):
        print(f"  {k:22}{fit(b, y)[i]:.2f} [{np.quantile(s[:, i], 0.05):.2f} to {np.quantile(s[:, i], 0.95):.2f}]   {fit(b, mm)[i]:.2f} [{np.quantile(m[:, i], 0.05):.2f} to {np.quantile(m[:, i], 0.95):.2f}]")
    gap = s[:, KINDS.index("chalk and limestone")] - s[:, KINDS.index("till")]
    print(f"chalk and limestone over till: {np.median(gap):.2f} [{np.quantile(gap, 0.05):.2f} to {np.quantile(gap, 0.95):.2f}]")
    out = np.concatenate([np.abs(x[b & (area == a)] @ fit(b & (area != a), y) - y[b & (area == a)]) for a in areas])
    flat = np.concatenate([np.abs(np.median(y[b & (area != a)]) - y[b & (area == a)]) for a in areas])
    print(f"areas left out: mean miss {out.mean():.3f}, one number {flat.mean():.3f}, {out.mean() / flat.mean():.2f} of it")
    if (~b).any():
        e, one_ = np.abs(x[~b] @ fit(b, y) - y[~b]), np.abs(np.median(y[b]) - y[~b])
        print(f"{(~b).sum()} test gauges: mean miss {e.mean():.3f}, one number {one_.mean():.3f}, {e.mean() / one_.mean():.2f} of it")


if __name__ == "__main__":
    {"basins": basins, "fetch": fetch, "score": score}[sys.argv[1]](*sys.argv[2:])
