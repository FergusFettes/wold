"""What the river checks share: the national network, and gauges put on it."""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from wold.rivers import Network

# checks/data/network.txt names the national network in use, by its content: python -m wold.rivers out/rivers makes one and prints its name.
NETWORK = Path(__file__).parents[1] / "out/rivers" / (Path(__file__).parent / "data/network.txt").read_text().strip()
LICENCE = "Data from the UK National River Flow Archive, under its own terms: not to be passed on; Open Government Licence v3 (land, rivers, weather)"
# The survey's page says its dimensions "are intended to provide context for these habitat surveys. They should not be used for other purposes."
SURVEY_LICENCE = "Open Government Licence v3 (River Habitat Survey, © Environment Agency copyright and/or database right 2025; land, rivers, weather)"
# The archive's terms do not let its flows be passed on, so git holds only where the gauges are. experiments/split_gauges.py writes the flows here.
FLOWS = Path(__file__).parents[1] / "data/raw/nrfa"
NEAR_M, ALIKE = 1500.0, 1.5  # landsim's nrfa_skill.py: the pixel within 1.5 km that drains most nearly the gauge's area, if within a factor of 1.5


def _rows(data, name: str, part: str, value: str) -> list[dict]:
    path = data.file(f"{name}_sealed.csv" if part == "sealed" else f"{name}.csv")
    rows = [r for r in csv.DictReader(open(path)) if r["part"] == part]
    if not any(r[value] for r in rows):
        raise FileNotFoundError(f"{path}: values are left out. Run its split script in experiments/ with --release")
    return rows


@lru_cache(maxsize=1)
def network() -> Network:
    if not NETWORK.exists():
        raise FileNotFoundError(f"{NETWORK}: run python -m wold.rivers {NETWORK.parent}")
    return Network.load(NETWORK)


def _flows(data, part: str) -> list[dict]:
    """The gauges of a part with their flows."""
    path = FLOWS / ("river_flows_sealed.csv" if part == "sealed" else "river_flows.csv")
    if not path.exists():
        raise FileNotFoundError(f"{path}: flows are not kept in git. Run experiments/split_gauges.py" + (" with --release" if part == "sealed" else ""))
    flow = {r["id"]: r for r in csv.DictReader(open(path))}
    places = csv.DictReader(open(data.file("river_gauges_sealed.csv" if part == "sealed" else "river_gauges.csv")))
    return [r | flow[r["id"]] for r in places if r["part"] == part]


def gauges(data, n: Network, part: str) -> tuple[dict, np.ndarray, int]:
    """The gauges of a part that lie on the network, as columns; their pixels; and how many were given."""
    rows = _flows(data, part)
    g = {k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows]) for k in rows[0] if k != "part"}
    big = np.flatnonzero(n.area_km2 > g["area_km2"].min() / ALIKE)
    tree, at = cKDTree(np.c_[n.x[big], n.y[big]]), np.full(len(rows), -1)
    for i, near in enumerate(tree.query_ball_point(np.c_[g["easting"], g["northing"]], NEAR_M)):
        if near:
            c = big[near]
            miss = np.abs(np.log(n.area_km2[c] / g["area_km2"][i]))
            at[i] = c[miss.argmin()] if miss.min() <= np.log(ALIKE) else -1
    on = at >= 0
    return {k: v[on] for k, v in g.items()}, at[on], len(rows)


def months(part: str, ids) -> np.ndarray | None:
    """Mean flow of each calendar month at the gauges, (gauges, 12), or None without the archive's file (experiments/monthly_flows.py)."""
    path = FLOWS / f"monthly_{part}.csv"
    if not path.exists():
        return None
    total = {}
    for r in csv.DictReader(open(path)):
        total.setdefault((int(r["id"]), int(r["month"][5:]) - 1), []).append(float(r["m3s"]))
    return np.array([[np.mean(total.get((int(i), m), np.nan)) for m in range(12)] for i in ids])


def beside(data, ids, tell) -> dict:
    """`tell(on)`, a dict of numbers, again on the rivers without towns, on those under 800 mm of rain, and on those that are both: told beside the score
    on all rivers, never in its place. checks/data/below_towns.csv says which are which, from open maps alone (experiments/built_share.py)."""
    kind = {int(r["id"]): (r["below_towns"] == "1", r["dry"] == "1") for r in csv.DictReader(open(data.file("below_towns.csv")))}
    known = np.array([int(i) in kind for i in ids])
    if not known.any():
        return {"without_towns": "no list for this part"}
    town, dry = np.array([kind.get(int(i), (False, False)) for i in ids]).T
    sets = {"without_towns": known & ~town, "under_800_mm": known & dry, "under_800_mm_without_towns": known & dry & ~town}
    out = {k: {"n": int(on.sum())} | (tell(on) if on.any() else {}) for k, on in sets.items()}
    out["without_towns"] |= {"left_out": int((known & town).sum())} | ({"not_listed": int((~known).sum())} if not known.all() else {})
    return out


def factor(model, seen) -> np.ndarray:
    """How many times too large or too small, always 1 or more."""
    return np.exp(np.abs(np.log(np.asarray(model) / np.asarray(seen))))


def survey(data, n: Network, part: str) -> tuple[dict, np.ndarray, int]:
    """River Habitat Survey sites of a part, their pixels and how many were given. The nearest pixel within 100 m is the site's, unless
    a river of another size (by more than ALIKE in drained area) runs within 200 m: near a join it is not clear which was measured."""
    rows = _rows(data, "river_survey", part, "width_m")
    s = {k: np.array([float(r[k]) for r in rows]) for k in ("x", "y", "month", "bankfull_m", "width_m", "depth_m")} | {"at": np.array([r["at"] for r in rows])}
    xy, at = np.c_[n.x, n.y], np.full(len(rows), -1)
    here = np.c_[s["x"], s["y"]]
    for i, near in enumerate(cKDTree(xy).query_ball_point(here, 200.0)):
        if near:
            near = np.array(near)
            away = np.hypot(*(xy[near] - here[i]).T)
            c = near[away.argmin()]
            if away.min() <= 100 and np.abs(np.log(n.area_km2[near] / n.area_km2[c])).max() <= np.log(ALIKE):
                at[i] = c
    on = at >= 0
    return {k: v[on] for k, v in s.items()}, at[on], len(rows)


def in_month(n: Network, at, month) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flow of the month, mean flow and slope at each site."""
    return n.flow[at, month.astype(int) - 1], n.mean[at], n.slope[at]


def by_area(n: Network, at, seen, other) -> np.ndarray:
    """What a line in drained area alone, fitted to the build sites, gives at `other` pixels."""
    b, a = np.polyfit(np.log(n.area_km2[at]), np.log(seen), 1)
    return np.exp(a + b * np.log(n.area_km2[other]))
