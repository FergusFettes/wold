"""Building sensitivity to JP069 storage. See storage_panel.yaml. Only build gauge files are read."""

import csv
import sys
from pathlib import Path

import numpy as np
from floods_basins import NX, RES, ROOT, TOP
from hill_leak import PET, PR, SOIL_M, TAS, WAY_M, WELLS
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree

from wold import hub
from wold.engine import Engine, Places
from wold.engine.core import STEPS
from wold.engine.site import _places
from wold.settings import PROFILES
from wold.sources.climate import asked_by
from wold.store import fetch, load_manifest

PROFILE = PROFILES["integration_storage"]
ARMS = (None, PROFILE.awc_structure, "poor", "good")
SEEDS = (13, 14, 15)


def wells(structure):
    out = []
    for name, w in WELLS.items():
        one = np.ones((1, 1))
        p = Places([name], ["steep"], one, SOIL_M * one, w["height"] * one, 0 * one, np.full((1, 1), w["texture"]),
                   slope=np.tan(np.radians(w["degrees"])) * one, to_channel=np.array([WAY_M]), perch=SOIL_M * one, perch_leak=0.2 * one)
        e = Engine(p, ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 20}, awc_structure=structure)
        for _ in range(8):
            y = e.year({k: np.array(v)[None, None] for k, v in (("tas", TAS), ("pr", PR), ("pet", PET))})
        assert np.abs(e.residual()).max() < 1e-7
        out.append(np.minimum(y["water_depth"][0, 0, 0], w["hole"]))
    return np.array(out)


def build(name):
    with (ROOT / "checks/data" / name).open() as stream:
        return {r["id"]: r for r in csv.DictReader(stream) if r["part"] == "build"}


def summer(path, area):
    """Mean June-August total in mm, complete summers only."""
    seasons = {}
    for row in path.read_text().splitlines():
        day, flow = row.split(",")
        if day[5:7] in ("06", "07", "08"):
            seasons.setdefault(day[:4], {})[day] = float(flow)
    totals = [sum(q.values()) * 86.4 / area for q in seasons.values() if len(q) == 92]
    return np.mean(totals) if len(totals) >= 5 else np.nan


def sample(folder, draws, *, rivers=None):
    """Sample contributing pixels by local land area as in river_leak, then use their kilometre cells."""
    with np.load(hub.data().rivers if rivers is None else rivers) as n:
        cell, down, km2 = n["cell"], n["down"], n["area_km2"].astype(float)
    row, col = cell // NX, cell % NX
    tree = cKDTree(np.c_[(col + 0.5) * RES, TOP - (row + 0.5) * RES])
    src = np.flatnonzero(down >= 0)
    graph = csr_matrix((np.ones(len(src), bool), (down[src], src)), shape=(len(cell), len(cell)))
    own = np.maximum(km2 - np.bincount(down[src], km2[src], minlength=len(cell)), 0)
    gauge = build("flood_gauges.csv")
    rngs = [np.random.default_rng(seed) for seed in SEEDS]
    for key, b in build("leak_basins.csv").items():
        assert key in gauge
        path = folder / f"{key}.csv"
        if not path.exists():
            continue
        area = float(b["km2"])
        observed = summer(path, area)
        if not np.isfinite(observed):
            continue
        near = np.array(tree.query_ball_point([float(gauge[key][k]) for k in ("easting", "northing")], 1000))
        mouth = near[np.abs(km2[near] - area).argmin()]
        assert abs(km2[mouth] / area - 1) < 0.05
        above = breadth_first_order(graph, mouth, directed=True, return_predecessors=False)
        weights = own[above] / own[above].sum()
        chosen = np.array([rng.choice(above, draws, p=weights) for rng in rngs])
        yield key, observed, (row[chosen] // 20) * 660 + col[chosen] // 20


def ground(store, squares, *, evaporation=PROFILE.evaporation):
    m = load_manifest(store, "open")
    dry = [not c["treeless"] for c in m["classes"]]
    for i in range(0, 1230, 100):
        j = min(i + 100, 1230)
        keys = squares[(squares >= i * 660) & (squares < j * 660)]
        if not len(keys):
            continue
        f = asked_by(fetch((0, (1230-j)*1000, 660000, (1230-i)*1000), "open", store).fields, evaporation)
        for key in keys:
            r, c = key // 660 - i, key % 660
            if f["site_fraction[class]"][r, c, dry].sum() > 0 and np.isfinite(f["pet"][r, c]).all():
                yield store, str(key), m, {k: v[r, c] for k, v in f.items()}


def run(p, f, structure, cover):
    air = {k: f[k][None].astype(float) for k in ("tas", "pr", "pet")}
    e = Engine(p, ["simple"], ["simple"], ["off"], cover=cover, bog=False,
               steps=STEPS | {"simple": 4}, awc_structure=structure)
    for _ in range(5):
        y = e.year(air)
    flow = e.sent[0, :, 5:8].sum(-1)
    annual = e.sent[0].sum(-1)
    normal = (y["index"][0] * p.area).sum(-1)
    y = e.year(air | {"pr": 0.6 * air["pr"]})
    assert np.abs(e.residual()).max() < 1e-7
    return np.stack([annual, flow, normal, (y["index"][0] * p.area).sum(-1)], -1)


def main(store, folder, draws):
    for arm in ARMS:
        depth = wells(arm)
        print("wells", arm, depth.mean(1), depth[:, 5:8].mean(1), "II outside observed range", ((depth[0] < 0.21) | (depth[0] > 0.32)).sum())
    names, seen, sampled = zip(*sample(folder, draws), strict=True)
    sampled, seen = np.array(sampled), np.array(seen)
    p, f = _places(ground(store, np.unique(sampled)), "named", "mapped")
    lookup = np.full(1230 * 660, -1)
    lookup[np.array(p.names, int)] = np.arange(len(p.names))
    idx = lookup[sampled]
    keep = ((idx >= 0).mean(-1) >= 0.9).all(-1)
    idx, seen = idx[keep], seen[keep, None]
    print("available, retained, squares, observed summer median", len(names), len(seen), len(p.names), np.median(seen))
    print("constant median summer absolute error", np.median(abs(seen - np.median(seen))))
    for cover in ("grass", "forest"):
        print(cover)
        compare(p, f, cover, names, seen, idx, keep)


def compare(p, f, cover, names, seen, idx, keep):
    for arm in ARMS:
        result = run(p, f, arm, cover)
        assert np.isfinite(result).all()
        means = np.nanmean(np.where(idx[..., None] >= 0, result[idx], np.nan), axis=2)
        stats = np.concatenate([means, np.abs(means[:, :, 1:2] - seen[..., None])], axis=-1)
        if arm is None:
            base = stats
        print(arm, "median and median paired change by seed (annual mm, summer mm, normal index, dry index, absolute error mm)")
        print(np.c_[np.median(stats, axis=0), np.median(stats - base, axis=0)])
        region = np.array([int(key) // 1000 for key in names])[keep]
        omitted = np.array([np.median((stats - base)[region != r], axis=0) for r in np.unique(region)])
        print("omitting each of", len(np.unique(region)), "areas", omitted.min((0, 1)), omitted.max((0, 1)))
        if "--pairs" in sys.argv:
            for key, diff in zip(np.array(names)[keep], stats - base, strict=True):
                print(key, arm, diff)
        print("smaller absolute error", (stats[:, :, -1] < base[:, :, -1]).sum(0))


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
