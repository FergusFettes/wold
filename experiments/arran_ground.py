"""Arran at 100 m against the national store, and what the sea takes of it (arran_ground.yaml).

uv run python experiments/arran_ground.py cut OUT          a minute; WOLD_RAW_PATH set
uv run python experiments/arran_ground.py fill OUT NEW      the same store with the shore's rock and drift filled from the nearest cell
uv run python experiments/arran_ground.py coast OUT AIR NEW    the same store with the rain and warmth that `--coast carried` gives where HadUK-Grid has none; AIR is cut on the way
uv run python experiments/arran_ground.py look OUT STORE LINES PEAT"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from scipy.spatial import cKDTree

from wold.cut import cut
from wold.grid import Grid
from wold.history.coast import coast
from wold.history.drowned import write
from wold.history.peat import BOG_M
from wold.sources import Raw
from wold.sources.ground import SUPERFICIAL
from wold.store import fetch, load_manifest

BOX, RING = (184000, 614000, 212000, 654000), (156000, 602000, 248000, 690000)
BRITAIN = (0, 0, 660_000, 1_230_000)
IN_IT = (196000, 638000)  # a spot on the island
WARMTH = 0.0058  # degC a metre, hill_climate.yaml


def island(land: np.ndarray, box, res: int) -> np.ndarray:
    parts, _ = label(land > 0, np.ones((3, 3)))
    return parts == parts[int((box[3] - IN_IT[1]) // res), int((IN_IT[0] - box[0]) // res)]


def spots(on: np.ndarray, box, res: int) -> np.ndarray:
    r, c = np.nonzero(on)
    return np.c_[box[0] + (c + 0.5) * res, box[3] - (r + 0.5) * res]


def make(out: str) -> None:
    m = cut(Grid("EPSG:27700", 100, *BOX), "open", out, Raw.default(), region="britain", habitat_preset="mosaic", water="wild", more=("parts", "units", "streams"), margin=5000)
    print(m["shape"], m["licence"]["name"], m["habitat"].get("cut_off_rivers"))


def fill(out: str, new: str) -> None:
    """The geology map stops short of the shore. A cell with land and no rock takes rock, drift and base status from the nearest cell that has them; nothing else moves."""
    f = fetch(BOX, "open", out).fields
    has = np.isfinite(f["bedrock_class"])
    gap = (np.nan_to_num(f["land_fraction"]) > 0) & ~has
    far, at = distance_transform_edt(~has, return_indices=True)
    near = tuple(at[:, gap])
    for k in ("bedrock_class", "superficial_class", "rock_unit", "drift_unit", "base_status"):
        f[k][gap] = f[k][near]
    v = f["base_status[class]"]
    own = f["base_status"][gap][:, None]
    v[gap] = np.where(np.isfinite(v[gap]), v[gap], np.where(np.nan_to_num(f["site_fraction[class]"])[gap] > 0, own, np.nan))
    note = f"{gap.sum()} shore cells with no rock on the map have that of the nearest cell, {far[gap].max() * 100:.0f} m off at most"
    write(Path(out), Path(new), f, note, [])
    m = Path(new) / "open" / "manifest.json"  # no source is added, so the licence is that of the cut
    m.write_text(json.dumps(json.loads(m.read_text()) | {"licence": load_manifest(out, "open")["licence"], "filled": note}, indent=1))
    print(note)


def carried(out: str, air: str, new: str) -> None:
    """A cut with streams takes rain from a wider box, which cannot be carried: so the air is cut alone and laid on the ground of `out`."""
    cut(Grid("EPSG:27700", 100, *BOX), "open", air, Raw.default(), region="britain", water="wild", coast="carried")
    f, a = fetch(BOX, "open", out).fields, fetch(BOX, "open", air).fields
    lost, land = np.zeros(f["pr"].shape[:2], bool), np.nan_to_num(f["land_fraction"]) > 0
    moved = ("tas", "pr", "pet", "pet_hargreaves")
    for k in moved:
        lost |= ~np.isclose(f[k], a[k], rtol=0, atol=1e-3, equal_nan=True).all(-1)
    rain = (a["pr"] - f["pr"]).sum(-1)[lost]
    for k in moved:
        f[k][lost] = a[k][lost]
    note = f"rain, warmth and evaporation of {lost.sum()} shore cells of {land.sum()} carried from the squares HadUK-Grid gives"
    write(Path(out), Path(new), f, note, [])
    m, was = Path(new) / "open" / "manifest.json", load_manifest(out, "open")
    m.write_text(json.dumps(json.loads(m.read_text()) | {"licence": was["licence"], "filled": f"{was['filled']}; {note}"}, indent=1))
    print(note + f"; all on land {land[lost].all()}; the year's rain by {np.nanmedian(rain):.0f} mm in the middle, {np.nanmin(rain):.0f} to {np.nanmax(rain):.0f}")


def look(out: str, store: str, lines: str, peat: str) -> None:
    raw = Raw.default()
    fine, wide = fetch(BOX, "open", out).fields, fetch(BOX, "open", store).fields
    names = [c["name"] for c in load_manifest(out, "open")["classes"]]
    told = {}
    for k, (f, res) in {"100 m": (fine, 100), "1 km": (wide, 1000)}.items():
        land = np.nan_to_num(f["land_fraction"])
        on = island(land, BOX, res)
        share = np.nan_to_num(f["site_fraction[class]"])[on]
        # the sea is water too: what is not land is taken off that class
        share[:, names.index("water")] = np.maximum(share[:, names.index("water")] - (1 - land[on]), 0)
        wet = (share * np.nan_to_num(f["wetness[class]"])[on]).sum() / share.sum()
        told[k] = (land[on].sum() * (res / 1000) ** 2, share.sum(0) / share.sum() * 100, wet)
        print(f"{k:6} cells with land {on.sum()}, half land {(land[on] >= 0.5).sum()}, land {told[k][0]:.1f} km2, highest cell {np.nanmax(f['elevation'][on]):.0f} m, wetness {wet:.3f}")
    a, b = told["100 m"], told["1 km"]
    print(f"land {a[0] / b[0] - 1:+.2%}, wetness {a[2] / b[2] - 1:+.1%}")
    for n, x, y in zip(names, a[1], b[1], strict=True):
        print(f"  {n:14} {x:5.1f} % {y:5.1f} at 1 km {x - y:+.1f}")

    land = np.nan_to_num(fine["land_fraction"])
    on = island(land, BOX, 100)
    half = on & (land >= 0.5)
    for k in ("bedrock_class", "superficial_class", "texture_first", "soil_depth", "elevation", "tas", "pr", "pet", "dtr", "rock_unit", "drift_unit"):
        v = fine[k].astype(float)
        bad = ~np.isfinite(v).reshape(*v.shape[:2], -1).all(-1)
        print(f"  gaps in {k:18} {(bad & on).sum()} of all cells with land, {(bad & half).sum()} of those half land")
    named = np.isfinite(fine["stream_flow"])
    print(f"streams: {named[on].mean():.1%} of cells name one; largest flow {np.nanmax(fine['stream_flow'][on]):.2f} m3/s", end=", ")
    with np.load(lines) as r:
        row, col = np.divmod(r["cell"], int(BRITAIN[2] / 50))
        flow = next(r[k] for k in ("mean", "flow") if k in r.files)
        x, y = col * 50 + 25, BRITAIN[3] - row * 50 - 25
        i, j = (BOX[3] - y) // 100, (x - BOX[0]) // 100
        inside = (i >= 0) & (i < on.shape[0]) & (j >= 0) & (j < on.shape[1])
        at = np.flatnonzero(inside)
        at = at[on[i[at].astype(int), j[at].astype(int)]]
        v = flow[at] if flow.ndim == 1 else flow[at].mean(-1)
        print(f"national lines {v.max():.2f}")

    whole = fetch(BRITAIN, "open", store).fields
    c = coast(raw, whole["land_fraction"], whole["elevation"])
    level = c.level[:, (BRITAIN[3] - IN_IT[1]) // 1000, IN_IT[0] // 1000]
    print("sea over today's, m, by thousand years:", " ".join(f"{v:.1f}" for v in level[:13]))
    z = fine["elevation"]
    for t in (0, 3000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 11700):
        h = np.interp(t / 1000, np.arange(len(level)), level)
        under = (~half | (z < h)) if h > 0 else ~half
        p, _ = label(under, np.ones((3, 3)))
        rim = np.unique(np.concatenate([p[0], p[-1], p[:, 0], p[:, -1]]))
        gone = np.isin(p, rim[rim > 0]) & half
        print(f"  {t:6} years ago, {h:+5.1f} m: the sea has {gone.sum()} cells, {gone.sum() / half.sum():.2%} of the island")

    ring = fetch(RING, "open", store).fields
    near = np.nan_to_num(ring["land_fraction"])
    print(f"ring: {near.size} squares, {(near >= 0.5).sum()} half land, {near.sum():.0f} km2 of land with Arran")

    g = Grid("EPSG:27700", 1000, *BOX)
    mean = np.repeat(np.repeat(wide["elevation"], 10, 0), 10, 1)[: on.shape[0], : on.shape[1]]
    off = np.abs(z - mean)[half & np.isfinite(mean)]
    print(f"height off the square's mean, m: middle {np.median(off):.0f}, nine in ten under {np.quantile(off, 0.9):.0f}; warmth {np.median(off) * WARMTH:.2f} and {np.quantile(off, 0.9) * WARMTH:.2f} degC")
    for k in ("texture_first", "bedrock_class", "superficial_class", "pr"):
        v = fine[k] if fine[k].ndim == 2 else fine[k].mean(-1)
        b = v.reshape(g.shape[0], 10, g.shape[1], 10).swapaxes(1, 2).reshape(*g.shape, 100)
        o = half.reshape(g.shape[0], 10, g.shape[1], 10).swapaxes(1, 2).reshape(*g.shape, 100)
        many = [len(np.unique(b[q][o[q] & np.isfinite(b[q])])) for q in np.argwhere(o.sum(-1) > 50).tolist() for q in [tuple(q)]]
        print(f"  {k:18} more than one value inside a square in {np.mean(np.array(many) > 1):.0%} of squares")

    isle = island(np.nan_to_num(wide["land_fraction"]), BOX, 1000) & (np.nan_to_num(wide["land_fraction"]) >= 0.5)
    with np.load(peat) as q:
        row, col = q["at"].T
        i, j = row - (BRITAIN[3] - BOX[3]) // 1000, col - BOX[0] // 1000
        at = np.flatnonzero((i >= 0) & (i < isle.shape[0]) & (j >= 0) & (j < isle.shape[1]))
        at = at[isle[i[at], j[at]]]
        for t in (11600, 9000, 7000, 5000, 3000, 0):
            v = q["bog"][np.flatnonzero(q["age"] == t)[0], 0, at] / 100
            print(f"  grown peat {t:6} years ago: {np.mean(v >= BOG_M):.0%} of {len(at)} squares hold {BOG_M} m of bog peat or more, {v.mean():.2f} m in the mean")
    for k, f, o in (("100 m", fine, half), ("1 km", wide, isle)):
        print(f"  geology map, {k}: peat the commonest cover on {np.mean(f['superficial_class'][o] == SUPERFICIAL.index('peat')):.1%} of the island's cells")


def crossing(out: str) -> None:
    """Shortest way over water from the island's 50 m heights to the mainland's, today."""
    from wold.sources.terrain import os_terrain50

    z = os_terrain50(Raw.default(), Grid("EPSG:27700", 50, *RING))
    p, _ = label(np.nan_to_num(z) > 0.5, np.ones((3, 3)))
    me = p == p[int((RING[3] - IN_IT[1]) // 50), int((IN_IT[0] - RING[0]) // 50)]
    a = spots(me, RING, 50)
    size = np.bincount(p.ravel())
    print("pieces of land over 10 km2, by the shortest way to Arran:")
    for k in np.flatnonzero(size * 0.0025 >= 10):
        if k and not me[p == k][0]:
            b = spots(p == k, RING, 50)
            d, i = cKDTree(b).query(a)
            j = d.argmin()
            print(f"  {size[k] * 0.0025:6.0f} km2: {d[j] / 1000:.2f} km, from {a[j].astype(int)} to {b[i[j]].astype(int)}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    {"cut": make, "fill": fill, "coast": carried, "look": look, "crossing": crossing}[sys.argv[1]](*sys.argv[2:])
