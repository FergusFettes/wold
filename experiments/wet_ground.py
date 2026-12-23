"""How much of England's mapped fen lies on ground that wold keeps wet in summer (wet_ground.yaml). Build squares only.

uv run python experiments/wet_ground.py STORE LINES     (LINES: out/rivers/britain.npz)"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from wold.engine import DRY_GROUND, Engine, Record, Weather
from wold.engine.site import read_cells

ROOT = Path(__file__).parents[1]
BOUNDS = [0, 0, 660_000, 1_230_000]
WET_M, SUMMER, YEARS = 0.5, slice(3, 9), 5
SAMPLE = 4000  # squares that stand for all land
KINDS = {"fen": ("fen", "flush", "reed"), "rush pasture": ("rush",), "grazing marsh": ("marsh",)}


def summer_depth(places, fields, table: str = "simple") -> np.ndarray:
    """Mean depth to water from April to September of the average year, m, (places, habitats), under grass."""
    climate = {k: fields[k].astype(float) for k in ("tas", "pr", "pet")}
    e = Engine(places, ["detailed"], [table], ["off"], cover="grass", **DRY_GROUND)
    r = Record(np.arange(1), *(climate[k][None] for k in ("tas", "pr", "pet")))
    w = Weather(*climate.values(), r, np.zeros((1, 1), int), np.zeros(1, int), ["off"])
    for _ in range(YEARS):
        deep = e.year(w.year(0))["water_depth"][0]
    return deep[..., SUMMER].mean(-1)


def to_channel(lines: str, at: np.ndarray) -> np.ndarray:
    """Mean distance (m) from 25 points of each square to the nearest channel of the national lines."""
    with np.load(lines) as z:
        r, c = np.divmod(z["cell"], 13_200)
    k = np.arange(100, 1000, 200)
    dy, dx = (v.ravel() for v in np.meshgrid(k, k, indexing="ij"))
    points = np.stack([(at[:, 1, None] * 1000 + dx).ravel(), (at[:, 0, None] * 1000 + dy).ravel()], 1)
    return cKDTree(np.stack([c * 50 + 25, r * 50 + 25], 1)).query(points)[0].reshape(len(at), -1).mean(1)


def main(store: str, lines: str) -> None:
    from wold.store import fetch

    d, f = np.load(ROOT / "checks/data/wet_ground_build.npz"), fetch(BOUNDS, "open", store).fields
    land = d["dealt"] & np.isfinite(f["pr"].sum(-1)) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.2)
    mapped = {k: sum(d[n] for n in names) for k, names in KINDS.items()}
    of = {"all land": np.random.default_rng(1).permutation(np.argwhere(land))[:SAMPLE]}
    of |= {k: np.argwhere(land & (v > 1)) for k, v in mapped.items()}
    seen = {}
    for k, at in of.items():
        p, g = read_cells(store, BOUNDS, *at.T)
        p = replace(p, to_channel=to_channel(lines, at))
        share = np.where([c["treeless"] for c in g["classes"]], 0, g["site_fraction[class]"]) * 100
        seen[k] = at, share, summer_depth(p, g), p.height, np.array([c == "peat" for c in g["cover"]])
    _, share, deep, high, _ = seen["all land"]
    cost = share[deep < WET_M].sum() / share.sum()
    order = np.argsort(np.where(share > 0, high, np.inf), None)
    limit = high.ravel()[order][np.searchsorted(np.cumsum(share.ravel()[order]), cost * share.sum())]
    print(f"land wold keeps wet: {cost:.1%}; the lowest ground of the same area lies within {limit:.2f} m of the stream")
    print(f"{'mapped':16s}{'ground':10s}{'squares':>8s}{'ha':>9s}{'wold':>7s}{'lowest':>8s}{'all low ground':>16s}")
    for k in KINDS:
        at, share, deep, high, peat = seen[k]
        ha = np.minimum(mapped[k][tuple(at.T)], share.sum(1))
        for ground, on in (("peat", peat), ("not peat", ~peat)):
            caught = [np.minimum(ha, (share * w).sum(1))[on].sum() / max(ha[on].sum(), 1e-9) for w in (deep < WET_M, high <= limit)]
            floor = np.minimum(ha, share[:, [i for i, h in enumerate(NAMES) if h in ("riverbank", "floodplain", "valley_floor")]].sum(1))[on].sum() / max(ha[on].sum(), 1e-9)
            print(f"{k:16s}{ground:10s}{on.sum():8d}{ha[on].sum():9.0f}{caught[0]:7.0%}{caught[1]:8.0%}{floor:16.0%}")


if __name__ == "__main__":
    from wold.habitat import CLASSES

    NAMES = [c["name"] for c in CLASSES]
    main(*sys.argv[1:3])
