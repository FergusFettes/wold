"""Mapped fen off peat that wold keeps wet, by the wet-ground rules that are built and off, each beside the lowest ground of the same area (wet_ground.yaml).

uv run python experiments/wet_rules.py STORE LINES     build squares; about a minute"""

import sys
from dataclasses import replace

import numpy as np
from wet_ground import BOUNDS, ROOT, SAMPLE, SUMMER, WET_M, YEARS

from wold.engine import DRY_GROUND, Engine, Record, Weather
from wold.history.start import to_channel
from wold.engine.site import read_cells
from wold.store import fetch

HELD = {"held_floodplain": True}
CASES = {
    "soil drains to the stream": ("mapped", {}), "held floodplain": ("mapped", HELD), "hill peat": ("hill", {}), "held, hill peat": ("hill", HELD),
    "held, hill peat, fen, sea": ("hill", HELD | {"fen": True, "sea_floor": True}),
}


def look(store, lines, at, peat_rule, options):
    p, g = read_cells(store, BOUNDS, *at.T, peat_rule=peat_rule)
    c = {k: g[k].astype(float) for k in ("tas", "pr", "pet")}
    e = Engine(replace(p, to_channel=to_channel(lines, at)), ["detailed"], ["simple"], ["off"], cover="grass", **(DRY_GROUND | options))
    w = Weather(*c.values(), Record(np.arange(1), *(v[None] for v in c.values())), np.zeros((1, 1), int), np.zeros(1, int), ["off"])
    for _ in range(YEARS):
        deep = e.year(w.year(0))["water_depth"][0]
    share = np.where([k["treeless"] for k in g["classes"]], 0, g["site_fraction[class]"]) * 100
    return share, deep[..., SUMMER].mean(-1), p.height, g["cover"] != "peat"


def main(store: str, lines: str) -> None:
    d, f = np.load(ROOT / "checks/data/wet_ground_build.npz"), fetch(BOUNDS, "open", store).fields
    land = d["dealt"] & np.isfinite(f["pr"].sum(-1)) & (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.2)
    kinds = {"all": d["fen"] + d["flush"] + d["reed"], "lowland fen": d["fen"], "upland flush": d["flush"], "reedbed": d["reed"]}
    any_land, fens = np.random.default_rng(1).permutation(np.argwhere(land))[:SAMPLE], np.argwhere(land & (kinds["all"] > 1))
    print(f"{'':28s}land wet   fen off peat caught, and by the lowest ground of the same area: " + ", ".join(kinds))
    for name, (peat, options) in CASES.items():
        share, deep, high, _ = look(store, lines, any_land, peat, options)
        cost = share[deep < WET_M].sum() / share.sum()
        order = np.argsort(np.where(share > 0, high, np.inf), None)
        limit = high.ravel()[order][np.searchsorted(np.cumsum(share.ravel()[order]), cost * share.sum())]
        share, deep, high, off = look(store, lines, fens, peat, options)
        out = []
        for v in kinds.values():
            ha = np.minimum(v[tuple(fens.T)], share.sum(1))
            out.append(" ".join(f"{np.minimum(ha, (share * w).sum(1))[off].sum() / ha[off].sum():4.0%}" for w in (deep < WET_M, high <= limit)))
        print(f"{name:28s}{cost:7.1%}   " + "  | ".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:3])
