"""Paired winter wet shares by ground. Run with STORE RIVERS.npz [squares per kind]."""

import sys
from dataclasses import replace

import numpy as np
from perched_chalk import BRITAIN, SOUTH_KM

from wold.engine import Engine
from wold.engine.core import STEPS
from wold.engine.held import PERCH_MIDDLE
from wold.engine.site import _places, perched
from wold.history.start import to_channel
from wold.sources.ground import BEDROCK, DRIFT_UNITS, SUPERFICIAL
from wold.settings import PROFILES
from wold.store import fetch, load_manifest


def main(store: str, rivers: str, count="500") -> None:
    m, f = load_manifest(store, "open"), fetch(BRITAIN, "open", store).fields
    rock, over, unit = (
        np.array(names)[np.nan_to_num(f[k]).astype(int)]
        for names, k in (
            (BEDROCK, "bedrock_class"),
            (SUPERFICIAL, "superficial_class"),
            (DRIFT_UNITS, "drift_unit"),
        )
    )
    land = (
        (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.05)
        & np.isfinite(f["pr"].sum(-1))
        & np.isfinite(f["bedrock_class"])
    )
    south, bare = (
        np.arange(land.shape[0])[:, None] >= 1230 - SOUTH_KM,
        over == "none_mapped",
    )
    kinds = {
        "bare chalk": bare & (rock == "chalk"),
        "chalk under till": (over == "till") & (rock == "chalk"),
        "chalk under sand and gravel": (over == "glaciofluvial_sand_gravel")
        & (rock == "chalk"),
        "bare limestone": bare & (rock == "limestone"),
        "till": np.isin(unit, ("till", "clayey_till")) & south,
        "bare mudstone": bare & (rock == "mudstone_shale") & south,
    }
    trial = PROFILES["integration_perched"]
    samples = []
    for seed in (2, 3, 4):
        rng = np.random.default_rng(seed)
        for kind, on in kinds.items():
            at = np.argwhere(on & land)
            samples.append((seed, kind, at[rng.permutation(len(at))[: int(count)]]))
    distances = iter(to_channel(rivers, np.concatenate([a for _, _, a in samples])))
    print("seed, ground, squares, wet % at low/middle/high leak before and after")
    for seed, kind, at in samples:
        p, g = _places(
            (
                (store, str(n), m, {k: v[r, c] for k, v in f.items()})
                for n, (r, c) in enumerate(at)
            ),
            "named",
            "mapped",
        )
        tan = np.tan(np.radians(g["slope"].astype(float)))[:, None]
        p = replace(
            p,
            to_channel=np.maximum(np.fromiter(distances, float, len(at)), 50.0),
            slope=np.broadcast_to(tan, p.area.shape).copy(),
        )
        year, got = {k: np.asarray(g[k], float)[None] for k in ("tas", "pr", "pet")}, []
        for by_ground in (False, trial.perch_by_ground):
            for middle in (PERCH_MIDDLE[0], trial.perched, PERCH_MIDDLE[2]):
                e = Engine(
                    perched(p, middle, g["cover"], by_ground=by_ground),
                    ["simple"],
                    ["simple"],
                    ["off"],
                    cover="grass",
                    steps=STEPS | {"simple": 20},
                    spill_last=True,
                )
                for _ in range(5):
                    depth = e.year(year)["water_depth"][0]
                wet = depth[..., [11, 0, 1, 2]].mean(-1) < 0.5
                hill = ~np.isin(
                    [h.split(",")[0] for h in e.places.habitats],
                    ["water", "riverbank", "floodplain"],
                )
                w = np.where(e.places.area > 0, e.places.area, 0)[:, hill]
                got.append((w * wet[:, hill]).sum() / w.sum())
        print(seed, kind, len(at), *np.round(np.array(got) * 100, 2), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
