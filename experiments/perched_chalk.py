"""How much hill land `engine.site.perched` holds wet, by the ground under it, before and after bare chalk gets no layer (perched_chalk.yaml, issue #159). Average year, grass, 20 steps.

uv run python experiments/perched_chalk.py STORE RIVERS.npz"""

import sys
from dataclasses import replace

import numpy as np

from wold.engine import Engine
from wold.engine.core import STEPS
from wold.engine.held import PERCH_MIDDLE
from wold.engine.site import _places, perched
from wold.history.start import to_channel
from wold.sources.ground import BEDROCK, DRIFT_UNITS, SUPERFICIAL
from wold.store import fetch, load_manifest

BRITAIN, MOST, SOUTH_KM = (0, 0, 660_000, 1_230_000), 500, 550


def main(store: str, rivers: str) -> None:
    m, f = load_manifest(store, "open"), fetch(BRITAIN, "open", store).fields
    rock, over, unit = (np.array(names)[np.nan_to_num(f[k]).astype(int)] for names, k in ((BEDROCK, "bedrock_class"), (SUPERFICIAL, "superficial_class"), (DRIFT_UNITS, "drift_unit")))
    land = (np.nansum(f["site_fraction[class]"][..., 1:], -1) > 0.05) & np.isfinite(f["pr"].sum(-1)) & np.isfinite(f["bedrock_class"])
    south, bare = np.arange(land.shape[0])[:, None] >= 1230 - SOUTH_KM, over == "none_mapped"
    kinds = {"bare chalk": bare & (rock == "chalk"), "chalk under till": (over == "till") & (rock == "chalk"), "chalk under sand and gravel": (over == "glaciofluvial_sand_gravel") & (rock == "chalk"),
             "bare limestone": bare & (rock == "limestone"), "till": np.isin(unit, ("till", "clayey_till")) & south, "bare mudstone": bare & (rock == "mudstone_shale") & south}
    rng = np.random.default_rng(2)
    print("share of hill land with water within 0.5 m, December to March, at the low, middle and high leak: before | after")
    for kind, on in kinds.items():
        at = np.argwhere(on & land)
        at = at[rng.permutation(len(at))[:MOST]]
        p, g = _places(((store, str(n), m, {k: v[r, c] for k, v in f.items()}) for n, (r, c) in enumerate(at)), "named", "mapped")
        tan = np.tan(np.radians(g["slope"].astype(float)))[:, None]
        p = replace(p, to_channel=np.maximum(to_channel(rivers, at), 50.0), slope=np.broadcast_to(tan, p.area.shape).copy())
        year, got = {k: np.asarray(g[k], float)[None] for k in ("tas", "pr", "pet")}, []
        for q, cover in ((replace(p, rock=None), None), (p, g["cover"])):
            for middle in PERCH_MIDDLE:
                e = Engine(perched(q, middle, cover), ["simple"], ["simple"], ["off"], cover="grass", steps=STEPS | {"simple": 20}, spill_last=True)
                for _ in range(5):
                    wet = e.year(year)["water_depth"][0][..., [11, 0, 1, 2]].mean(-1) < 0.5
                hill = ~np.isin([h.split(",")[0] for h in e.places.habitats], ["water", "riverbank", "floodplain"])
                w = np.where(e.places.area > 0, e.places.area, 0)[:, hill]
                got.append((w * wet[:, hill]).sum() / w.sum())
        print(f"  {kind:28s}{len(at):4d} squares  " + " ".join(f"{v:4.0%}" for v in got[:3]) + "  | " + " ".join(f"{v:4.0%}" for v in got[3:]), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
