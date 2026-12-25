"""1.6 The river's level beside the ground: where wold puts the water of rivers that drain 20 km2, against lidar."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ground_data import KINDS, beside, river  # noqa: E402

CHECK = dict(
    id="1.6", mark="the middle river pixel within 0.5 m, what lidar at the same 50 m gives by the same rule", data=["checks/data/ground_*.npz", "os_terrain50", "checks/data/network.txt"],
    licence="Open Government Licence v3 (Environment Agency lidar; Ordnance Survey Terrain 50, Open Rivers; HadUK-Grid)", kind="split", parts=["build", "test", "sealed"],
    levels=["full"], minutes=1, expected="FAIL on test: 0.65 to 0.9 m; with the terrain evened along the river 0.55 to 0.75. Written after build, before any test lidar was fetched",
)


def run(level, data):
    """The score is of river beds evened along the river, as cuts have had them since 23 December 2026 (`habitat.BEDS`). Scores saved before 25 December are of each pixel's own ground, `pixel_ground` now."""
    S = river(data)
    f = lambda k: np.concatenate([s[k] for s in S])  # noqa: E731
    kind = np.concatenate([[s["kind"]] * len(s["r"]) for s in S])
    seen, bank = f("seen"), f("bank")
    miss = {"now": f("floor") - bank - seen, "evened": f("evened") - bank - seen, "lidar_at_50_m": f("pixel") - bank - seen}
    middle = lambda v: float(np.nanmedian(np.abs(v)))  # noqa: E731
    parts = {"pixel_ground": middle(miss["now"]), "lidar_at_50_m": middle(miss["lidar_at_50_m"]), "lean": float(np.nanmedian(miss["now"])), "lean_evened": float(np.nanmedian(miss["evened"]))}
    parts |= {f"{k.replace(' ', '_')}": middle(miss["now"][kind == k]) for k in KINDS if (kind == k).any()}
    parts |= {f"evened_{k.replace(' ', '_')}": middle(miss["evened"][kind == k]) for k in KINDS if (kind == k).any()}
    true = np.concatenate([beside(s, s["seen"], s["lidar"]) for s in S])
    for name, level in (("now", "floor"), ("evened", "evened")):
        h = np.concatenate([beside(s, s[level] - s["bank"], s["ours"]) for s in S])
        parts[f"height_over_river_{name}"] = middle(h - true)
    value = middle(miss["evened"])
    return dict(value=value, unit="m, middle miss of the river's level", n=int(np.isfinite(seen).sum()), baseline=middle(f("floor") - seen), passed=value <= 0.5, parts=parts)
