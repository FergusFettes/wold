"""landsim's peat against the peat maps on the squares of check 2.2, beside wold's (peat_map.yaml).

uv run python experiments/peat_landsim.py FRAME.npz STORE [build|test]"""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from wold.store import fetch, load_manifest

ROOT = Path(__file__).parents[1]
ROWS, COLUMNS = slice(10, 1240), slice(250, 910)  # wold's box in landsim's, which starts at x -250 km, y 1240 km


def main(frame: str, store: str, part: str = "build") -> None:
    z, d = np.load(frame), np.load(ROOT / "checks/data/peat_map.npz")
    m, f = load_manifest(store, "open"), fetch([0, 0, 660_000, 1_230_000], "open", store).fields
    sea = z["wetland_type"][ROWS, COLUMNS] == 255
    land = f["land_fraction"] > 0.5
    known = d["part"] > 0  # Britain without Ireland and Man
    print(f"land in both {np.mean(~sea[land & known]):.1%}; moved a square east {np.mean(~np.roll(sea, -1, 1)[land & known]):.1%}, south {np.mean(~np.roll(sea, -1, 0)[land & known]):.1%}")
    thick = z["deposit_thickness"]
    peat_m = (thick[0] if thick.shape[0] == 4 else thick[..., 0])[ROWS, COLUMNS] / 100
    top = z["deposit"][ROWS, COLUMNS] == 1
    rules = {"wold": np.nan_to_num(f["superficial_class"]) == m["fields"]["superficial_class"]["enum"].index("peat"), "landsim": top & (peat_m > 0.5),
             "landsim, any peat": top & (peat_m > 0)}
    rules["either"] = rules["wold"] | rules["landsim"]
    rules["both"] = rules["wold"] & rules["landsim"]
    spare = f["pr"].sum(-1) - f["pet"].sum(-1)
    on = (d["part"] == {"build": 1, "test": 2}[part]) & np.isfinite(spare)
    for name in ("landsim", "either"):  # the simplest rule: as much land, where rain most exceeds evaporation
        wettest = np.zeros(on.shape, bool)
        wettest.ravel()[np.argsort(np.where(on, -spare, np.inf), None)[: (rules[name] & on).sum()]] = True
        rules[f"wettest, as {name}"] = wettest
        rules[f"wold or wettest, {name}"] = wettest | rules["wold"]
    kinds = {"dry country": spare <= 0, "wet, low": (spare > 0) & (f["elevation"] < 200), "wet, high": (spare > 0) & (f["elevation"] >= 200)}
    for title, mapped, near in (("half of a square, the square itself", d["percent"] >= 50, lambda a: a), ("a quarter, or a square beside", d["percent"] >= 25, binary_dilation)):
        print(f"\n{part}: {title}; {(mapped & on).sum()} mapped, " + ", ".join(f"{k} {(mapped & on & v).sum()}" for k, v in kinds.items()))
        for name, a in rules.items():
            a, o = a & on, mapped & on
            hit, right = o & near(a), a & near(o)
            print(f"  {name:25s} found {hit.sum() / o.sum():4.0%}  right {right.sum() / a.sum():4.0%}  names {a.sum() / on.sum():4.0%} of land | found, right: "
                  + "; ".join(f"{k} {(hit & v).sum() / max((o & v).sum(), 1):.0%}, {(right & v).sum() / max((a & v).sum(), 1):.0%}" for k, v in kinds.items()))


if __name__ == "__main__":
    main(*sys.argv[1:])
