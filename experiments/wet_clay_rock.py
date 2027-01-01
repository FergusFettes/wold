"""Cool wet hard-rock clay squares by nation and rock: mapped deep peat, and what the loam grows (wet_clay.yaml). By SCRIPT=wet_clay_rock.py, as bases_mark.py."""

import sys

import numpy as np

from wet_clay_grow import KEPT


def main(ranged, prepared, rivals, out, store, countries, tenths, *_):
    sys.path.insert(0, ranged)
    import whole_sample as ws

    from wold.sources.ground import ROCK_UNITS

    s, g, n = ws.setting(prepared, rivals, out, store, countries, tenths)[1:4]
    spare, rock = (g["pr"] - g["sun"])[n].sum(1), g["rock_unit"][n]
    with np.load(KEPT / "full-d0031.loam-0.npz") as z:
        deep = (z["deep"][n] >= 0.4).mean(1) * s.free
    block = s.g.at[:, 0] // 10 * 1000 + s.g.at[:, 1] // 10
    base = s.known & (g["texture"][n] == "clay") & (g["kind"][n] == 5) & (spare >= 600) & (spare < 1500) & (g["tas"][n].max(1) <= 14.5)
    for nation, on in (("England", s.england), ("Wales", s.wales)):
        for k in ("older_hard_rock", "millstone_grit", "old_red_wales"):
            q = base & on & (rock == ROCK_UNITS.index(k))
            if q.sum() >= 5:
                print(f"{nation}, {k}: {q.sum()} squares in {len(np.unique(block[q]))} blocks; mapped {100 * s.deep[q].mean():.0f}, loam in d0031 {100 * deep[q].mean():.0f}; water to spare {np.median(spare[q]):.0f}")
            elif q.any():
                print(f"{nation}, {k}: {q.sum()} squares, too few to tell")


if __name__ == "__main__":
    main(*sys.argv[1:])
