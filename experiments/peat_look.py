"""A national peat run's bogs against the peat maps, with landsim's peat and as many of the wettest squares beside it, on both rulers (peat_nation.yaml).

uv run --with zarr --with pillow python experiments/peat_look.py WOLD.npz RUN50.zarr STORE PART     PART 1, the build squares; 2, the test squares, for the one look only"""

import sys

import numpy as np
import zarr
from peat_beside import BRITAIN, DEEP, ROOT, SEA, SHAPE, TOP, WEST, ruler

from wold.store import fetch

SIDE, DRAWS = 50, 500  # km a side of the squares drawn again and again for the range


def main(run: str, old: str, store: str, part: str) -> None:
    z, g, m = np.load(run), zarr.open_group(old, mode="r"), np.load(ROOT / "checks/data/peat_map.npz")
    at, f = z["at"], fetch(BRITAIN, "open", store).fields
    here = lambda v: v[at[:, 0], at[:, 1]]  # noqa: E731
    i = list(g.attrs["years_bp"]).index(0)
    cut = np.s_[TOP : TOP + SHAPE[0], WEST : WEST + SHAPE[1]]
    theirs = here(g["peat_depth"][i][cut]) / 100 >= DEEP
    on = (here(m["part"]) == int(part)) & (here(g["wetland_type"][i][cut]) != SEA)
    ours = (z["bog"][-1, 0] / 100 >= DEEP) & on
    theirs &= on
    spare = here(f["pr"]).sum(-1) - here(f["pet"]).sum(-1)
    wettest = lambda n: on & (spare >= np.sort(spare[on])[-n])  # noqa: E731
    ways = {"wold": ours, "as many of the wettest": wettest(ours.sum()), "landsim": theirs, "as many of the wettest as landsim": wettest(theirs.sum())}
    mapped = here(m["percent"]) * on
    print(f"part {part}: {on.sum():,} squares, {np.mean(mapped[on] >= 50):.0%} mapped as peat; wold names {ours[on].mean():.0%}, landsim {theirs[on].mean():.0%}")

    def lay(v):
        a = np.zeros(SHAPE, "f4")
        a[at[:, 0], at[:, 1]] = v
        return a

    for name, v in ways.items():
        a, b = ruler(lay(v) > 0, lay(mapped), 50, 0), ruler(lay(v) > 0, lay(mapped), 25, 1)
        print(f"  {name}: finds {a[0]:.1%}, right {a[1]:.1%}; on landsim's ruler {b[0]:.1%} and {b[1]:.1%}")
    # the margin over the rain, with whole blocks drawn again
    block, true = (at[:, 0] // SIDE) * 100 + at[:, 1] // SIDE, mapped >= 50
    names, of = np.unique(block[on], return_inverse=True)
    count = lambda v: np.bincount(of, v[on], len(names))  # noqa: E731
    sums = [(count(ways[k] & true), count(ways[k])) for k in ("wold", "as many of the wettest")]
    draw = np.random.default_rng(0).integers(len(names), size=(DRAWS, len(names)))
    gain = np.subtract(*(hit[draw].sum(1) / named[draw].sum(1) for hit, named in sums))
    print(f"  right more often than the wettest by {np.subtract(*(h.sum() / n.sum() for h, n in sums)):+.1%}; nine in ten draws of {len(names)} blocks of {SIDE} km lie from {np.percentile(gain, 5):+.1%} to {np.percentile(gain, 95):+.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
