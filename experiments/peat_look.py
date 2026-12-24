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
    depth = {"landsim": here(g["peat_depth"][i][cut]).astype(float), "wold": z["bog"][-1, 0].astype(float)}  # cm
    theirs = depth["landsim"] / 100 >= DEEP
    on = (here(m["part"]) == int(part)) & (here(g["wetland_type"][i][cut]) != SEA)
    ours = (z["bog"][-1, 0] / 100 >= DEEP) & on
    theirs &= on
    spare = here(f["pr"]).sum(-1) - here(f["pet"]).sum(-1)
    wettest = lambda n: on & (spare >= np.sort(spare[on])[-n])  # noqa: E731

    def deepest(who, n):
        """The `n` squares where `who` has the deepest peat; None where it has peat on fewer."""
        d = np.where(on, depth[who], 0)
        least = np.sort(d)[-n]
        print(f"  {who}: peat of any depth on {np.sum(d > 0):,} squares, {n:,} asked for; the last is {least:.0f} cm deep, and {np.sum(d == least):,} are as deep")
        v = np.zeros(len(d), bool)
        v[np.lexsort((np.random.default_rng(0).random(len(d)), d))[-n:]] = True  # equals by lot
        return v if least > 0 else None

    ways = {"wold": ours, "as many of the wettest": wettest(ours.sum()), "landsim": theirs, "as many of the wettest as landsim": wettest(theirs.sum())}
    even = {"landsim, as many as wold": deepest("landsim", ours.sum()), "wold, as many as landsim": deepest("wold", theirs.sum())}
    ways |= {k: v for k, v in even.items() if v is not None}
    mapped = here(m["percent"]) * on
    print(f"part {part}: {on.sum():,} squares, {np.mean(mapped[on] >= 50):.0%} mapped as peat; wold names {ours[on].mean():.0%}, landsim {theirs[on].mean():.0%}")

    def lay(v):
        a = np.zeros(SHAPE, "f4")
        a[at[:, 0], at[:, 1]] = v
        return a

    for name, v in ways.items():
        a, b = ruler(lay(v) > 0, lay(mapped), 50, 0), ruler(lay(v) > 0, lay(mapped), 25, 1)
        print(f"  {name}: finds {a[0]:.1%}, right {a[1]:.1%}; on landsim's ruler {b[0]:.1%} and {b[1]:.1%}")
    # each margin, with whole blocks drawn again
    block, true = (at[:, 0] // SIDE) * 100 + at[:, 1] // SIDE, mapped >= 50
    names, of = np.unique(block[on], return_inverse=True)
    count = lambda v: np.bincount(of, v[on], len(names))  # noqa: E731
    hit, named = ({k: count(v & w) for k, v in ways.items()} for w in (true, on))
    draw = np.random.default_rng(0).integers(len(names), size=(DRAWS, len(names)))

    def margin(what, a, b, over):
        by = lambda k, d: hit[k][d].sum(-1) / over[k][d].sum(-1)  # noqa: E731
        whole = np.arange(len(names))
        low, high = np.percentile(by(a, draw) - by(b, draw), [5, 95])
        word = "tie" if low <= 0 <= high else "more" if low > 0 else "less"
        print(f"  {a} {what} than {b} by {by(a, whole) - by(b, whole):+.1%}; nine in ten draws of {len(names)} blocks of {SIDE} km lie from {low:+.1%} to {high:+.1%}: {word}")

    mires = dict.fromkeys(ways, count(true))
    pairs = [("wold", "landsim, as many as wold"), ("wold, as many as landsim", "landsim"), ("wold", "as many of the wettest"), ("as many of the wettest as landsim", "landsim"), ("wold", "landsim")]
    for a, b in pairs:
        if a in ways and b in ways:
            margin("finds more", a, b, mires)
            margin("is right more often", a, b, named)


if __name__ == "__main__":
    main(*sys.argv[1:])
