"""Building #18. Apply alternative rock capacities to the same five terrain parts.

uv run python experiments/rock_capacity.py IN STORE WAYS COUNTRIES TILL HD WARM SEEDS
Inputs as for till_side.py score. All nations use the British 10 cm comparison.
"""

import sys

import blanket
import numpy as np
import pan_nation
import peat_deep
import peat_sample
import pit_layer
import till_side
from finer_peat import right

from wold.history import peat


def fifths(g, tight, cool, shut, perched, *, cut=peat.BOG_M):
    """Give tight parts the full shut run, other cool parts the pits' share."""
    held = np.where(cool, g.held, 0)
    area = np.where(tight, shut >= cut, held * (perched >= cut))
    return np.where(g.there, area, 0) * g.free[:, None]


def depths(g, till, hill, warm, seeds, mask):
    with (
        np.load(till) as t,
        np.load(hill) as h,
        np.load(warm) as w,
        np.load(seeds) as s,
    ):
        for z in (t, h, w, s):
            np.testing.assert_array_equal(z["at"], g.at)
        np.testing.assert_array_equal(t["mask"], mask)
        for z in (t, h):
            np.testing.assert_array_equal(z["seeds"], [0, 1, 2])

        def layer(soil):
            old = h["bog"][:, h["arms"].tolist().index(f"0:{soil}:6.0:14.5")]
            new = t["bog"][:, t["arms"].tolist().index(f"{soil}:6.0:0")]
            return np.where(mask[:, None], new, old)

        np.testing.assert_array_equal(w["seeds"], [0])
        np.testing.assert_array_equal(s["seeds"], [1, 2])
        norway = np.concatenate(
            [z["bog"][:, z["arms"].tolist().index(blanket.ARM)] for z in (w, s)]
        )
        return layer("shut"), layer("0.2"), norway


def score(path, store, ways, countries, *archives):
    g = pit_layer.Ground(path, store, ways, countries, till="first")
    r, c = g.at.T
    with np.load(pan_nation.PEAT) as m:
        if not (m["part"][r, c] == 1).all():
            raise ValueError("Building squares only")
    with np.load(path) as z, np.load(peat_sample.PICKED) as q:
        cool = (z["k_tas"][q["square"]].max(1) <= peat.BLANKET_WARMEST)[:, None]
    target, deep, southern = till_side._targets(g, countries)
    # Restore the full part-1 sample for the British comparison only.
    wal = pit_layer.welsh(countries, g.at, ~g.regions["Scotland"])
    eng = ~g.regions["Scotland"] & ~wal
    scot = g.regions["Scotland"]
    nations = dict(England=eng, Wales=wal, Scotland=scot)
    np.testing.assert_array_equal(sum(nations.values()), np.ones(len(r)))
    regions = dict(
        GB=g.regions["all"], **nations, hills=scot & g.high[:, 0], south=~scot
    )
    shut, perch, norway = depths(g, *archives, till_side._till_mask(store, g.at))
    arms = {"Norway": fifths(g, g.tight[1], g.high, norway, norway).mean(-1)}
    for k, tight in g.tight.items():
        arms[f"rock/{k}"] = fifths(g, tight, cool, shut, perch).mean(-1)
        arms[f"rock/{k}+shut"] = fifths(g, tight, cool, shut, shut).mean(-1)

    def show(x):
        return np.round(100 * x, 3).tolist()

    for region, on in regions.items():
        print(region, on.sum(), show(target[on].mean()))
        for name, bog in arms.items():
            b = bog[:, on]
            hit, wet = np.array([right(a, target[on], g.wet[on]) for a in b]).T
            _, dr = np.array([right(a, target[on], g.drained[on]) for a in b]).T
            print(
                name,
                show(b.mean(1)),
                *(x.round(2).tolist() for x in (hit, hit - wet, hit - dr)),
            )

    for region in ("England", "Wales", "south"):
        on = southern[region]
        print("deep", region, on.sum(), show(deep[on].mean()))
        for k, tight in g.tight.items():
            for layer in (perch, shut):
                b = fifths(g, tight, cool, shut, layer, cut=peat_deep.DEEP).mean(-1)[
                    :, on
                ]
                hit, wet = np.array([right(a, deep[on], g.wet[on]) for a in b]).T
                print(
                    k,
                    "shut" if layer is shut else "perch",
                    show(b.mean(1)),
                    (hit - wet).round(2).tolist(),
                )

    # Reducing rock flow can only add tight parts. Even if every new
    # part failed to grow, these already tight parts keep the same run.
    fixed = np.where(g.tight[1] & g.there, shut >= peat_deep.DEEP, 0) * g.free[:, None]
    print("Wales deep lower bound", show(fixed[:, wal].mean((1, 2))))
    for k, tight in g.tight.items():
        if np.any(g.tight[1] & ~tight):
            raise ValueError(f"Lost tight ground at divisor {k}")

    # Split each square's map label equally across its fifths, including absent
    # parts. The map gives no position within a square.
    tight = g.tight[1]
    gap = target[:, None] - fifths(g, tight, cool, shut, perch)
    np.testing.assert_allclose(gap.mean(-1), target - arms["rock/1"])
    for name, on in nations.items():
        print(
            name,
            "gap, gain in GB points",
            show(gap[:, on].sum((1, 2)) / tight.size),
            show((arms["rock/3"] - arms["rock/1"])[:, on].sum(1) / len(on)),
        )
        for zone, where in dict(
            warm=~cool, high=cool & g.high, low=cool & ~g.high
        ).items():
            for kind, ground in dict(tight=tight, other=~tight).items():
                i = on[:, None] & where & ground
                print(
                    name,
                    zone,
                    kind,
                    i.sum() / 5,
                    (i * target[:, None]).sum() / 5,
                    show(gap[:, i].sum(1) / i.size),
                )

    hills = eng[:, None] & cool & g.high
    for k, tight in g.tight.items():
        eligible = np.where(tight, 1, g.held) * g.there * g.free[:, None]
        for i in (hills & ~tight, np.broadcast_to(hills, tight.shape)):
            print(
                "English hill ceiling",
                k,
                i.sum() / 5,
                (i * target[:, None]).sum() / 5,
                eligible[i].sum() / 5,
            )
    for label in ("hills", "GB"):
        on = regions[label]
        for a in range(3):
            print(
                label,
                a,
                till_side._boot(
                    g.at[on],
                    arms["rock/3"][a, on],
                    arms["rock/1"][a, on],
                    target[on],
                    g.wet[on],
                    g.drained[on],
                ),
            )


if __name__ == "__main__":
    score(*sys.argv[1:])
