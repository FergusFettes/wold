"""Is wold's surplus of bog on wet slopes any smaller where there is no fed ground? (hollows.yaml, look 3). Grows nothing; reads leak/3's saved loam runs. Building squares alone; the soil map in every nation."""

import sys
from pathlib import Path

import numpy as np
import peat_part
from hollows import hollow
from pennine import drawn, told

DRY = 1.0  # % of ground in hollows, at or under which a square counts as having none


def main(ranged, prepared, rivals, out, store, countries, tenths, kept, land):
    sys.path.insert(0, ranged)
    import whole_sample as ws

    s, g, n = ws.setting(prepared, rivals, out, store, countries, tenths)[1:4]
    z = dict(np.load(land))
    h, where = (
        hollow(z)["hollow"],
        {(a, b): i for i, (a, b) in enumerate(zip(z["row"], z["col"], strict=True))},
    )
    at = np.array([where.get(tuple(v), -1) for v in s.g.at])
    on = s.known & (at >= 0)
    peat_part.only_building(*s.g.at[on].T)
    soil = 100 * np.load(land.replace("land", "peat"))["peat"].mean(1)[at]
    cut, block = np.where(s.scots, 0.5, 0.4)[:, None], z["block"][at]
    spare, slope, none = z["spare"][at], z["slope"][at], h[at] <= DRY
    for draw in ("d0031", "d0083"):
        grown = (
            100
            * np.mean(
                [
                    (
                        np.load(Path(kept) / f"full-{draw}.loam-{i}.npz")["deep"][n]
                        >= cut
                    ).mean(1)
                    for i in range(3)
                ],
                0,
            )
            * s.free
        )
        for name, nation in (
            ("Scotland", s.scots),
            ("Wales", s.wales),
            ("England", s.england),
            ("all", np.ones(len(on), bool)),
        ):
            q, rng = (
                on & nation & (spare >= 1500) & (slope >= 8),
                np.random.default_rng(1304),
            )
            told_ = []
            for k, part in (
                ("all such", q),
                ("no hollow", q & none),
                ("some", q & ~none),
            ):
                if part.sum() < 15:
                    told_.append(f"{k} {part.sum()} squares, too few")
                    continue
                rows = [
                    np.flatnonzero(part),
                    *(drawn(block, part, rng) for _ in range(1000)),
                ]
                told_.append(
                    f"{k} {part.sum()}: mapped {soil[part].mean():.0f}, grown {grown[part].mean():.0f}, over by {told([(grown - soil)[r].mean() for r in rows])}"
                )
            print(f"  {draw}, {name}: " + "; ".join(told_))


if __name__ == "__main__":
    main(*sys.argv[1:])
