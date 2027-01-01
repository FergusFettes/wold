"""Where does wold, with the sourced soil for hard-rock clay, grow deep peat that the nations' maps lack? By place (pennine.yaml, look 1b). Grows nothing; reads leak/3's saved runs (wet_clay_grow.py). Building squares alone."""

import sys
from pathlib import Path

import numpy as np
import peat_part
import rock_leak
from pennine import BOXES, drawn, told


def main(ranged, prepared, rivals, out, store, countries, tenths, kept, landis):
    sys.path.insert(0, ranged)
    import whole_sample as ws

    s, g, n = ws.setting(prepared, rivals, out, store, countries, tenths)[1:4]
    row, col = s.g.at.T
    on = s.known & (s.england | s.wales)
    on[on] &= peat_part.building(row[on], col[on])
    spare, warm = (g["pr"] - g["sun"])[n].sum(1), g["tas"][n].max(1)
    on &= (spare >= 400) & (warm <= 15)
    north, place = 1229 - row, np.where(s.wales, "Wales", "other").astype(object)
    for k, (w, e, a, b) in reversed(BOXES.items()):
        place[
            (col >= w)
            & (col < e)
            & (north >= a)
            & (north < b)
            & (s.england | (k == "Glamorgan uplands"))
        ] = k
    block = row // 10 * 1000 + col // 10
    grown = {}
    for draw in ("d0031", "d0083"):
        runs = [
            np.load(Path(kept) / f"full-{draw}.loam-{i}.npz")["deep"][n]
            for i in range(3)
        ]
        grown[draw] = 100 * np.mean([(v >= 0.4).mean(1) for v in runs], 0) * s.free
    deep, soil = 100 * s.deep, np.full(len(on), np.nan)
    soil[on] = 100 * rock_leak.soil_peat(landis, row[on], col[on])
    for k in (*BOXES, "Wales"):
        q = on & (place == k)
        blocks = len(np.unique(block[q]))
        if q.sum() < 20 or blocks < 3:
            print(f"  {k}: {q.sum()} squares in {blocks} blocks, too few")
            continue
        rng = np.random.default_rng(1203)
        rows = [np.flatnonzero(q), *(drawn(block, q, rng) for _ in range(1000))]
        print(
            f"  {k}: {q.sum()} squares in {blocks} blocks; mapped {told([deep[r].mean() for r in rows])}; "
            + "; ".join(
                f"{d} grows {told([v[r].mean() for r in rows])}, over by {told([(v - deep)[r].mean() for r in rows])}"
                for d, v in grown.items()
            )
        )

    print(
        "told after the look: the soil map on the same squares, and both by yearly water to spare"
    )
    for k in (*BOXES, "Wales"):
        q = on & (place == k)
        if q.sum() >= 20:
            print(
                f"  {k}: nation's map {deep[q].mean():.0f}, soil map {soil[q].mean():.0f}, d0031 grows {grown['d0031'][q].mean():.0f}, d0083 {grown['d0083'][q].mean():.0f}"
            )
    for a, b in ((400, 700), (700, 1000), (1000, 1500), (1500, 9000)):
        for k, v in (("England", s.england), ("Wales", s.wales)):
            q = on & v & (spare >= a) & (spare < b)
            if q.sum() >= 20:
                print(
                    f"  {a} to {b} mm, {k}: {q.sum()} squares, warmest month {np.median(warm[q]):.1f}; nation's map {deep[q].mean():.0f}, soil map {soil[q].mean():.0f}, d0031 grows {grown['d0031'][q].mean():.0f}, d0083 {grown['d0083'][q].mean():.0f}"
                )


if __name__ == "__main__":
    main(*sys.argv[1:])
